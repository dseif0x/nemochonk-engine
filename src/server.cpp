// nc-server: OpenAI-compatible HTTP server around the engine. --parallel N requests at a time.
#include "chat.hpp"
#include "engine.hpp"
#include "gguf.hpp"
#include "sampler.hpp"
#include "tokenizer.hpp"

#include <fstream>
#include <httplib.h>

#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <condition_variable>
#include <cstring>
#include <functional>
#include <mutex>
#include <random>

using nc::json;

namespace {

double now_ms() {
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

struct HttpError { int status; std::string message; };

httplib::Server * g_server = nullptr;
void on_signal(int) { if (g_server) g_server->stop(); }   // then main returns and the engine saves its hot file

std::string random_id(const char * prefix, int n) {
    static const char al[] = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789";
    static std::mt19937_64 rng{std::random_device{}()};
    std::string s = prefix;
    for (int i = 0; i < n; ++i) s += al[rng() % 62];
    return s;
}

json error_body(const std::string & msg, const char * type) {
    return {{"error", {{"message", msg}, {"type", type}}}};
}

struct GenRequest {
    // image positions hold a negative number that stands for the image (so that prompts with
    // different images differ); see Session::expand_images
    std::vector<int32_t> prompt;
    struct Img { int pos; std::shared_ptr<const nc::Image> im; };
    std::vector<Img> images;
    nc::SamplerParams sampling;
    int max_tokens = -1;
    std::vector<std::string> stop;
};

struct GenResult {
    std::string content, reasoning;
    std::vector<nc::OutputParser::ToolCall> calls;
    std::string finish = "stop";
    int prompt_n = 0, cached_n = 0, predicted_n = 0, drafted_n = 0, accepted_n = 0;
    double prompt_ms = 0, predicted_ms = 0;
};

class Session {
public:
    Session(const nc::EngineOptions & opt, bool spec) : eng_(opt), tok_(eng_.gguf()), spec_(spec), slots_(eng_.n_seq()), rows_((size_t) MAX_ROWS * eng_.n_vocab()) {
        if (const char * e = getenv("NC_SPEC_SEQS")) spec_seqs_ = atoi(e);
        if (const char * e = getenv("NC_BATCH_WAIT_MS")) wait_ms_ = atof(e);
        if (const char * e = getenv("NC_SLOT_IDLE_S")) idle_s_ = atof(e);
        if (eng_.has_vision()) {
            img_id_ = tok_.special("[IMG]"); img_end_ = tok_.special("[IMG_END]");
            if (img_id_ < 0 || img_end_ < 0) throw std::runtime_error("the tokenizer has no [IMG] / [IMG_END]");
        }
    }

    const nc::Tokenizer & tok() const { return tok_; }
    bool has_vision() const { return eng_.has_vision(); }
    // The [IMG] tokens that render_chat left in rq.prompt become the images' positions: per row
    // of the image its tokens and an [IMG_BREAK], behind the last row [IMG_END].
    void expand_images(GenRequest & rq, const std::vector<json> & parts) const {
        if (parts.empty()) return;
        const nc::VisionInfo vi = eng_.vision_info();
        std::vector<int32_t> out;
        size_t k = 0;
        for (int32_t id : rq.prompt) {
            if (id != img_id_) { out.push_back(id); continue; }
            if (k >= parts.size()) throw HttpError{400, "image parts and [IMG] tokens do not match"};
            const json & part = parts[k++];
            std::string url;
            if (part.contains("image_url") && part["image_url"].is_object() && part["image_url"].contains("url") && part["image_url"]["url"].is_string())
                url = part["image_url"]["url"].get<std::string>();
            else if (part.contains("image_url") && part["image_url"].is_string()) url = part["image_url"].get<std::string>();
            else throw HttpError{400, "image part without image_url.url"};
            std::shared_ptr<const nc::Image> im;
            try { im = std::make_shared<const nc::Image>(nc::load_image(vi, nc::data_url_bytes(url))); }
            catch (const std::exception & e) { throw HttpError{400, std::string("image ") + std::to_string(k) + ": " + e.what()}; }
            rq.images.push_back({(int) out.size(), im});
            out.insert(out.end(), (size_t) im->n_tokens(), -(int32_t) (1 + (im->hash & 0x3fffffff)));
            out.push_back(img_end_);
        }
        if (k != parts.size()) throw HttpError{400, "image parts and [IMG] tokens do not match"};
        rq.prompt.swap(out);
    }
    int n_ctx() const { return eng_.n_ctx(); }
    int n_slots() const { return (int) slots_.size(); }

    // Runs one generation. on_delta(content, reasoning) is called with new text and returns
    // false to abort (client gone). Tool calls arrive in the result.
    //
    // Several requests run at once, each in its own slot (a sequence of the engine, which keeps
    // its conversation for the next request). A prompt is read by the request's own thread; the
    // next tokens of all requests that are generating go through the engine in one pass (step()).
    GenResult generate(const GenRequest & rq, const std::function<bool(const std::string &, const std::string &)> & on_delta) {
        GenResult out;
        const int n_prompt = (int) rq.prompt.size();
        if (n_prompt + 8 > eng_.n_ctx())
            throw HttpError{400, "the prompt has " + std::to_string(n_prompt) + " tokens, the context holds " + std::to_string(eng_.n_ctx())};
        const int V = eng_.n_vocab();
        const int si = slot_acquire(rq.prompt);
        struct Leave {
            Session & s; int si; bool gen = false, ok = false;
            ~Leave() {
                if (gen) s.gen_leave();
                if (!ok) s.slot_forget(si);      // a request that failed leaves nothing behind that the next one would build on
                s.slot_release(si);
            }
        } leave{*this, si};
        Slot & sl = slots_[si];
        std::vector<float> logits(V), spec_l;

        const double t0 = now_ms();
        prefill(sl, si, rq, logits.data(), out);
        const double t1 = now_ms();
        out.prompt_ms = t1 - t0;

        nc::Sampler sampler(rq.sampling);
        nc::OutputParser parser(tok_);
        int budget = eng_.n_ctx() - n_prompt - 2;
        if (rq.max_tokens >= 0) budget = std::min(budget, rq.max_tokens);
        size_t max_stop = 0;
        for (const auto & s : rq.stop) max_stop = std::max(max_stop, s.size());
        std::string held;            // content not yet sent: may be the start of a stop string
        bool stopped = false, aborted = false;
        out.finish = "length";
        // `next` is the token to emit; with speculation it may already be in the engine
        // (an accepted guess), then `logits` are the ones after it.
        const bool spec = spec_ && eng_.has_mtp();
        int32_t next = sampler.sample(logits.data(), V);
        bool next_decoded = false;         // `next` is an accepted guess: already in the engine
        std::vector<int32_t> accepted;     // more accepted guesses behind it
        int32_t follow = -1;               // the token after them (not decoded yet)
        gen_enter();
        leave.gen = true;
        for (int i = 0;; ++i) {
            if (next == tok_.eos()) { out.finish = "stop"; break; }
            if (i >= budget) break;
            ++out.predicted_n;
            std::string c, r;
            parser.feed(next, c, r);
            if (!emit(rq, out, held, max_stop, c, r, false, stopped, on_delta)) { aborted = true; break; }
            if (stopped) { out.finish = "stop"; break; }
            if (next_decoded) {
                if (!accepted.empty()) { next = accepted.front(); accepted.erase(accepted.begin()); }
                else { next = follow; next_decoded = false; }
                continue;
            }
            int32_t toks[3] = {next, -1, -1};
            int ng = 0;
            if (spec && may_draft()) {     // guesses only pay while few requests share the pass
                std::lock_guard<std::mutex> el(eng_mu_);
                eng_.seq_use(si);
                ng = eng_.draft_plan(next, toks + 1);
            }
            if (ng > 0) {
                // `next` and the head's guesses for the tokens after it go through the trunk in one pass
                spec_l.resize((size_t) 3 * V);
                Step st{si, toks, ng + 1, spec_l.data()};
                step(st);
                ng = st.rows - 1;          // the pass may have had no room for the guesses
                sl.ctx.push_back(next);
                out.drafted_n += ng;
                int k = 0;
                int32_t t = sampler.sample(spec_l.data(), V);
                while (k < ng && t == toks[1 + k]) {
                    sl.ctx.push_back(t); accepted.push_back(t); ++out.accepted_n; ++k;
                    t = sampler.sample(spec_l.data() + (size_t) k * V, V);
                }
                if (k < ng) {
                    std::lock_guard<std::mutex> el(eng_mu_);
                    eng_.seq_use(si);
                    eng_.reject(ng - k);
                }
                if (st.counted) verified();
                follow = t;
                if (!accepted.empty()) { next = accepted.front(); accepted.erase(accepted.begin()); next_decoded = true; }
                else next = follow;
                continue;
            }
            Step st{si, toks, 1, logits.data()};
            step(st);
            sl.ctx.push_back(next);
            next = sampler.sample(logits.data(), V);
        }
        if (!aborted && !stopped) {
            std::string c, r;
            parser.finish(c, r);
            emit(rq, out, held, max_stop, c, r, true, stopped, on_delta);
        }
        out.calls = parser.tool_calls();
        if (!out.calls.empty() && out.finish == "stop") out.finish = "tool_calls";
        out.predicted_ms = now_ms() - t1;
        {
            std::lock_guard<std::mutex> el(eng_mu_);
            const nc::Timings & tm = eng_.timings();
            fprintf(stderr, "request: slot %d, prompt %d tokens (%d cached) in %.2f s, generated %d in %.2f s (%.1f tok/s), guesses accepted %d/%d, experts on GPU %.0f %%\n",
                    si, out.prompt_n, out.cached_n, out.prompt_ms / 1000, out.predicted_n, out.predicted_ms / 1000,
                    out.predicted_n * 1000.0 / std::max(1.0, out.predicted_ms), out.accepted_n, out.drafted_n,
                    100.0 * (tm.expert_hits - last_hits_) / std::max<uint64_t>(1, tm.expert_calls - last_calls_));
            last_hits_ = tm.expert_hits; last_calls_ = tm.expert_calls;
            if (getenv("NC_BATCH_STATS") && st_n_ > 0) {
                fprintf(stderr, "  passes: %d with %.2f requests each; per pass: engine %.1f ms, waiting for the engine %.1f ms, between passes %.1f ms\n",
                        st_n_, (double) st_rows_ / st_n_, st_eng_ / st_n_, st_lock_ / st_n_, st_gap_ / st_n_);
                st_n_ = 0; st_rows_ = 0; st_eng_ = st_lock_ = st_gap_ = 0;
            }
        }
        leave.ok = true;
        return out;
    }

private:
    // ---- slots
    struct Slot {
        std::vector<int32_t> ctx;    // the tokens its engine state stands for (changed only by the request that holds it)
        int ck = 0;                  // where its checkpoint is (the end of the last prompt)
        bool busy = false;
        double last_used = 0;
    };
    // what of the slot's state a prompt can take over
    static int reuse(const Slot & sl, const std::vector<int32_t> & prompt) {
        size_t lcp = 0;
        while (lcp < sl.ctx.size() && lcp < prompt.size() && sl.ctx[lcp] == prompt[lcp]) ++lcp;
        if (lcp == sl.ctx.size() && lcp < prompt.size()) return (int) lcp;                  // extends it
        if (sl.ck > 0 && (int) lcp >= sl.ck && sl.ck < (int) prompt.size()) return sl.ck;     // back to the checkpoint
        return 0;
    }
    // A free slot: the one whose conversation the prompt continues, else an empty one, else
    // the one that was idle longest. Waits while all are busy.
    int slot_acquire(const std::vector<int32_t> & prompt) {
        std::unique_lock<std::mutex> lk(sm_);
        for (;;) {
            int best = -1, best_reuse = -1;
            for (int i = 0; i < (int) slots_.size(); ++i) {
                const Slot & sl = slots_[i];
                if (sl.busy) continue;
                const int ru = reuse(sl, prompt);
                bool better = best < 0 || ru > best_reuse;
                if (!better && ru == best_reuse && ru == 0) {
                    const Slot & b = slots_[best];
                    better = (sl.ctx.empty() && !b.ctx.empty()) || (sl.ctx.empty() == b.ctx.empty() && sl.last_used < b.last_used);
                }
                if (better) { best = i; best_reuse = ru; }
            }
            if (best >= 0) { slots_[best].busy = true; return best; }
            scv_.wait(lk);
        }
    }
    void slot_forget(int si) {
        fprintf(stderr, "request: slot %d failed, its conversation is dropped\n", si);
        try {
            std::lock_guard<std::mutex> el(eng_mu_);
            eng_.seq_use(si);
            eng_.reset();
        } catch (const std::exception & e) { fprintf(stderr, "error: reset of slot %d: %s\n", si, e.what()); }
        slots_[si].ctx.clear(); slots_[si].ck = 0;
    }
    void slot_release(int si) {
        { std::lock_guard<std::mutex> lk(sm_); slots_[si].busy = false; slots_[si].last_used = now_ms(); }
        scv_.notify_one();
    }
    // An idle slot gives its conversation up (its attention cache is VRAM the experts could use).
    // Call with eng_mu_ held. older_ms: only slots idle for that long.
    bool evict_idle(double older_ms) {
        int victim = -1;
        {
            std::lock_guard<std::mutex> lk(sm_);
            const double now = now_ms();
            for (int i = 0; i < (int) slots_.size(); ++i) {
                const Slot & sl = slots_[i];
                if (sl.busy || sl.ctx.empty() || now - sl.last_used < older_ms) continue;
                if (victim < 0 || sl.last_used < slots_[victim].last_used) victim = i;
            }
            if (victim < 0) return false;
            slots_[victim].busy = true;       // nobody takes it meanwhile
        }
        eng_.seq_use(victim);
        eng_.seq_release();
        {
            std::lock_guard<std::mutex> lk(sm_);
            slots_[victim].ctx.clear(); slots_[victim].ck = 0; slots_[victim].busy = false;
        }
        scv_.notify_one();
        return true;
    }
    static bool pool_full(const std::exception & e) { return std::string(e.what()).rfind("context full: the conversations", 0) == 0; }

    // Reads the prompt into the slot (reusing what the slot holds) and leaves the logits after it.
    // The vectors of an image's positions: from the last few that were computed, or through the encoder.
    // Call with eng_mu_ held.
    std::shared_ptr<const std::vector<float>> image_rows(const nc::Image & im) {
        for (size_t i = 0; i < img_cache_.size(); ++i)
            if (img_cache_[i].first == im.hash && (int) (img_cache_[i].second->size() / eng_.n_embd()) == im.n_tokens()) {
                auto hit = img_cache_[i];
                img_cache_.erase(img_cache_.begin() + i);
                img_cache_.push_back(hit);
                return hit.second;
            }
        const double t0 = now_ms();
        auto rows = std::make_shared<std::vector<float>>();
        eng_.encode_image(im.chw.data(), im.w, im.h, *rows);
        fprintf(stderr, "image: %d x %d px, %d positions, encoder %.2f s\n", im.w, im.h, im.n_tokens(), (now_ms() - t0) / 1000);
        if (img_cache_.size() >= 8) img_cache_.erase(img_cache_.begin());
        img_cache_.push_back({im.hash, rows});
        return rows;
    }
    void prefill(Slot & sl, int si, const GenRequest & rq, float * logits, GenResult & out) {
        const std::vector<int32_t> & prompt = rq.prompt;
        const int n_prompt = (int) prompt.size();
        std::vector<int32_t> etok;               // what the engine gets: [IMG] at the images' positions
        if (!rq.images.empty()) {
            etok = prompt;
            for (int32_t & t : etok) if (t < 0) t = img_id_;
        }
        const int32_t * toks = rq.images.empty() ? prompt.data() : etok.data();
        {
            std::lock_guard<std::mutex> el(eng_mu_);
            if (slots_.size() > 1) while (evict_idle(idle_s_ * 1000)) {}
            eng_.seq_use(si);
            // reuse what the engine already holds: the whole state if the prompt extends it,
            // else the checkpoint taken at the end of the previous prompt
            size_t lcp = 0;
            while (lcp < sl.ctx.size() && lcp < prompt.size() && sl.ctx[lcp] == prompt[lcp]) ++lcp;
            if (lcp == sl.ctx.size() && lcp < prompt.size()) {
                // extends the current state
            } else if (eng_.checkpoint_pos() > 0 && (int) lcp >= eng_.checkpoint_pos() && eng_.checkpoint_pos() < n_prompt) {
                eng_.rollback();
                sl.ctx.resize(eng_.checkpoint_pos());
            } else {
                eng_.reset();
                sl.ctx.clear();
            }
            // images that are not in the engine yet
            for (const GenRequest::Img & g : rq.images)
                if (g.pos < (int) sl.ctx.size() && g.pos + g.im->n_tokens() > (int) sl.ctx.size()) { eng_.reset(); sl.ctx.clear(); }   // (cannot continue inside an image)
            for (const GenRequest::Img & g : rq.images) {
                if (g.pos + g.im->n_tokens() <= (int) sl.ctx.size()) continue;
                try {
                    auto rows = image_rows(*g.im);
                    eng_.seq_use(si);
                    eng_.embd_set(g.pos, rows);
                } catch (const std::exception & e) { throw HttpError{500, e.what()}; }
            }
        }
        out.cached_n = (int) sl.ctx.size();
        out.prompt_n = n_prompt;
        while ((int) sl.ctx.size() < n_prompt) {
            const size_t done = sl.ctx.size();
            size_t n = prompt.size() - done;
            // while others generate, a long prompt goes in pieces and they get passes in between
            if (generating() > 0 && n > (size_t) PIECE + 1024) n = PIECE;
            {
                std::lock_guard<std::mutex> el(eng_mu_);
                eng_.seq_use(si);
                for (;;) {
                    try { eng_.decode(toks + done, (int) n, logits); break; }
                    catch (const std::exception & e) {
                        if (!pool_full(e) || !evict_idle(0)) throw HttpError{pool_full(e) ? 503 : 500, e.what()};
                        eng_.seq_use(si);
                    }
                }
            }
            sl.ctx.insert(sl.ctx.end(), prompt.begin() + done, prompt.begin() + done + n);
            if ((int) sl.ctx.size() < n_prompt) yield_to_batch();
        }
        std::lock_guard<std::mutex> el(eng_mu_);
        eng_.seq_use(si);
        eng_.checkpoint();
        sl.ck = n_prompt;
    }

    // ---- the pass that all generating requests share
    struct Step {
        int slot; const int32_t * toks; int n; float * out;      // n tokens of the slot (the next one and guesses), logits [n][V]
        int rows = 0;                // rows of `out` that were computed (1 if the guesses had to stay out)
        bool done = false, counted = false;
        int status = 0; std::string err;
    };
    static constexpr int MAX_ROWS = 15, PIECE = 4096;
    void gen_enter() { std::lock_guard<std::mutex> lk(bm_); ++n_gen_; }
    void gen_leave() { { std::lock_guard<std::mutex> lk(bm_); --n_gen_; } bcv_.notify_all(); }
    int generating() { std::lock_guard<std::mutex> lk(bm_); return n_gen_; }
    bool may_draft() { std::lock_guard<std::mutex> lk(bm_); return n_gen_ <= spec_seqs_; }
    void verified() { { std::lock_guard<std::mutex> lk(bm_); --n_unverified_; } bcv_.notify_all(); }
    void yield_to_batch() {
        std::unique_lock<std::mutex> lk(bm_);
        if (n_gen_ == 0) return;
        const uint64_t b = batches_;
        bcv_.wait_for(lk, std::chrono::milliseconds(200), [&] { return batches_ != b || n_gen_ == 0; });
    }
    // Hands the request's next tokens to the shared pass and waits for their logits. The pass
    // starts when every generating request has handed in its tokens (or after wait_ms_, for
    // those busy with a slow client); whichever waiting thread sees that first runs it.
    void step(Step & st) {
        std::unique_lock<std::mutex> lk(bm_);
        if (pend_.empty()) first_ms_ = now_ms();
        pend_.push_back(&st);
        bcv_.notify_all();
        while (!st.done) {
            const bool mine = std::find(pend_.begin(), pend_.end(), &st) != pend_.end();
            const bool all = (int) pend_.size() >= n_gen_;
            const double left = wait_ms_ - (now_ms() - first_ms_);
            // (a request that has not checked its guesses yet still needs its saved state: no pass before it has)
            if (!running_ && mine && (all || left <= 0) && n_unverified_ == 0) {
                running_ = true;
                std::vector<Step *> batch;
                int rows = 0;
                while (!pend_.empty() && rows + pend_.front()->n <= MAX_ROWS) { rows += pend_.front()->n; batch.push_back(pend_.front()); pend_.erase(pend_.begin()); }
                if (!pend_.empty()) first_ms_ = now_ms();
                lk.unlock();
                run_batch(batch);
                lk.lock();
                running_ = false;
                ++batches_;
                first_ms_ = now_ms();      // those that came during the pass wait for its requests' next tokens
                for (Step * b : batch) {
                    if (b->err.empty() && b->rows > 1) { b->counted = true; ++n_unverified_; }
                    b->done = true;
                }
                bcv_.notify_all();
            } else if (running_ || all || left <= 0 || !mine) bcv_.wait(lk);
            else bcv_.wait_for(lk, std::chrono::microseconds((long) (left * 1000) + 100));
        }
        lk.unlock();
        if (!st.err.empty()) throw HttpError{st.status, st.err};
    }
    void run_one(Step & b) {
        try {
            for (;;) {
                try {
                    const nc::BatchItem it{b.slot, b.toks, b.rows};
                    eng_.decode_batch(&it, 1, b.out);
                    return;
                } catch (const std::exception & e) {
                    if (!pool_full(e) || !evict_idle(0)) throw;
                }
            }
        } catch (const std::exception & e) { b.err = e.what(); b.status = pool_full(e) ? 503 : 500; }
    }
    void run_batch(std::vector<Step *> & batch) {
        const double tw = now_ms();
        std::lock_guard<std::mutex> el(eng_mu_);
        const double tb = now_ms();
        struct Stat { Session & s; double tw, tb; size_t n; ~Stat() {
            const double te = now_ms();
            if (s.st_end_ > 0) s.st_gap_ += tw - s.st_end_;
            s.st_lock_ += tb - tw; s.st_eng_ += te - tb; s.st_rows_ += n; ++s.st_n_; s.st_end_ = te;
        } } stat{*this, tw, tb, batch.size()};
        int sets = eng_.spec_sets();
        for (Step * b : batch) {               // guesses go along while the engine has room for their saved states
            b->rows = b->n;
            if (b->n > 1 && (sets <= 0 || (int) batch.size() > spec_seqs_)) b->rows = 1; else if (b->n > 1) --sets;
        }
        if (batch.size() == 1) { run_one(*batch[0]); return; }
        std::vector<nc::BatchItem> items;
        for (Step * b : batch) items.push_back({b->slot, b->toks, b->rows});
        const size_t V = (size_t) eng_.n_vocab();
        for (;;) {
            try {
                eng_.decode_batch(items.data(), (int) items.size(), rows_.data());
                size_t r = 0;
                for (Step * b : batch) { memcpy(b->out, rows_.data() + r * V, (size_t) b->rows * V * sizeof(float)); r += b->rows; }
                return;
            } catch (const std::exception & e) {
                if (pool_full(e) && evict_idle(0)) continue;
                fprintf(stderr, "pass of %zu requests failed (%s): one by one\n", batch.size(), e.what());
                break;
            }
        }
        for (Step * b : batch) run_one(*b);      // so that only the request that cannot go on fails
    }

    // Applies the stop strings to new content and forwards what is safe to send.
    bool emit(const GenRequest & rq, GenResult & out, std::string & held, size_t max_stop, const std::string & c,
              const std::string & r, bool final, bool & stopped,
              const std::function<bool(const std::string &, const std::string &)> & on_delta) {
        std::string send;
        if (!c.empty() || final) {
            held += c;
            size_t cut = std::string::npos;
            for (const auto & s : rq.stop) {
                if (s.empty()) continue;
                const size_t p = held.find(s);
                if (p != std::string::npos) cut = std::min(cut, p);
            }
            if (cut != std::string::npos) {
                send = held.substr(0, cut);
                held.clear();
                stopped = true;
            } else if (final || max_stop == 0) {
                send.swap(held);
            } else if (held.size() >= max_stop) {
                // keep the last max_stop-1 bytes back, on a character boundary
                size_t keep = held.size() - (max_stop - 1);
                while (keep > 0 && ((uint8_t) held[keep] & 0xC0) == 0x80) --keep;
                send = held.substr(0, keep);
                held.erase(0, keep);
            }
        }
        out.content += send;
        out.reasoning += r;
        if (send.empty() && r.empty()) return true;
        return on_delta(send, r);
    }

    nc::Engine eng_;
    nc::Tokenizer tok_;
    bool spec_ = true;
    std::mutex eng_mu_;              // every use of the engine (it holds one bound sequence at a time)
    std::vector<Slot> slots_;
    std::mutex sm_;                  // slots_' busy flags and what free slots hold
    std::condition_variable scv_;
    std::mutex bm_;                  // the shared pass
    std::condition_variable bcv_;
    std::vector<Step *> pend_;
    bool running_ = false;
    int n_gen_ = 0, n_unverified_ = 0;
    double first_ms_ = 0;
    uint64_t batches_ = 0;
    std::vector<float> rows_;        // logits of one pass
    int32_t img_id_ = -1, img_end_ = -1;
    std::vector<std::pair<uint64_t, std::shared_ptr<const std::vector<float>>>> img_cache_;   // under eng_mu_
    int spec_seqs_ = 1;              // guesses go along while at most this many requests generate (NC_SPEC_SEQS)
    double wait_ms_ = 10.0;          // how long a pass waits for a request that has not handed in its token (NC_BATCH_WAIT_MS)
    double idle_s_ = 600.0;          // a slot that was idle this long gives its conversation up (NC_SLOT_IDLE_S)
    uint64_t last_hits_ = 0, last_calls_ = 0;
    int st_n_ = 0; size_t st_rows_ = 0; double st_eng_ = 0, st_lock_ = 0, st_gap_ = 0, st_end_ = 0;   // NC_BATCH_STATS
};

nc::SamplerParams sampling_from(const json & body) {
    nc::SamplerParams s;
    if (body.contains("temperature") && body["temperature"].is_number()) s.temperature = body["temperature"].get<float>();
    if (body.contains("top_p") && body["top_p"].is_number()) s.top_p = body["top_p"].get<float>();
    if (body.contains("top_k") && body["top_k"].is_number_integer()) s.top_k = body["top_k"].get<int>();
    if (body.contains("seed") && body["seed"].is_number_integer()) s.seed = (uint64_t) body["seed"].get<int64_t>();
    return s;
}

void common_from(const json & body, GenRequest & rq) {
    rq.sampling = sampling_from(body);
    for (const char * k : {"max_completion_tokens", "max_tokens"})
        if (body.contains(k) && body[k].is_number_integer()) { rq.max_tokens = body[k].get<int>(); break; }
    if (body.contains("stop")) {
        if (body["stop"].is_string()) rq.stop.push_back(body["stop"].get<std::string>());
        else if (body["stop"].is_array()) for (const json & s : body["stop"]) if (s.is_string()) rq.stop.push_back(s.get<std::string>());
    }
}

json usage_of(const GenResult & r) {
    return {{"prompt_tokens", r.prompt_n}, {"completion_tokens", r.predicted_n}, {"total_tokens", r.prompt_n + r.predicted_n},
            {"prompt_tokens_details", {{"cached_tokens", r.cached_n}}}};
}

json timings_of(const GenResult & r) {
    return {{"prompt_n", r.prompt_n - r.cached_n}, {"prompt_ms", r.prompt_ms}, {"cache_n", r.cached_n},
            {"predicted_n", r.predicted_n}, {"predicted_ms", r.predicted_ms},
            {"predicted_per_second", r.predicted_n * 1000.0 / std::max(1.0, r.predicted_ms)},
            {"draft_n", r.drafted_n}, {"draft_n_accepted", r.accepted_n}};
}

json tool_calls_json(const std::vector<nc::OutputParser::ToolCall> & calls, bool with_index) {
    json a = json::array();
    int i = 0;
    for (const auto & c : calls) {
        json t = {{"id", c.id.empty() ? random_id("call_", 9) : c.id}, {"type", "function"},
                  {"function", {{"name", c.name}, {"arguments", c.arguments.empty() ? "{}" : c.arguments}}}};
        if (with_index) t["index"] = i;
        a.push_back(t);
        ++i;
    }
    return a;
}

} // namespace

int main(int argc, char ** argv) {
    nc::EngineOptions opt;
    opt.n_ctx = 32768;
    std::string host = "127.0.0.1", alias = "nemochonk-nano", api_key, default_effort = "high";
    int port = 8080;
    bool spec = true, alias_set = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string { if (i + 1 >= argc) { fprintf(stderr, "missing value for %s\n", a.c_str()); exit(1); } return argv[++i]; };
        if (a == "-m" || a == "--model") opt.model_path = next();
        else if (a == "--host") host = next();
        else if (a == "--port") port = atoi(next().c_str());
        else if (a == "--ctx" || a == "-c") opt.n_ctx = atoi(next().c_str());
        else if (a == "--kv-f32") opt.kv_q8 = false;
        else if (a == "--batch") opt.n_batch = atoi(next().c_str());
        else if (a == "--wide") opt.n_wide = atoi(next().c_str());
        else if (a == "--threads" || a == "-t") opt.n_threads = atoi(next().c_str());
        else if (a == "--expert-cache-mb") opt.expert_cache_mb = atoi(next().c_str());
        else if (a == "--hot-file") opt.hot_file = next();
        else if (a == "--down-file") opt.down_file = next();
        else if (a == "--alias") { alias = next(); alias_set = true; }
        else if (a == "--parallel" || a == "-np") opt.n_parallel = std::clamp(atoi(next().c_str()), 1, 8);
        else if (a == "--ablate") opt.ablate_file = next();
        else if (a == "--mmproj") opt.mmproj_file = next();
        else if (a == "--ablate-scale") opt.ablate_scale = (float) atof(next().c_str());
        else if (a == "--api-key") api_key = next();
        else if (a == "--api-key-file") {
            std::ifstream f(next());
            if (!f || !std::getline(f, api_key)) { fprintf(stderr, "cannot read the API key file\n"); return 1; }
            while (!api_key.empty() && (api_key.back() == '\r' || api_key.back() == ' ')) api_key.pop_back();
            if (api_key.empty()) { fprintf(stderr, "the API key file is empty\n"); return 1; }
        }
        else if (a == "--reasoning-effort") default_effort = next();
        else if (a == "--bf16") opt.fp8 = false;
        else if (a == "--no-spec") spec = false;
        else { fprintf(stderr, "unknown argument %s\n", a.c_str()); return 1; }
    }
    opt.mtp = spec;
    const bool ablated = !opt.ablate_file.empty() && opt.ablate_scale != 0.0f;
    if (ablated && !alias_set) alias += "-abl";       // clients see that this is not the stock model
    if (const char * k = getenv("NC_API_KEY")) if (api_key.empty()) api_key = k;
    if (opt.model_path.empty()) {
        fprintf(stderr, "usage: nc-server -m model.gguf [--host H] [--port N] [--ctx N] [--batch N] [--threads N]\n"
                        "                 [--hot-file f] [--expert-cache-mb N] [--alias name] [--api-key k | --api-key-file f]\n"
                        "                 [--reasoning-effort low|high|max] [--no-spec] [--bf16]\n"
                        "                 [--ablate file.abl] [--ablate-scale X] [--parallel N] [--mmproj mmproj-F16.gguf]\n");
        return 1;
    }

    std::unique_ptr<Session> session;
    try {
        session = std::make_unique<Session>(opt, spec);
    } catch (const std::exception & e) {
        fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    const long created = (long) time(nullptr);

    httplib::Server srv;
    srv.set_payload_max_length(256u << 20);
    auto send_json = [](httplib::Response & res, int status, const json & j) {
        res.status = status;
        res.set_content(j.dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
    };
    srv.set_pre_routing_handler([&](const httplib::Request & req, httplib::Response & res) {
        res.set_header("Access-Control-Allow-Origin", "*");
        if (req.method == "OPTIONS") {
            res.set_header("Access-Control-Allow-Headers", "*");
            res.set_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS");
            res.status = 204;
            return httplib::Server::HandlerResponse::Handled;
        }
        if (!api_key.empty() && req.path.rfind("/v1/", 0) == 0 && req.get_header_value("Authorization") != "Bearer " + api_key) {
            send_json(res, 401, error_body("invalid API key", "authentication_error"));
            return httplib::Server::HandlerResponse::Handled;
        }
        return httplib::Server::HandlerResponse::Unhandled;
    });
    srv.Get("/health", [&](const httplib::Request &, httplib::Response & res) { send_json(res, 200, {{"status", "ok"}}); });
    srv.Get("/v1/models", [&](const httplib::Request &, httplib::Response & res) {
        send_json(res, 200, {{"object", "list"}, {"data", json::array({{{"id", alias}, {"object", "model"}, {"created", created},
                                                                         {"owned_by", "nemochonk-engine"}}})}});
    });
    srv.Post("/tokenize", [&](const httplib::Request & req, httplib::Response & res) {
        const json body = json::parse(req.body, nullptr, false);
        if (!body.is_object() || !body.contains("content") || !body["content"].is_string())
            return send_json(res, 400, error_body("content (string) is required", "invalid_request_error"));
        std::vector<int32_t> ids;
        if (body.value("add_special", false)) ids.push_back(session->tok().bos());
        session->tok().encode(body["content"].get<std::string>(), ids, body.value("parse_special", false));
        send_json(res, 200, {{"tokens", ids}});
    });

    // Shared by both completion endpoints. build(result) -> final JSON body;
    // chunk(content, reasoning) -> one streamed chunk; tail(result) -> final streamed chunks.
    struct Shape {
        std::function<json(const GenResult &)> full;
        std::function<json(const std::string &, const std::string &)> chunk;
        std::function<std::vector<json>(const GenResult &)> tail;
    };
    auto run = [&](const GenRequest & rq, bool stream, const Shape & shape, httplib::Response & res) {
        if (!stream) {
            try {
                const GenResult r = session->generate(rq, [](const std::string &, const std::string &) { return true; });
                send_json(res, 200, shape.full(r));
            } catch (const HttpError & e) {
                if (e.status >= 500) fprintf(stderr, "error: %s\n", e.message.c_str());
                send_json(res, e.status, error_body(e.message, e.status >= 500 ? "server_error" : "invalid_request_error"));
            } catch (const std::exception & e) {
                fprintf(stderr, "error: %s\n", e.what());
                send_json(res, 500, error_body(e.what(), "server_error"));
            }
            return;
        }
        res.set_header("Cache-Control", "no-cache");
        res.set_chunked_content_provider("text/event-stream", [&, rq, shape](size_t, httplib::DataSink & sink) {
            auto send = [&](const json & j) {
                const std::string s = "data: " + j.dump(-1, ' ', false, json::error_handler_t::replace) + "\n\n";
                return sink.write(s.data(), s.size());
            };
            try {
                const GenResult r = session->generate(rq, [&](const std::string & c, const std::string & rs) { return send(shape.chunk(c, rs)); });
                for (const json & j : shape.tail(r)) send(j);
            } catch (const HttpError & e) {
                if (e.status >= 500) fprintf(stderr, "error: %s\n", e.message.c_str());
                send(error_body(e.message, e.status >= 500 ? "server_error" : "invalid_request_error"));
            } catch (const std::exception & e) {
                fprintf(stderr, "error: %s\n", e.what());
                send(error_body(e.what(), "server_error"));
            }
            const std::string done = "data: [DONE]\n\n";
            sink.write(done.data(), done.size());
            sink.done();
            return true;
        });
    };

    auto chat_params = [&](const json & body) {
        nc::ChatParams cp;
        cp.messages = body.value("messages", json::array());
        if (body.contains("tools")) cp.tools = body["tools"];
        std::string effort = body.contains("reasoning_effort") && body["reasoning_effort"].is_string()
                                 ? body["reasoning_effort"].get<std::string>() : default_effort;
        if (effort == "medium") effort = "high";
        if (effort == "minimal" || effort == "none") effort = "low";
        if (effort == "xhigh") effort = "max";
        cp.reasoning_effort = effort;
        if (body.contains("response_format") && body["response_format"].is_object()) {
            const json & rf = body["response_format"];
            if (rf.value("type", "") == "json_schema" && rf.contains("json_schema"))
                cp.json_schema = rf["json_schema"].contains("schema") ? rf["json_schema"]["schema"] : rf["json_schema"];
        }
        return cp;
    };

    // The rendered prompt of a chat request, for debugging: token ids and their text.
    srv.Post("/apply-template", [&](const httplib::Request & req, httplib::Response & res) {
        const json body = json::parse(req.body, nullptr, false);
        if (!body.is_object()) return send_json(res, 400, error_body("invalid JSON", "invalid_request_error"));
        try {
            std::vector<json> images;
            const std::vector<int32_t> ids = nc::render_chat(session->tok(), chat_params(body), session->has_vision() ? &images : nullptr);
            std::string text;
            for (int32_t id : ids) text += session->tok().piece(id, true);
            send_json(res, 200, {{"tokens", ids}, {"prompt", text}});
        } catch (const std::exception & e) {
            send_json(res, 400, error_body(e.what(), "invalid_request_error"));
        }
    });

    srv.Post("/v1/chat/completions", [&](const httplib::Request & req, httplib::Response & res) {
        const json body = json::parse(req.body, nullptr, false);
        if (!body.is_object()) return send_json(res, 400, error_body("invalid JSON", "invalid_request_error"));
        GenRequest rq;
        try {
            std::vector<json> images;
            rq.prompt = nc::render_chat(session->tok(), chat_params(body), session->has_vision() ? &images : nullptr);
            session->expand_images(rq, images);
        } catch (const HttpError & e) {
            return send_json(res, e.status, error_body(e.message, "invalid_request_error"));
        } catch (const nc::ChatError & e) {
            return send_json(res, 400, error_body(e.what(), "invalid_request_error"));
        } catch (const json::exception & e) {
            return send_json(res, 400, error_body(e.what(), "invalid_request_error"));
        }
        common_from(body, rq);
        const std::string id = random_id("chatcmpl-", 24);
        const bool stream = body.value("stream", false);
        const bool want_usage = body.contains("stream_options") && body["stream_options"].is_object() &&
                                body["stream_options"].value("include_usage", false);
        auto base = [=](const char * object) {
            return json{{"id", id}, {"object", object}, {"created", (long) time(nullptr)}, {"model", alias}};
        };
        Shape shape;
        shape.full = [=](const GenResult & r) {
            json msg = {{"role", "assistant"}, {"content", r.content}};
            if (!r.reasoning.empty()) msg["reasoning_content"] = r.reasoning;
            if (!r.calls.empty()) msg["tool_calls"] = tool_calls_json(r.calls, false);
            json j = base("chat.completion");
            j["choices"] = json::array({{{"index", 0}, {"message", msg}, {"finish_reason", r.finish}}});
            j["usage"] = usage_of(r);
            j["timings"] = timings_of(r);
            return j;
        };
        auto first = std::make_shared<bool>(true);
        shape.chunk = [=](const std::string & c, const std::string & rs) {
            json delta = json::object();
            if (*first) { delta["role"] = "assistant"; *first = false; }
            if (!rs.empty()) delta["reasoning_content"] = rs;
            if (!c.empty()) delta["content"] = c;
            json j = base("chat.completion.chunk");
            j["choices"] = json::array({{{"index", 0}, {"delta", delta}, {"finish_reason", nullptr}}});
            return j;
        };
        shape.tail = [=](const GenResult & r) {
            std::vector<json> out;
            if (!r.calls.empty()) {
                json j = base("chat.completion.chunk");
                j["choices"] = json::array({{{"index", 0}, {"delta", {{"tool_calls", tool_calls_json(r.calls, true)}}}, {"finish_reason", nullptr}}});
                out.push_back(j);
            }
            json j = base("chat.completion.chunk");
            j["choices"] = json::array({{{"index", 0}, {"delta", json::object()}, {"finish_reason", r.finish}}});
            j["timings"] = timings_of(r);
            out.push_back(j);
            if (want_usage) {
                json u = base("chat.completion.chunk");
                u["choices"] = json::array();
                u["usage"] = usage_of(r);
                out.push_back(u);
            }
            return out;
        };
        run(rq, stream, shape, res);
    });

    srv.Post("/v1/completions", [&](const httplib::Request & req, httplib::Response & res) {
        const json body = json::parse(req.body, nullptr, false);
        if (!body.is_object() || !body.contains("prompt") || !body["prompt"].is_string())
            return send_json(res, 400, error_body("prompt (string) is required", "invalid_request_error"));
        GenRequest rq;
        rq.prompt.push_back(session->tok().bos());
        session->tok().encode(body["prompt"].get<std::string>(), rq.prompt, true);
        common_from(body, rq);
        const std::string id = random_id("cmpl-", 24);
        auto base = [=]() { return json{{"id", id}, {"object", "text_completion"}, {"created", (long) time(nullptr)}, {"model", alias}}; };
        Shape shape;
        shape.full = [=](const GenResult & r) {
            json j = base();
            j["choices"] = json::array({{{"index", 0}, {"text", r.content}, {"finish_reason", r.finish == "tool_calls" ? "stop" : r.finish}}});
            j["usage"] = usage_of(r);
            j["timings"] = timings_of(r);
            return j;
        };
        shape.chunk = [=](const std::string & c, const std::string &) {
            json j = base();
            j["choices"] = json::array({{{"index", 0}, {"text", c}, {"finish_reason", nullptr}}});
            return j;
        };
        shape.tail = [=](const GenResult & r) {
            json j = base();
            j["choices"] = json::array({{{"index", 0}, {"text", ""}, {"finish_reason", r.finish == "tool_calls" ? "stop" : r.finish}}});
            j["usage"] = usage_of(r);
            return std::vector<json>{j};
        };
        run(rq, body.value("stream", false), shape, res);
    });

    g_server = &srv;
    signal(SIGINT, on_signal);
    signal(SIGTERM, on_signal);
    fprintf(stderr, "nc-server: listening on http://%s:%d (model \"%s\", context %d)\n", host.c_str(), port, alias.c_str(), opt.n_ctx);
    if (ablated) fprintf(stderr, "nc-server: ablation on (%s, scale %g)\n", opt.ablate_file.c_str(), opt.ablate_scale);
    if (!srv.bind_to_port(host, port)) {
        fprintf(stderr, "error: cannot listen on %s:%d\n", host.c_str(), port);
        return 1;
    }
    srv.listen_after_bind();
    fprintf(stderr, "nc-server: stopped\n");
    return 0;
}

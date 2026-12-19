// nc-run: run token ids through the engine; dump logits / layer states; greedy generation.
#include "engine.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

static double now_ms() {
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

int main(int argc, char ** argv) {
    nc::EngineOptions opt;
    std::string tokens_arg, dump_logits, dump_layers, prompts_file, image_file, image_dump;
    int n_gen = 0;
    size_t n_batch = 0;
    bool spec = false, batch_test = false;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { if (i + 1 >= argc) { fprintf(stderr, "missing value for %s\n", a.c_str()); exit(1); } return argv[++i]; };
        if (a == "-m" || a == "--model") opt.model_path = next();
        else if (a == "--ctx") opt.n_ctx = atoi(next().c_str());
        else if (a == "--kv-f32") opt.kv_q8 = false;
        else if (a == "--threads") opt.n_threads = atoi(next().c_str());
        else if (a == "--tokens") tokens_arg = next();
        else if (a == "--tokens-file") {
            FILE * f = fopen(next().c_str(), "r");
            if (!f) { fprintf(stderr, "cannot open tokens file\n"); return 1; }
            for (int c; (c = fgetc(f)) != EOF;) tokens_arg += (c >= '0' && c <= '9') ? (char) c : ',';
            fclose(f);
        }
        else if (a == "--expert-cache-mb") opt.expert_cache_mb = atoi(next().c_str());
        else if (a == "--spec") spec = true;
        else if (a == "--no-mtp") opt.mtp = false;
        else if (a == "--batch") opt.n_batch = atoi(next().c_str());
        else if (a == "--wide") opt.n_wide = atoi(next().c_str());
        else if (a == "--bf16") opt.fp8 = false;
        else if (a == "--bf16-head") opt.fp8_head = false;
        else if (a == "--ablate") opt.ablate_file = next();
        else if (a == "--mmproj") opt.mmproj_file = next();
        else if (a == "--image") image_file = next();
        else if (a == "--dump-image") image_dump = next();
        else if (a == "--ablate-scale") opt.ablate_scale = (float) atof(next().c_str());
        else if (a == "--prompts-file") prompts_file = next();
        else if (a == "--parallel") opt.n_parallel = atoi(next().c_str());
        else if (a == "--batch-test") batch_test = true;
        else if (a == "--hot-file") opt.hot_file = next();
        else if (a == "--down-file") opt.down_file = next();
        else if (a == "--gen") n_gen = atoi(next().c_str());
        else if (a == "--dump-logits") dump_logits = next();
        else if (a == "--dump-layers") dump_layers = next();
        else { fprintf(stderr, "unknown argument %s\n", a.c_str()); return 1; }
    }
    if (!image_file.empty()) {
        // one image through the vision encoder: sizes, time, and the vectors to a file
        // (int32 rows, int32 width, then float32 [rows][width])
        try {
            if (opt.model_path.empty() || opt.mmproj_file.empty()) { fprintf(stderr, "--image needs -m and --mmproj\n"); return 1; }
            opt.mtp = false;
            nc::Engine eng(opt);
            std::ifstream in(image_file, std::ios::binary);
            if (!in) { fprintf(stderr, "cannot open %s\n", image_file.c_str()); return 1; }
            const std::string bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
            const auto t0 = std::chrono::steady_clock::now();
            const nc::Image im = nc::load_image(eng.vision_info(), bytes);
            const double pre = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            std::vector<float> rows;
            for (int r = 0; r < 2; ++r) {
                const auto t1 = std::chrono::steady_clock::now();
                eng.encode_image(im.chw.data(), im.w, im.h, rows);
                fprintf(stderr, "image: %d x %d px -> %d x %d tokens (%d positions), preprocess %.0f ms, encoder %.0f ms\n", im.w, im.h, im.cols, im.rows, im.n_tokens(),
                        pre, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count());
            }
            if (!image_dump.empty()) {
                FILE * f = fopen(image_dump.c_str(), "wb");
                if (!f) { fprintf(stderr, "cannot write %s\n", image_dump.c_str()); return 1; }
                const int32_t hd[2] = {im.n_tokens(), eng.n_embd()};
                fwrite(hd, sizeof(hd), 1, f);
                fwrite(rows.data(), sizeof(float), rows.size(), f);
                fclose(f);
                if (FILE * g = fopen((image_dump + ".pixels").c_str(), "wb")) {
                    const int32_t pd[2] = {im.w, im.h};
                    fwrite(pd, sizeof(pd), 1, g); fwrite(im.chw.data(), sizeof(float), im.chw.size(), g); fclose(g);
                }
            }
        } catch (const std::exception & e) { fprintf(stderr, "error: %s\n", e.what()); return 1; }
        return 0;
    }
    if (!prompts_file.empty() && !opt.model_path.empty() && !dump_layers.empty()) {
        // many prompts with the model loaded once: one prompt (token ids) per line; for each, the
        // residual streams of its last token after every layer are appended to the dump file
        FILE * in = fopen(prompts_file.c_str(), "r");
        if (!in) { fprintf(stderr, "cannot open %s\n", prompts_file.c_str()); return 1; }
        std::vector<std::vector<int32_t>> prompts(1);
        bool in_num = false;
        for (int c; (c = fgetc(in)) != EOF;) {
            if (c >= '0' && c <= '9') {
                if (!in_num) { prompts.back().push_back(0); in_num = true; }
                prompts.back().back() = prompts.back().back() * 10 + (c - '0');
            } else {
                in_num = false;
                if (c == '\n' && !prompts.back().empty()) prompts.emplace_back();
            }
        }
        fclose(in);
        if (prompts.back().empty()) prompts.pop_back();
        try {
            opt.mtp = false;
            nc::Engine eng(opt);
            FILE * f = fopen(dump_layers.c_str(), "wb");
            if (!f) { fprintf(stderr, "cannot write %s\n", dump_layers.c_str()); return 1; }
            std::vector<float> logits(eng.n_vocab());
            const double t0 = now_ms();
            for (const auto & p : prompts) {
                eng.reset();
                eng.set_dump_layers(false);
                if (p.size() > 1) eng.decode(p.data(), (int) p.size() - 1, nullptr, nullptr);
                eng.set_dump_layers(true);
                eng.decode(p.back(), logits.data());
                for (const auto & d : eng.layer_dumps()) fwrite(d.data(), sizeof(float), d.size(), f);
            }
            fclose(f);
            fprintf(stderr, "%zu prompts in %.1f s; per prompt %zu layers x %d x 3 float32 in %s\n", prompts.size(), (now_ms() - t0) / 1000,
                    eng.layer_dumps().size(), eng.n_embd(), dump_layers.c_str());
        } catch (const std::exception & e) {
            fprintf(stderr, "error: %s\n", e.what());
            return 1;
        }
        return 0;
    }
    if (opt.model_path.empty() || tokens_arg.empty()) {
        fprintf(stderr, "usage: nc-run -m model.gguf --tokens 1,2,3 [--gen N] [--ctx N] [--threads N]\n"
                        "              [--tokens-file f] [--expert-cache-mb N] [--hot-file f] [--batch N] [--spec] [--no-mtp] [--bf16] [--bf16-head]\n"
                        "              [--dump-logits file] [--dump-layers file] [--ablate file.abl] [--ablate-scale X]\n"
                        "       nc-run -m model.gguf --prompts-file ids.txt --dump-layers file     (one prompt per line)\n");
        return 1;
    }
    n_batch = (size_t) std::max(1, opt.n_batch);
    std::vector<int32_t> tokens;
    {
        std::stringstream ss(tokens_arg);
        std::string t;
        while (std::getline(ss, t, ',')) if (!t.empty()) tokens.push_back(atoi(t.c_str()));
    }
    if (batch_test) {
        // --parallel N sequences, each with a different part of the prompt, generate greedily:
        // one after the other on their own, then all in one pass per token; same tokens expected.
        try {
            nc::Engine eng(opt);
            const int N = eng.n_seq(), V = eng.n_vocab(), G = std::max(1, n_gen);
            std::vector<float> lg((size_t) 15 * V), one(V);
            const auto amax = [&](const float * l) { return (int32_t) (std::max_element(l, l + V) - l); };
            std::vector<std::vector<int32_t>> prompt(N), ref(N), got(N);
            const int KEEP = 24;                 // logits of the first steps, to compare
            std::vector<std::vector<float>> ref_lg(N);
            std::vector<double> err(N); std::vector<int> err_n(N);
            const auto cmp = [&](int k, size_t step, const float * l) {      // logits after token `step` of sequence k
                if (step >= (size_t) KEEP || step >= got[k].size() || !std::equal(got[k].begin(), got[k].begin() + step + 1, ref[k].begin())) return;
                const float * r = ref_lg[k].data() + step * V;
                double d = 0, n = 0;
                for (int i = 0; i < V; ++i) { d += (double) (l[i] - r[i]) * (l[i] - r[i]); n += (double) r[i] * r[i]; }
                err[k] = std::max(err[k], std::sqrt(d / n)); ++err_n[k];
            };
            for (int k = 0; k < N; ++k) {
                const size_t len = std::max<size_t>(8, tokens.size() * (N - k) / N), off = k == 0 ? 0 : std::min<size_t>(tokens.size() - len, k * 7);
                prompt[k].assign(tokens.begin() + off, tokens.begin() + off + len);
                prompt[k][0] = tokens[0];
            }
            const auto prefill = [&](int k) { eng.seq_use(k); eng.reset(); eng.decode(prompt[k].data(), (int) prompt[k].size(), one.data()); return amax(one.data()); };
            double t0 = now_ms(), t_ref = 0;
            for (int k = 0; k < N; ++k) {
                int32_t next = prefill(k);
                const double g0 = now_ms();
                for (int i = 0; i < G; ++i) {
                    ref[k].push_back(next); eng.decode(next, one.data()); next = amax(one.data());
                    if (i < KEEP) ref_lg[k].insert(ref_lg[k].end(), one.begin(), one.end());
                }
                t_ref += now_ms() - g0;
            }
            fprintf(stderr, "one after the other: %d x %d tokens, %.1f tok/s (prompts and all: %.1f s)\n", N, G, N * G * 1000.0 / t_ref, (now_ms() - t0) / 1000);
            for (int mode = 0; mode < (spec ? 2 : 1); ++mode) {
                std::vector<int32_t> next(N);
                for (int k = 0; k < N; ++k) { next[k] = prefill(k); got[k].clear(); err[k] = 0; err_n[k] = 0; }
                const double g0 = now_ms();
                int n_pass = 0, n_draft = 0, n_acc = 0;
                std::vector<nc::BatchItem> items;
                std::vector<int32_t> toks((size_t) N * 3);
                for (;;) {
                    items.clear();
                    int n_specs = 0;
                    for (int k = 0; k < N; ++k) {
                        if ((int) got[k].size() >= G) continue;
                        int32_t * t = toks.data() + (size_t) k * 3;
                        t[0] = next[k];
                        int ng = 0;
                        if (mode == 1 && n_specs < eng.spec_sets() && (int) got[k].size() + 3 <= G) {
                            eng.seq_use(k);
                            ng = eng.draft_plan(next[k], t + 1);
                            if (ng) ++n_specs;
                        }
                        items.push_back({k, t, 1 + ng});
                    }
                    if (items.empty()) break;
                    if (getenv("NC_BT_SOLO")) {       // baseline: the same loop, one sequence per pass
                        size_t r = 0;
                        for (const nc::BatchItem & it : items) { eng.decode_batch(&it, 1, lg.data() + r * V); r += it.n; }
                    } else
                    eng.decode_batch(items.data(), (int) items.size(), lg.data());
                    ++n_pass;
                    size_t row = 0;
                    for (const nc::BatchItem & it : items) {
                        const int k = it.seq, ng = it.n - 1;
                        got[k].push_back(it.tokens[0]);
                        cmp(k, got[k].size() - 1, lg.data() + row * V);
                        int acc = 0;
                        int32_t t = amax(lg.data() + row * V);
                        while (acc < ng && t == it.tokens[1 + acc]) {
                            got[k].push_back(t); ++acc;
                            cmp(k, got[k].size() - 1, lg.data() + (row + acc) * V);
                            t = amax(lg.data() + (row + acc) * V);
                        }
                        if (acc < ng) { eng.seq_use(k); eng.reject(ng - acc); }
                        n_draft += ng; n_acc += acc;
                        next[k] = t;
                        row += it.n;
                    }
                }
                const double ms = now_ms() - g0;
                size_t total = 0; int same = 0;
                for (int k = 0; k < N; ++k) {
                    got[k].resize(std::min<size_t>(got[k].size(), G));
                    total += got[k].size();
                    size_t eq = 0;
                    while (eq < got[k].size() && got[k][eq] == ref[k][eq]) ++eq;
                    same += eq == got[k].size();
                    fprintf(stderr, "  sequence %d (prompt %zu): %zu of %zu tokens as on its own; logits of %d steps differ by at most %.1e\n", k, prompt[k].size(), eq, got[k].size(), err_n[k], err[k]);
                }
                fprintf(stderr, "%s: %zu tokens in %d passes, %.1f tok/s in total, %.1f per sequence", mode ? "in one pass, with guesses" : "in one pass", total, n_pass,
                        total * 1000.0 / ms, total * 1000.0 / ms / N);
                if (mode) fprintf(stderr, ", guesses accepted %d of %d", n_acc, n_draft);
                fprintf(stderr, "; %d of %d sequences identical\n", same, N);
            }
        } catch (const std::exception & e) {
            fprintf(stderr, "error: %s\n", e.what());
            return 1;
        }
        return 0;
    }
    try {
        nc::Engine eng(opt);
        std::vector<float> logits(eng.n_vocab());
        FILE * fl = dump_logits.empty() ? nullptr : fopen(dump_logits.c_str(), "wb");

        double t0 = now_ms();
        const size_t n_head_tok = dump_layers.empty() ? tokens.size() : tokens.size() - 1;
        std::vector<float> all;
        const size_t step = fl ? std::max<size_t>(n_batch, getenv("NC_DUMP_STEP") ? atoi(getenv("NC_DUMP_STEP")) : 0) : std::max<size_t>(1, n_head_tok);   // the engine splits a prompt itself
        for (size_t i = 0; i < n_head_tok; i += step) {
            const int n = (int) std::min<size_t>(step, n_head_tok - i);
            if (fl) all.resize((size_t) n * eng.n_vocab());
            eng.decode(tokens.data() + i, n, logits.data(), fl ? all.data() : nullptr);
            if (fl) fwrite(all.data(), sizeof(float), all.size(), fl);
        }
        if (n_head_tok < tokens.size()) {   // the last token alone, with the layer dump
            eng.set_dump_layers(true);
            eng.decode(tokens.back(), logits.data());
            if (fl) fwrite(logits.data(), sizeof(float), logits.size(), fl);
        }
        double t1 = now_ms();
        fprintf(stderr, "prompt: %zu tokens in %.2f s, %.1f tok/s\n", tokens.size(), (t1 - t0) / 1000,
                tokens.size() * 1000.0 / (t1 - t0));
        if (fl) fclose(fl);
        if (!dump_layers.empty()) {
            FILE * f = fopen(dump_layers.c_str(), "wb");
            for (const auto & d : eng.layer_dumps()) fwrite(d.data(), sizeof(float), d.size(), f);
            fclose(f);
            eng.set_dump_layers(false);
        }
        int best = (int) (std::max_element(logits.begin(), logits.end()) - logits.begin());
        printf("argmax after prompt: %d (%.4f)\n", best, logits[best]);
        if (getenv("NC_TOP2")) {
            int second = best == 0 ? 1 : 0;
            for (int i = 0; i < (int) logits.size(); ++i) if (i != best && logits[i] > logits[second]) second = i;
            fprintf(stderr, "runner-up: %d (%.4f)\n", second, logits[second]);
        }
        if (const char * fp = getenv("NC_FAKE_POS")) {
            // speed at a long context without reading one: jump, then time a prefill chunk
            eng.debug_jump(atoi(fp));
            const int k = (int) std::min<size_t>(tokens.size(), getenv("NC_FAKE_N") ? atoi(getenv("NC_FAKE_N")) : 1024);
            const double a0 = now_ms();
            if (k > 0) eng.decode(tokens.data(), k, logits.data(), nullptr);
            fprintf(stderr, "at position %d: %d tokens in %.2f s, %.1f tok/s\n", atoi(fp), k, (now_ms() - a0) / 1000, k * 1000.0 / (now_ms() - a0));
        }

        if (n_gen > 0) {
            const nc::Timings before = eng.timings();
            t0 = now_ms();
            printf("generated:");
            int n_draft = 0, n_accept = 0, n_pass = 0, n_plain = 0;
            std::vector<float> ls;
            for (int i = 0; i < n_gen; ++i) {
                printf(" %d", best);
                fflush(stdout);
                if (!spec) {
                    eng.decode(best, logits.data());
                    best = (int) (std::max_element(logits.begin(), logits.end()) - logits.begin());
                    continue;
                }
                // speculative: the MTP head guesses the token after `best` (and maybe one more), all go through together
                int32_t toks[3] = {best, -1, -1};
                const int ng = eng.draft_plan(best, toks + 1);
                if (ng == 0) {
                    eng.decode(best, logits.data());
                    best = (int) (std::max_element(logits.begin(), logits.end()) - logits.begin());
                    ++n_plain;
                    continue;
                }
                const size_t V = logits.size();
                ls.resize(3 * V);
                eng.decode_spec(toks, ng + 1, ls.data());
                n_draft += ng; ++n_pass;
                int k = 0;
                int next = (int) (std::max_element(ls.begin(), ls.begin() + V) - ls.begin());
                while (k < ng && next == toks[1 + k]) {
                    ++n_accept; ++i; ++k;
                    printf(" %d", next);
                    next = (int) (std::max_element(ls.begin() + k * V, ls.begin() + (k + 1) * V) - ls.begin() - k * V);
                }
                if (k < ng) eng.reject(ng - k);
                best = next;
            }
            if (spec) fprintf(stderr, "\nspeculation: %d of %d guesses accepted (%.0f %%), %d passes with guesses, %d without\n", n_accept, n_draft, 100.0 * n_accept / std::max(1, n_draft), n_pass, n_plain);
            t1 = now_ms();
            const nc::Timings & tm = eng.timings();
            printf("\n");
            fprintf(stderr, "gen: %d tokens, %.2f tok/s (%.1f ms/token: gpu %.1f, cpu experts %.1f)\n",
                    n_gen, n_gen * 1000.0 / (t1 - t0), (t1 - t0) / n_gen,
                    (tm.dense_ms - before.dense_ms) / n_gen, (tm.expert_ms - before.expert_ms) / n_gen);
            fprintf(stderr, "experts: %.1f %% on the GPU, %llu uploads (%.1f ms)\n",
                    100.0 * (tm.expert_hits - before.expert_hits) / std::max<uint64_t>(1, tm.expert_calls - before.expert_calls),
                    (unsigned long long) (tm.expert_uploads - before.expert_uploads), tm.upload_ms - before.upload_ms);
        }
    } catch (const std::exception & e) {
        fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}

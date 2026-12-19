// nc-server: OpenAI-compatible HTTP server around the engine. One request at a time.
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
    std::vector<int32_t> prompt;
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
    Session(const nc::EngineOptions & opt, bool spec) : eng_(opt), tok_(eng_.gguf()), logits_(eng_.n_vocab()), spec_(spec) {}

    const nc::Tokenizer & tok() const { return tok_; }
    int n_ctx() const { return eng_.n_ctx(); }

    // Runs one generation. on_delta(content, reasoning) is called with new text and returns
    // false to abort (client gone). Tool calls arrive in the result.
    GenResult generate(const GenRequest & rq, const std::function<bool(const std::string &, const std::string &)> & on_delta) {
        std::lock_guard<std::mutex> lk(mu_);
        GenResult out;
        const int n_prompt = (int) rq.prompt.size();
        if (n_prompt + 8 > eng_.n_ctx())
            throw HttpError{400, "the prompt has " + std::to_string(n_prompt) + " tokens, the context holds " + std::to_string(eng_.n_ctx())};

        // reuse what the engine already holds: the whole state if the prompt extends it,
        // else the checkpoint taken at the end of the previous prompt
        size_t lcp = 0;
        while (lcp < ctx_.size() && lcp < rq.prompt.size() && ctx_[lcp] == rq.prompt[lcp]) ++lcp;
        const double t0 = now_ms();
        if (lcp == ctx_.size() && lcp < rq.prompt.size()) {
            // extends the current state
        } else if (eng_.checkpoint_pos() > 0 && (int) lcp >= eng_.checkpoint_pos() && eng_.checkpoint_pos() < n_prompt) {
            eng_.rollback();
            ctx_.resize(eng_.checkpoint_pos());
        } else {
            eng_.reset();
            ctx_.clear();
        }
        out.cached_n = (int) ctx_.size();
        out.prompt_n = n_prompt;
        eng_.decode(rq.prompt.data() + ctx_.size(), n_prompt - (int) ctx_.size(), logits_.data());
        ctx_ = rq.prompt;
        eng_.checkpoint();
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
        // (an accepted guess), then logits_ are the ones after it.
        const bool spec = spec_ && eng_.has_mtp();
        int32_t next = sampler.sample(logits_.data(), (int) logits_.size());
        bool next_decoded = false;         // `next` is an accepted guess: already in the engine
        std::vector<int32_t> accepted;     // more accepted guesses behind it
        int32_t follow = -1;               // the token after them (not decoded yet)
        const int V = (int) logits_.size();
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
            const int ng = spec ? eng_.draft_plan(next, toks + 1) : 0;
            if (ng > 0) {
                // `next` and the head's guesses for the tokens after it go through the trunk in one pass
                spec_l1_.resize((size_t) 3 * V);
                eng_.decode_spec(toks, ng + 1, spec_l1_.data());
                ctx_.push_back(next);
                out.drafted_n += ng;
                int k = 0;
                int32_t t = sampler.sample(spec_l1_.data(), V);
                while (k < ng && t == toks[1 + k]) {
                    ctx_.push_back(t); accepted.push_back(t); ++out.accepted_n; ++k;
                    t = sampler.sample(spec_l1_.data() + (size_t) k * V, V);
                }
                if (k < ng) eng_.reject(ng - k);
                follow = t;
                if (!accepted.empty()) { next = accepted.front(); accepted.erase(accepted.begin()); next_decoded = true; }
                else next = follow;
                continue;
            }
            eng_.decode(next, logits_.data());
            ctx_.push_back(next);
            next = sampler.sample(logits_.data(), V);
        }
        if (!aborted && !stopped) {
            std::string c, r;
            parser.finish(c, r);
            emit(rq, out, held, max_stop, c, r, true, stopped, on_delta);
        }
        out.calls = parser.tool_calls();
        if (!out.calls.empty() && out.finish == "stop") out.finish = "tool_calls";
        out.predicted_ms = now_ms() - t1;
        const nc::Timings & tm = eng_.timings();
        fprintf(stderr, "request: prompt %d tokens (%d cached) in %.2f s, generated %d in %.2f s (%.1f tok/s), guesses accepted %d/%d, experts on GPU %.0f %%\n",
                out.prompt_n, out.cached_n, out.prompt_ms / 1000, out.predicted_n, out.predicted_ms / 1000,
                out.predicted_n * 1000.0 / std::max(1.0, out.predicted_ms), out.accepted_n, out.drafted_n,
                100.0 * (tm.expert_hits - last_hits_) / std::max<uint64_t>(1, tm.expert_calls - last_calls_));
        last_hits_ = tm.expert_hits; last_calls_ = tm.expert_calls;
        return out;
    }

private:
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
    std::vector<float> logits_, spec_l1_;
    bool spec_ = true;
    std::vector<int32_t> ctx_;       // the tokens the engine state stands for
    std::mutex mu_;
    uint64_t last_hits_ = 0, last_calls_ = 0;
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
        else if (a == "--ablate") opt.ablate_file = next();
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
                        "                 [--ablate file.abl] [--ablate-scale X]\n");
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
                send_json(res, e.status, error_body(e.message, "invalid_request_error"));
            } catch (const std::exception & e) {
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
                send(error_body(e.message, "invalid_request_error"));
            } catch (const std::exception & e) {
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
            const std::vector<int32_t> ids = nc::render_chat(session->tok(), chat_params(body));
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
            rq.prompt = nc::render_chat(session->tok(), chat_params(body));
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

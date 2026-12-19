#include "chat.hpp"

namespace nc {

namespace {

void dumps_to(const json & j, std::string & o) {
    if (j.is_object()) {
        o += '{';
        bool first = true;
        for (auto it = j.begin(); it != j.end(); ++it) {
            if (!first) o += ", ";
            first = false;
            o += json(it.key()).dump(-1, ' ', false, json::error_handler_t::replace);
            o += ": ";
            dumps_to(it.value(), o);
        }
        o += '}';
    } else if (j.is_array()) {
        o += '[';
        for (size_t i = 0; i < j.size(); ++i) {
            if (i) o += ", ";
            dumps_to(j[i], o);
        }
        o += ']';
    } else {
        o += j.dump(-1, ' ', false, json::error_handler_t::replace);
    }
}

struct Builder {
    const Tokenizer & tok;
    std::vector<int32_t> ids;
    std::string text;
    std::vector<json> * images = nullptr;

    void flush() {
        if (!text.empty()) { tok.encode(text, ids, false); text.clear(); }
    }
    void special(const char * name) {
        flush();
        const int32_t id = tok.special(name);
        if (id < 0) throw ChatError(std::string("tokenizer has no ") + name);
        ids.push_back(id);
    }
};

struct TextState { bool text = false; };

std::string str_or_empty(const json & m, const char * key) {
    return m.contains(key) && m[key].is_string() ? m[key].get<std::string>() : std::string();
}

// the template's content() macro
void content(Builder & b, const json & m, TextState & st) {
    if (!m.contains("content") || m["content"].is_null()) return;
    const json & c = m["content"];
    std::string sep = st.text ? "\n\n" : "";
    const std::string role = str_or_empty(m, "role");
    if (c.is_string()) {
        const std::string s = c.get<std::string>();
        if (s.empty()) return;
        b.text += sep + s;
        st.text = true;
    } else if (c.is_array()) {
        for (const json & part : c) {
            const std::string type = str_or_empty(part, "type");
            if (type == "text") {
                const std::string t = str_or_empty(part, "text");
                if (!t.empty()) { b.text += sep + t; sep.clear(); st.text = true; }
            } else if (type == "thinking" && role == "assistant") {
                b.special("[THINK]");
                b.text += str_or_empty(part, "thinking");
                sep.clear(); st.text = false;
                if (!part.contains("closed") || part["closed"].get<bool>()) b.special("[/THINK]");
            } else if ((type == "image" || type == "image_url") && (role == "user" || role == "tool")) {
                if (!b.images) throw ChatError("images are not supported: the server runs without a vision encoder (--mmproj)");
                b.special("[IMG]");
                b.images->push_back(part);
                sep.clear(); st.text = false;
            } else {
                throw ChatError("Unsupported content for " + role);
            }
        }
    } else {
        throw ChatError("message content must be a string or an array of parts");
    }
}

} // namespace

std::string dumps(const json & j) {
    std::string o;
    dumps_to(j, o);
    return o;
}

std::vector<int32_t> render_chat(const Tokenizer & tok, const ChatParams & p, std::vector<json> * images) {
    if (!p.messages.is_array() || p.messages.empty()) throw ChatError("messages must be a non-empty array");
    if (p.reasoning_effort != "low" && p.reasoning_effort != "high" && p.reasoning_effort != "max")
        throw ChatError("reasoning_effort must be low, high or max");
    Builder b{tok, {}, {}, images};
    b.ids.push_back(tok.bos());
    TextState ns;
    bool first_user = true;
    json calls = json::array();
    std::vector<const json *> results;
    const json & msgs = p.messages;
    const size_t n = msgs.size();
    for (size_t i = 0; i < n; ++i) {
        const json & m = msgs[i];
        if (!m.is_object()) throw ChatError("messages must be objects");
        const std::string role = str_or_empty(m, "role");
        const bool first = i == 0 || str_or_empty(msgs[i - 1], "role") != role;
        const bool last = i + 1 == n || str_or_empty(msgs[i + 1], "role") != role;
        if (first || role == "system") ns.text = false;
        if (role == "system") {
            b.special("[SYSTEM_PROMPT]");
            content(b, m, ns);
            b.special("[/SYSTEM_PROMPT]");
        } else if (role == "user") {
            if (first_user) {
                first_user = false;
                if (p.tools.is_array() && !p.tools.empty()) {
                    b.special("[AVAILABLE_TOOLS]");
                    b.text += '[';
                    for (size_t k = 0; k < p.tools.size(); ++k) {
                        const json & fn = p.tools[k].contains("function") ? p.tools[k]["function"] : p.tools[k];
                        json spec = json::object();
                        spec["name"] = fn.value("name", "");
                        spec["description"] = fn.contains("description") && fn["description"].is_string() ? fn["description"] : json("");
                        spec["parameters"] = fn.contains("parameters") && !fn["parameters"].is_null() ? fn["parameters"] : json::object();
                        json t = json::object();
                        t["type"] = "function";
                        t["function"] = spec;
                        if (k) b.text += ", ";
                        b.text += dumps(t);
                    }
                    b.text += ']';
                    b.special("[/AVAILABLE_TOOLS]");
                }
                json settings = json::object();
                if (!p.json_schema.is_null()) settings["json_schema"] = p.json_schema;
                settings["reasoning_effort"] = p.reasoning_effort;
                b.special("[MODEL_SETTINGS]");
                b.text += dumps(settings);
                b.special("[/MODEL_SETTINGS]");
            }
            if (first) b.special("[INST]");
            content(b, m, ns);
            if (last) b.special("[/INST]");
        } else if (role == "assistant") {
            const std::string rc = str_or_empty(m, "reasoning_content");
            if (!rc.empty()) {
                b.special("[THINK]");
                b.text += rc;
                b.special("[/THINK]");
                ns.text = false;
            }
            content(b, m, ns);
            if (first) calls = json::array();
            if (m.contains("tool_calls") && m["tool_calls"].is_array())
                for (const json & c : m["tool_calls"]) calls.push_back(c);
            if (last) {
                for (const json & c : calls) {
                    const json & fn = c.contains("function") ? c["function"] : c;
                    b.special("[TOOL_CALLS]");
                    b.text += fn.value("name", "");
                    b.special("[ARGS]");
                    if (fn.contains("arguments") && fn["arguments"].is_string()) b.text += fn["arguments"].get<std::string>();
                    else b.text += dumps(fn.contains("arguments") && !fn["arguments"].is_null() ? fn["arguments"] : json::object());
                }
                const bool prefix = m.contains("prefix") && m["prefix"].is_boolean() && m["prefix"].get<bool>();
                if (!prefix) { b.flush(); b.ids.push_back(tok.eos()); }
            }
        } else if (role == "tool") {
            results.push_back(&m);
            if (last) {
                auto emit = [&](const json & r) {
                    TextState fresh;
                    b.special("[TOOL_RESULTS]");
                    content(b, r, fresh);
                    b.special("[/TOOL_RESULTS]");
                };
                std::vector<std::string> ids;
                for (const json & c : calls) { const std::string id = str_or_empty(c, "id"); if (!id.empty()) ids.push_back(id); }
                for (const std::string & id : ids)
                    for (const json * r : results) if (str_or_empty(*r, "tool_call_id") == id) emit(*r);
                for (const json * r : results) {
                    const std::string rid = str_or_empty(*r, "tool_call_id");
                    if (rid.empty() || std::find(ids.begin(), ids.end(), rid) == ids.end()) emit(*r);
                }
                results.clear();
                calls = json::array();
            }
        } else {
            throw ChatError("Unsupported role: " + role);
        }
    }
    b.flush();
    return b.ids;
}

OutputParser::OutputParser(const Tokenizer & tok) : tok_(tok) {
    t_think_ = tok.special("[THINK]"); t_think_end_ = tok.special("[/THINK]");
    t_calls_ = tok.special("[TOOL_CALLS]"); t_args_ = tok.special("[ARGS]"); t_call_id_ = tok.special("[CALL_ID]");
}

// The longest prefix of `pending` that is complete UTF-8 (everything if `all`).
std::string OutputParser::take_valid(std::string & pending, bool all) {
    size_t cut = pending.size();
    if (!all) {
        // hold back a trailing incomplete sequence (at most 3 bytes)
        for (size_t back = 1; back <= 3 && back <= pending.size(); ++back) {
            const uint8_t c = (uint8_t) pending[pending.size() - back];
            if ((c & 0xC0) == 0x80) continue;                 // continuation byte, look further back
            const size_t need = c >= 0xF0 ? 4 : c >= 0xE0 ? 3 : c >= 0xC0 ? 2 : 1;
            if (need > back) cut = pending.size() - back;
            break;
        }
    }
    std::string out = pending.substr(0, cut);
    pending.erase(0, cut);
    return out;
}

void OutputParser::emit(const std::string & bytes, std::string & c, std::string & r) {
    switch (mode_) {
        case Mode::content:   pend_content_ += bytes; c += take_valid(pend_content_, false); break;
        case Mode::reasoning: pend_reasoning_ += bytes; r += take_valid(pend_reasoning_, false); break;
        case Mode::call_name: calls_.back().name += bytes; break;
        case Mode::call_id:   calls_.back().id += bytes; break;
        case Mode::call_args: calls_.back().arguments += bytes; break;
    }
}

void OutputParser::feed(int32_t id, std::string & c, std::string & r) {
    if (id == t_think_) { c += take_valid(pend_content_, true); mode_ = Mode::reasoning; return; }
    if (id == t_think_end_) { r += take_valid(pend_reasoning_, true); mode_ = Mode::content; return; }
    if (id == t_calls_) {
        c += take_valid(pend_content_, true); r += take_valid(pend_reasoning_, true);
        calls_.emplace_back();
        mode_ = Mode::call_name;
        return;
    }
    if (id == t_call_id_ && mode_ == Mode::call_name) { mode_ = Mode::call_id; return; }
    if (id == t_args_ && (mode_ == Mode::call_name || mode_ == Mode::call_id)) { mode_ = Mode::call_args; return; }
    if (tok_.is_control(id)) return;
    emit(tok_.piece(id), c, r);
}

void OutputParser::finish(std::string & c, std::string & r) {
    c += take_valid(pend_content_, true);
    r += take_valid(pend_reasoning_, true);
}

} // namespace nc

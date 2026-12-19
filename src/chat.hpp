// The model's chat template (docs/chat_template.jinja) written out in C++, rendering
// straight to token ids: control tokens come only from the structure, never from
// message text, so "[INST]" typed by a user stays text.
#pragma once
#include "tokenizer.hpp"

#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <vector>

namespace nc {

using json = nlohmann::ordered_json;

struct ChatError : std::runtime_error { using std::runtime_error::runtime_error; };

struct ChatParams {
    json messages = json::array();
    json tools;                           // array or null
    std::string reasoning_effort = "high";   // low | high | max
    json json_schema;                     // null: none
};

// Python-style json.dumps(x, ensure_ascii=False): ", " and ": " separators, keys in insertion order.
std::string dumps(const json & j);

// Prompt token ids including BOS. Throws ChatError on unsupported input.
// With `images`, image parts of user and tool messages are allowed: each becomes one [IMG]
// token in the result (to be replaced by the image's positions) and its part is appended to
// `images`, in order.
std::vector<int32_t> render_chat(const Tokenizer & tok, const ChatParams & p, std::vector<json> * images = nullptr);

// Incremental parser for the generated tokens: splits reasoning ([THINK]..[/THINK]),
// answer text and tool calls ([TOOL_CALLS]name[ARGS]{...}).
class OutputParser {
public:
    explicit OutputParser(const Tokenizer & tok);

    struct ToolCall { std::string name, id, arguments; };

    // Feed one generated token. Appends newly completed, valid UTF-8 text to
    // content_delta / reasoning_delta.
    void feed(int32_t id, std::string & content_delta, std::string & reasoning_delta);
    // End of generation: flush held-back bytes.
    void finish(std::string & content_delta, std::string & reasoning_delta);

    const std::vector<ToolCall> & tool_calls() const { return calls_; }

private:
    enum class Mode { content, reasoning, call_name, call_id, call_args };
    void emit(const std::string & bytes, std::string & c, std::string & r);
    static std::string take_valid(std::string & pending, bool all);

    const Tokenizer & tok_;
    Mode mode_ = Mode::content;
    std::string pend_content_, pend_reasoning_;
    std::vector<ToolCall> calls_;
    int32_t t_think_, t_think_end_, t_calls_, t_args_, t_call_id_;
};

} // namespace nc

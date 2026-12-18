// Tekken tokenizer as stored in the GGUF: byte-level BPE (GPT-2 byte encoding, merges by
// rank) behind the "tekken-num3" pre-tokenizer. Follows llama.cpp token for token.
#pragma once
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace nc {

class Gguf;

class Tokenizer {
public:
    explicit Tokenizer(const Gguf & gg);

    // Plain text to ids. No BOS. With parse_special, control tokens written out in the
    // text ("[INST]") become their ids; otherwise they are tokenized as text.
    void encode(std::string_view text, std::vector<int32_t> & out, bool parse_special = false) const;

    // Raw bytes of one token (control tokens: their name if `special`, else nothing).
    std::string piece(int32_t id, bool special = false) const;

    int32_t special(const std::string & name) const;   // "[INST]" -> id, -1 if unknown
    bool is_control(int32_t id) const { return id >= 0 && id < (int32_t) type_.size() && type_[id] == 3; }
    int32_t bos() const { return bos_; }
    int32_t eos() const { return eos_; }
    int n_vocab() const { return (int) text_.size(); }

    // Pre-tokenizer only (exposed for tests): split into words.
    static std::vector<std::string_view> split(std::string_view text);

private:
    void bpe_word(std::string_view word, std::vector<int32_t> & out) const;

    std::vector<std::string> text_;      // token strings, byte-encoded
    std::vector<std::string> bytes_;     // token bytes, decoded
    std::vector<int32_t> type_;
    std::unordered_map<std::string, int32_t> to_id_;
    std::unordered_map<std::string, int32_t> rank_;   // "left right" -> merge rank
    std::vector<std::pair<std::string, int32_t>> specials_;   // longest first
    int32_t bos_ = 1, eos_ = 2;
};

} // namespace nc

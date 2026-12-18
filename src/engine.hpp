#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace nc {

struct EngineOptions {
    std::string model_path;
    int n_ctx = 8192;
    int n_threads = 8;             // CPU threads for expert misses (physical cores)
    int n_batch = 4096;            // tokens per forward pass during prefill: 1024 and more go through the large-batch path
    int n_wide = 16384;            // tokens that share one expert pass per layer during prefill (sub-batches of n_batch)
    int expert_cache_mb = -1;      // VRAM for hot experts; -1: whatever is free, 0: off
    bool fp8 = true;               // dense weights as FP8 E4M3 blocks (the trained format) instead of BF16
    bool fp8_head = true;          // also the output head
    bool kv_q8 = true;             // KV cache as 8-bit blocks with fp16 scales (5 KB per token) instead of fp32 (20 KB)
    bool mtp = true;               // load the MTP head (layer after the trunk) for speculative decoding
    std::string hot_file;          // expert usage, loaded at start (preload) and saved at exit
};

struct Timings {
    double dense_ms = 0, expert_ms = 0;
    double upload_ms = 0;
    uint64_t tokens = 0, expert_calls = 0, expert_hits = 0, expert_uploads = 0;
};

class Engine {
public:
    explicit Engine(const EngineOptions & opt);
    ~Engine();

    int n_vocab() const;
    int n_embd() const;
    int pos() const;
    void reset();
    // One checkpoint of the recurrent state: rollback() returns to the position where
    // checkpoint() was called (used to drop a generated answer and continue the prompt).
    void checkpoint();
    bool rollback();
    int checkpoint_pos() const;   // -1: none
    int n_ctx() const;
    const class Gguf & gguf() const;

    // Runs one token through the trunk. If logits != nullptr, also computes the
    // output logits into it (n_vocab floats).
    void decode(int32_t token, float * logits);
    // Batched (prefill): logits_last [n_vocab] of the final token, logits_all [n][n_vocab]; either may be null.
    void decode(const int32_t * tokens, int n, float * logits_last, float * logits_all = nullptr);

    // Speculative decoding with the model's MTP head.
    //   draft(next):  `next` is the token about to be decoded; returns the head's guess for the one after it.
    //   decode_spec(next, guess, l_next, l_guess): both in one pass; l_next are the logits after `next`
    //                 (they decide whether the guess holds), l_guess the logits after the guess.
    //   reject():     the guess was wrong: drop it again (the state is as after `next`).
    bool has_mtp() const;
    int32_t draft(int32_t next);
    void decode_spec(int32_t next, int32_t guess, float * logits_next, float * logits_guess);
    void reject();
    void debug_jump(int pos);      // benchmark only: continue as if the context held `pos` tokens

    // Debug: copy of the residual streams [n_embd][3] after layer il of the last decode.
    void set_dump_layers(bool on);
    const std::vector<std::vector<float>> & layer_dumps() const;
    const Timings & timings() const;

private:
    struct Impl;
    std::unique_ptr<Impl> p_;
};

} // namespace nc

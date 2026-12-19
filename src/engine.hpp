#pragma once
#include "image.hpp"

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
    int n_parallel = 1;            // sequences (conversations) the engine holds at once; decode_batch() runs several in one pass
    std::string ablate_file;       // .abl file: a direction that is removed from everything written to the residual streams
    float ablate_scale = 1.0f;     // how much of it is removed (0: off)
    std::string mmproj_file;       // the vision encoder (the mmproj GGUF llama.cpp uses, F16): images as input
    std::string down_file;         // the experts' down matrices by columns; written once if missing (24 GB), then used instead of the GGUF's
};

struct BatchItem { int seq; const int32_t * tokens; int n; };   // n tokens of one sequence: the next one and up to 2 guesses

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
    //   draft_plan(next, guesses): `next` is the token about to be decoded; the head guesses the
    //                 token after it and, if it is very sure, the one after that. Returns how many
    //                 guesses should go along (0 to 2), by the head's confidence.
    //   decode_spec(tokens, n, logits): `next` and the guesses in one pass; logits [n][n_vocab],
    //                 row i are the logits after token i (row 0 decides whether guess 1 holds, ...).
    //   reject(n):    the last n guesses were wrong: drop them (the state is as before them).
    //   draft / draft_more / draft_confidence: the single steps of draft_plan.
    bool has_mtp() const;
    int draft_plan(int32_t next, int32_t * guesses);
    void decode_spec(const int32_t * tokens, int n, float * logits);
    void reject(int n_drop);
    int32_t draft(int32_t next);
    float draft_confidence() const;
    int32_t draft_more(int32_t guess);
    void debug_jump(int pos);      // benchmark only: continue as if the context held `pos` tokens

    // Sequences. The calls above and below act on the bound sequence (0 at start). The attention
    // caches of all sequences share --ctx positions.
    //   decode_batch(items, n, logits): one pass over the next tokens of several sequences (and
    //                 their guesses); logits [sum of tokens][n_vocab] in item order. Then, per
    //                 sequence with guesses: seq_use(), reject() as after decode_spec. At most
    //                 spec_sets() items may carry guesses, 15 tokens in all.
    //   seq_release(): the bound sequence forgets its state and gives its cache positions back.
    int n_seq() const;
    int seq() const;
    void seq_use(int s);
    void seq_release();
    int spec_sets() const;
    void decode_batch(const BatchItem * items, int n_items, float * logits);

    // Images (with EngineOptions::mmproj_file). encode_image() turns preprocessed pixels
    // ([3][h][w], see image.hpp) into the vectors of the image's positions: per row its tokens and,
    // behind every row but the last, the [IMG_BREAK] vector. embd_set(pos, rows) makes the bound
    // sequence read them at positions pos .. instead of the embeddings of the tokens that
    // decode() gets there (pass any token, e.g. [IMG]); pos must not be decoded yet, and vectors
    // set earlier for positions from pos on are dropped. reset() drops all.
    bool has_vision() const;
    VisionInfo vision_info() const;
    void encode_image(const float * chw, int w, int h, std::vector<float> & rows);
    void embd_set(int pos, std::shared_ptr<const std::vector<float>> rows);

    // Debug: copy of the residual streams [n_embd][3] after layer il of the last decode.
    void set_dump_layers(bool on);
    const std::vector<std::vector<float>> & layer_dumps() const;
    const Timings & timings() const;

private:
    struct Impl;
    std::unique_ptr<Impl> p_;
};

} // namespace nc

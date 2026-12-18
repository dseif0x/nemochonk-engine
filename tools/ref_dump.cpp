// Reference dumper against libllama (CPU backend): logits per position and the
// residual streams after every layer for the last token ("l_out-N").
// usage: ref_dump model.gguf "1,2,3" logits.bin layers.bin
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <sstream>
#include <string>
#include <vector>

static std::map<int, std::vector<float>> g_layers;
static bool g_capture = false;

// optional MoE intermediates of one layer (REF_MOE_LAYER, REF_MOE_FILE)
static FILE * g_moe = nullptr;
static int g_moe_layer = -1;

static void moe_rec(const char * name, struct ggml_tensor * t) {
    char nm[64] = {0};
    snprintf(nm, sizeof(nm), "%s", name);
    const int32_t type = t->type;
    const int64_t n = ggml_nbytes(t);
    std::vector<char> v(n);
    ggml_backend_tensor_get(t, v.data(), 0, n);
    fwrite(nm, 1, 64, g_moe); fwrite(&type, 4, 1, g_moe); fwrite(&n, 8, 1, g_moe);
    fwrite(v.data(), 1, n, g_moe);
    fprintf(stderr, "moe rec %s type %d [%lld %lld %lld] bytes %lld\n", nm, type,
            (long long) t->ne[0], (long long) t->ne[1], (long long) t->ne[2], (long long) n);
}

static bool moe_want(const struct ggml_tensor * t) {
    if (!g_moe) return false;
    const char * dash = strrchr(t->name, '-');
    return strncmp(t->name, "ffn_moe_", 8) == 0 && dash && atoi(dash + 1) == g_moe_layer;
}

static bool cb_eval(struct ggml_tensor * t, bool ask, void *) {
    if (!g_capture) return false;
    if (moe_want(t)) {
        if (ask) return true;
        moe_rec(t->name, t);
        if (strncmp(t->name, "ffn_moe_up-", 11) == 0 || strncmp(t->name, "ffn_moe_down-", 13) == 0) {
            std::string b(t->name);
            if (t->src[1]) moe_rec((b + ".x").c_str(), t->src[1]);
            if (t->src[2]) moe_rec((b + ".ids").c_str(), t->src[2]);
        }
        return true;
    }
    const bool want = strncmp(t->name, "l_out-", 6) == 0;
    if (ask) return want;
    if (want) {
        const int il = atoi(t->name + 6);
        const size_t n = ggml_nbytes(t);
        std::vector<float> v(n / sizeof(float));
        ggml_backend_tensor_get(t, v.data(), 0, n);
        // batch of 1: [3][n_embd]
        g_layers[il] = std::move(v);
    }
    return true;
}

int main(int argc, char ** argv) {
    if (argc < 5) { fprintf(stderr, "usage: ref_dump model tokens logits.bin layers.bin\n"); return 1; }
    std::vector<llama_token> tokens;
    { std::stringstream ss(argv[2]); std::string s; while (std::getline(ss, s, ',')) tokens.push_back(atoi(s.c_str())); }

    if (getenv("REF_MOE_FILE")) {
        g_moe = fopen(getenv("REF_MOE_FILE"), "wb");
        g_moe_layer = getenv("REF_MOE_LAYER") ? atoi(getenv("REF_MOE_LAYER")) : 4;
    }
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 1;
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 4096; cp.n_batch = 256; cp.n_ubatch = 256;
    cp.n_threads = 8; cp.n_threads_batch = 8;
    cp.cb_eval = cb_eval;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) return 1;
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));

    FILE * fl = fopen(argv[3], "wb");
    // REF_SKIP=N: the first N tokens go through in batches, without logits (long prompts)
    size_t skip = getenv("REF_SKIP") ? (size_t) atoi(getenv("REF_SKIP")) : 0;
    if (skip > tokens.size()) skip = tokens.size();
    for (size_t i = 0; i < skip; i += 256) {
        const int n = (int) std::min<size_t>(256, skip - i);
        llama_batch b = llama_batch_get_one(&tokens[i], n);
        if (llama_decode(ctx, b) != 0) { fprintf(stderr, "decode failed\n"); return 1; }
        fprintf(stderr, "batch %zu/%zu\n", i + n, skip);
    }
    for (size_t i = skip; i < tokens.size(); ++i) {
        g_capture = i + 1 == tokens.size();
        llama_batch b = llama_batch_get_one(&tokens[i], 1);
        if (llama_decode(ctx, b) != 0) { fprintf(stderr, "decode failed\n"); return 1; }
        fwrite(llama_get_logits_ith(ctx, -1), sizeof(float), n_vocab, fl);
        fprintf(stderr, "token %zu/%zu\n", i + 1, tokens.size());
    }
    fclose(fl);
    FILE * fy = fopen(argv[4], "wb");
    for (auto & [il, v] : g_layers) fwrite(v.data(), sizeof(float), v.size(), fy);
    fclose(fy);
    if (g_moe) fclose(g_moe);
    fprintf(stderr, "layers captured: %zu\n", g_layers.size());
    llama_free(ctx);
    llama_model_free(model);
    return 0;
}

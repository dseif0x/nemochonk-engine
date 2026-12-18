# nemochonk-engine

A single-purpose inference engine for **NemoChonk Nano 95B-A7B** on one machine:
an RTX 4070 SUPER (12 GB) plus an AVX-512 desktop CPU with 64 GB RAM.

No framework, no graph, no backends: C++20 and CUDA written for exactly this
model. It reads the llama.cpp GGUF (`MXFP4_MOE`: MXFP4 experts, BF16 dense).

## Status

Usable: `nc-server` speaks the OpenAI chat API (streaming, reasoning, tool calls)
and generates about three times as fast as llama.cpp on the same machine, far
more at long context; it reads prompts five to seven times as fast.

| | |
|---|---|
| Forward pass (40 layers: GDP, MQA + DSA indexer, hyper-connections, MoE) | done |
| Native MXFP4 experts on the CPU (AVX-512, no dequantized copy) | done |
| Native MXFP4 experts on the GPU + hot-expert VRAM cache | done |
| FP8 E4M3 dense weights (the format the model was trained for) | done |
| Batched prefill (pipelined halves, experts grouped per batch), GPU top-k for the sparse attention | done |
| 8-bit KV cache: 256K context in 1.7 GB of VRAM | done |
| Large-batch prefill on the tensor cores (cuBLAS fp16 products for dense layers, experts and the indexer) | done |
| Tokenizer (tekken BPE), token-for-token equal to llama.cpp | done |
| Chat template, rendered to token ids in C++ | done |
| OpenAI-compatible server with prompt reuse across turns | done |
| Speculative decoding with the model's own MTP head | done |

## Numbers

RTX 4070 SUPER, Ryzen 7 9850X3D, 64 GB RAM, model in the page cache.

| | this engine | llama.cpp (same GGUF) |
|---|---|---|
| Generation, chat session through the server with `--ctx 262144` (12 turns: English, German, code, a 9K-token document; general hot list) | 58 to 72 tok/s with speculation (63 on average), 54 to 57 without | 20.5 tok/s |
| Generation right after a 16K-token prompt | 53 tok/s without speculation | 1.3 tok/s at 26K |
| Prefill, 4,096-token prompt | 1,400 tok/s | 294 tok/s |
| Prefill, 16K-token prompt | 2,070 tok/s | |
| Prefill, 29K-token prompt | 1,500 tok/s | |
| Prefill of 16K tokens at position 230,000 | 1,300 tok/s | |
| 239K-token prompt through the server (`--ctx 262144`), then find one sentence in it | 175 s (1,370 tok/s), found | |
| VRAM | 11.7 GB (4.3 dense, up to 6.3 expert cache) | 11.4 GB |

Prefill takes up to 16,384 tokens at a time (`--wide`). They walk the layers as
sub-batches of 4,096 (`--batch`), one behind the other, each with its own
residual streams; the experts of a layer run once for all of them. At that size
every expert of a layer is used by many tokens, so the work turns into ordinary
matrix products, and those go to the tensor cores:

- Dense layers: FP8 weights and activations are expanded to fp16 with a
  power-of-two scale and multiplied with cuBLAS.
- Experts: the tokens are sorted by expert. Experts that are not in VRAM are
  streamed from the page cache through pinned buffers (streaming-store copy at
  20 GB/s, then 24 GB/s over PCIe on a stream of its own), expanded from MXFP4 to fp16 on the GPU and run as one product per
  expert. Experts with few tokens that are not in VRAM run on the CPU meanwhile.
- Sparse attention: indexer scores are a product of the queries with all keys;
  the top-k is a radix select per query.

Batches below 1,024 tokens use the older path: two halves that run one behind
the other, so the CPU computes one half's uncached experts while the GPU runs
the other half's mixers.

What limits it: every expert pass moves most of the 48 GB of expert weights from
RAM to the card, which is why wider batches are faster per token (4,096 tokens:
1,400 tok/s, 16,384: 2,170). At long context the indexer and the top-k over all
earlier positions take as long as the experts. The hard ceiling is far above: the card's
fp16 peak (about 110 TFLOPS measured) would allow about 12,000 tok/s for this
model. `NC_TURBO_MIN=0` turns the large-batch path
off, `NC_GEMM_MIN_B=0` cuBLAS altogether.

How the speed came about, each step measured on a 1,600-token text:

| step | generation |
|---|---|
| v0: BF16 dense on the GPU, all experts on the CPU | 22.8 tok/s |
| hot experts in VRAM, native MXFP4 kernel (59 % of calls) | 29.3 tok/s |
| FP8 dense: half the bandwidth, room for 2,100 experts (73 % of calls) | 40.6 tok/s |
| batched engine, CPU misses split over the cores | 43.5 tok/s |
| speculative decoding with the MTP head (67 % of guesses accepted) | 50.2 tok/s |
| dense products at 95 % of the card's memory bandwidth (2 rows per warp), a layer's projections as one matrix | 46.6 tok/s without speculation (was 42.8) |
| CPU experts run while the GPU does the layer's mixer | 55.9, 60.1 with speculation |
| prefill scratch memory holds experts while generating | 58.8, 62.2 with speculation |

Those numbers are for one text with an expert list trained on the same text. A
chat session with a general list ran at 46 to 55 tok/s (51 % of the expert calls
on the GPU). The two steps after that are about which experts are in VRAM:

| step | chat session, `--ctx 262144`, no speculation |
|---|---|
| before | 46 to 55 tok/s, 33 to 60 % of expert calls on the GPU |
| the KV cache lives inside the expert cache and grows with the context: 2,015 expert slots for a short chat instead of 1,426 | |
| the cache follows the text (short half-life, uploads in the background) | 54 to 57 tok/s, 58 to 75 % on the GPU |

Where the time of a token goes, and what bounds it: every token reads all dense
weights once, 4.3 GB as FP8. This card reads cold memory at 470 GB/s (measured),
so that is 9.2 ms. Its 280 expert calls read another 0.94 GB: 1.4 ms for the
70 % that sit in VRAM, and 280 MB from RAM for the rest, which the CPU does at
about 50 GB/s (5.6 ms). A layer's experts take their input from before the
layer's mixer, so the CPU works on them while the GPU reads the mixer's weights;
what does not fit under that overlap is waiting time. Without speculation the
ceiling of this card is 1 / (9.2 + 1.4 ms) = 94 tok/s, reached only if no time
at all were lost between 500 kernel launches and to the CPU. Measured with every
expert call forced onto the GPU (wrong weights, right cost), a token takes
16.4 ms (61 tok/s): the GPU is busy 95 % of that time, at 320 GB/s on average
instead of 470, because half of the launches are small kernels that do not read
weights or read too little to reach full speed. A pass with a guess takes
22.7 ms there for 1.65 tokens (73 tok/s). The CPU reads experts at 52 GB/s, with
4 threads as with 16: that is the memory, not the kernel (2 x 32 GB DDR5-6400).
So what is left to win is the share of expert calls that find their expert in
VRAM.

Which experts to keep there: expert use comes in bursts. On the trace of the
chat session, the best fixed set of 2,015 experts covers 51 % of the calls, and
an all-knowing cache with free uploads would reach 86 %. The cache therefore
counts uses with a half-life of 48 tokens and swaps in the background: after a
forward pass, experts that were missing and now have about four recent uses more
than the coldest cached ones are copied to their slots by a thread on its own
stream (about 5 per token), and are used from the next token on. A prompt counts
like 256 tokens of fresh use. `tools/cache_sim.py` replays a trace recorded with
`NC_TRACE=file` against such policies; the one in the engine was picked there
(66 % in the simulation, 58 to 75 % measured).

The guess itself is cheap to make: the MTP layer's output only has to name a
likely token, so it is not multiplied with the whole output matrix (805 MB,
1.75 ms) but with the rows of 32,768 tokens: those the trunk gave the highest
probability lately (a running mean over its own outputs, renewed every 32
tokens) and those in the recent context. The share of accepted guesses stays the
same (72 % against 71 % on two texts) and generation with speculation gets 7 %
faster. `NC_DRAFT_N=0` uses the full matrix.

How many guesses go along depends on how sure the head is, and its probability
for a guess is a good measure: guesses it gives more than 95 % are accepted 95 %
of the time, those under 20 % one time in ten. Under 30 % the token runs alone
(a pass with a guess costs 1.45 times a single one). From 90 % on, the head
guesses once more, on its own output state in place of the trunk's, and if that
second guess gets 70 % or more, three tokens go through in one pass; then the
first guess holds 95 % of the time and both 82 %. Together 5 % faster than
always one guess. `NC_SPEC_MIN`, `NC_SPEC_CHAIN1`, `NC_SPEC_CHAIN2` set the
three thresholds.

Speculative decoding: the model ships a small extra layer (MTP, `blk.40`) that
predicts the token after next from the trunk's last state. The engine lets it
guess one token ahead and then runs the real token and the guess through the
trunk as one batch of two, which costs about 1.6 times a single token. If the
trunk picks the same token as the guess (60 to 75 % of the time), two tokens are
done. If not, the recurrent layers fall back to the state they saved after the
first token, so a wrong guess never changes the output: with temperature 0 the
tokens are identical with and without speculation, with sampling the token is
drawn from the trunk's distribution as usual and the guess only has to match it.

## How the model is split

- **GPU, dense** (4.3 GB as FP8): mixers (32 GDP recurrent layers, 8 attention
  layers), dense FFNs, shared experts, routers, the head. The GGUF stores them as
  BF16; they are quantized at load, on the GPU, to FP8 E4M3 with one power-of-two
  scale per 32 weights, which is what the model's config says it was trained for.
  Perplexity on a 600-token text: 3.336 (FP8) against 3.347 (BF16). `--bf16`
  keeps them as stored.
- **GPU, expert cache** (whatever VRAM is left, about 2,000 experts): the
  recently most used routed experts, kept 4-bit and evaluated by a native MXFP4
  kernel. `--hot-file` saves the long-term usage at exit and preloads at start.
  The same memory also holds the KV cache, which starts with room for 16,384
  positions and doubles when the context outgrows it (taking expert slots, up to
  450 at 256K), and the scratch memory of a long prompt while it is read.
- **CPU, the other experts** (49.6 GB MXFP4 in the page cache): evaluated straight
  from the 4-bit blocks with AVX-512, rows split over the cores.

Per token, 10 of 512 experts run in each of the 28 MoE layers.

## Build

```sh
cmake -B build -G Ninja && cmake --build build
```

Needs CUDA 12+ with cuBLAS (linked statically) and a CPU with AVX-512. `-DNC_CUDA_ARCH` and `-DNC_MARCH` change
the targets. The model is the llama.cpp GGUF made with
`convert_hf_to_gguf.py --mistral-format --outtype bf16` (MXFP4 experts are kept).

## Container image

Every push to `main` builds `ghcr.io/dseif0x/nemochonk-engine` (tags `latest`
and `sha-<commit>`), compiled for sm_89 and `-march=znver4`. The CUDA runtime is
linked statically, so the image is plain Ubuntu plus the three binaries; the
GPU driver comes from the NVIDIA container runtime.

```sh
docker run --gpus all -p 8080:8080 -v /models:/models -v nc-state:/state \
    ghcr.io/dseif0x/nemochonk-engine \
    -m /models/NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE.gguf \
    --host 0.0.0.0 --port 8080 --hot-file /state/hot.bin
```

If the hot file's directory is read-only, the file is still used for
preloading; it is just not updated at exit.

## Server

```sh
./build/nc-server -m NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE.gguf \
    --host 0.0.0.0 --port 8080 --ctx 32768 --hot-file /var/lib/nemochonk/hot.bin
```

| endpoint | |
|---|---|
| `POST /v1/chat/completions` | messages, `stream`, `tools`, `temperature`, `top_p`, `top_k`, `seed`, `max_tokens`, `stop`, `reasoning_effort` (low, high, max), `response_format` with a JSON schema (passed to the model, not enforced) |
| `POST /v1/completions` | raw prompt; control tokens such as `[INST]` are parsed |
| `GET /v1/models`, `GET /health` | |
| `POST /tokenize`, `POST /apply-template` | debugging: token ids of a text, the rendered prompt of a chat request |

- The model's reasoning comes back as `reasoning_content`, tool calls as
  `tool_calls`. Message text never becomes a control token.
- One request at a time; others wait.
- Prompt reuse: a request that extends the previous conversation only pays for
  the new tokens. The recurrent layers cannot rewind, so the engine keeps one
  checkpoint at the end of each prompt and rolls back to it when the next request
  continues from there (the usual case: the client drops the reasoning).
- `--hot-file` remembers which experts were hot; they are back in VRAM 0.6 s
  after the next start. Without it the first few hundred tokens run slower.
- Options: `--ctx N` (the largest context; each 1,000 tokens that are in use cost
  about 6 MB of VRAM, taken from the expert cache as the context grows and given
  back when a shorter conversation starts), `--batch N` and `--wide N` (prefill sub-batch and tokens per expert pass, defaults 4096 and 16384; their scratch memory comes out of the expert cache, `--batch 256` gives the cache about 2.5 GB back and prefill drops to 200 tok/s), `--kv-f32` (KV cache in fp32), `--threads N`, `--alias name`,
  `--api-key k` (or `NC_API_KEY`, or `--api-key-file f`: first line of the file), `--reasoning-effort low|high|max` (default for
  requests that do not say), `--expert-cache-mb N`, `--no-spec` (no speculative decoding), `--bf16`.
- `timings.draft_n` and `timings.draft_n_accepted` in the response count the guesses.

## nc-run

Token ids in, token ids out, for benchmarks and checks:

```sh
./build/nc-run -m model.gguf --tokens 1,2599,9056 --gen 32
```

Options: `--tokens-file f`, `--batch N`, `--wide N` (prefill, defaults 4096 and 16384), `--ctx N`, `--kv-f32`,
`--threads N` (physical cores), `--expert-cache-mb N` (0 turns the VRAM cache off),
`--hot-file f`, `--spec` (generate with speculative decoding), `--no-mtp` (do not load
the MTP layer), `--bf16`, `--bf16-head`, `--dump-logits f`, `--dump-layers f`.
`NC_PROFILE=1` prints the time per stage, `NC_PREFAULT=1` faults the model in at start,
`NC_TRACE=file` records which experts every pass used (for `tools/cache_sim.py`),
`NC_FAKE_HITS=1` treats every expert as cached (timing only, wrong output),
`NC_KV_STATIC=1` gives the KV cache its own memory for the full `--ctx`,
`NC_XC_HALF`, `NC_XC_ADD`, `NC_XC_THR`, `NC_XC_BUDGET` set the cache policy.

## Correctness

`tools/ref_dump.cpp` runs the same tokens through libllama on the CPU and dumps
logits, the residual streams per layer and the MoE intermediates; `tools/compare.py`,
`tools/moe_check.py` and `tools/logit_diff.py` compare.

- Layer 0 (GDP + dense FFN) matches to 2.6e-6 once the reference's BF16
  activation rounding is emulated (`NC_REF_ROUND=1` with `--bf16`).
- The CPU expert path matches an exact fp32 numpy evaluation to 1e-6, the GPU
  MXFP4 kernel matches the CPU path to 5e-7.
- Same experts in the same order; argmax equal at 19 of 20 positions, the one
  difference is a near tie; logit cosine 0.997 to 1.0.
- Batch sizes 1, 8, 32 and 256 (pipelined) agree to 1e-6 on 601 positions.
- Speculative decoding with two guesses forced into every pass (half of them
  wrong, so one or two tokens are undone all the time): the same 200 tokens as
  without speculation.
- Speculative decoding: a wrong guess is undone exactly. Greedy output with and
  without it is the same until a near tie between two tokens (it differs by which
  experts ran on the CPU and which on the GPU, 1e-6 apart); in 200 tokens that
  happens about once. The MTP layer itself has not been compared with llama.cpp; a
  wrong MTP layer could only lower the acceptance rate, not change the output.
- KV cache: keys, values and indexer keys are stored as 8-bit blocks of 32 with an
  fp16 scale each (the layout llama.cpp calls q8_0), 5 KB per token instead of
  20 KB. Against the fp32 cache (`--kv-f32`) on 4,096 tokens: same top token at
  99 % of the positions, KL 0.001, perplexity 3.751 against 3.735 where the
  sparse attention is active.
- Large-batch prefill (fp16 products) against the small-batch path (fp32) on
  4,096 tokens: same top token at 99.3 % of the positions, KL 0.0005, perplexity
  4.548 against 4.553; split into four sub-batches with a shared expert pass:
  99.4 %, KL 0.0007, 4.552.
- `tools/needle_test.py` hides a sentence in a long prompt and asks for it:
  found at 60K and at 239K tokens.
- KV cache inside the expert cache: the same tokens as with a KV cache of fixed
  size, for a prompt that needs the larger cache from the start (29K tokens) and
  for a generation that crosses 16,384 positions; through the server, a chat, a
  60K-token prompt, a chat, a 20K-token prompt and a chat in a row (the cache
  grows and shrinks): both sentences found.
- Tokenizer: identical ids to `llama-tokenize` on 150,000 tokens of prose, code
  and an edge-case file (numbers, mixed case, scripts, emoji, whitespace runs).
- Chat template: `tools/template_check.py` renders requests with the original
  Jinja template and compares with the C++ renderer (7 cases, all equal).

The rest of the gap is the reference, not the engine: ggml's CPU backend rounds
activations to BF16 in dense products and quantizes them to 8 bits (Q8_0) before
MXFP4 products, about 0.5 % error per expert matmul. This engine keeps
activations in fp32.

Beyond 2,048 tokens the attention layers switch to the sparse path (top-k by
indexer score, selected on the GPU). Checked on positions 2,300 to 2,399 of a
2,400-token prompt, at batch 1 and 32: with BF16 weights the logits have cosine
0.9995 to the reference and the same argmax at 98 of 100 positions; with FP8,
0.9964 and 96 of 100.

## License

MIT. The model has its own license. `third_party/` holds nlohmann/json and
cpp-httplib (both MIT).

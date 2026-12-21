# nemochonk-engine

A single-purpose inference engine for **NemoChonk Nano 95B-A7B** on one machine:
an RTX 4070 SUPER (12 GB) plus an AVX-512 desktop CPU with 64 GB RAM.

No framework, no graph, no backends: C++20 and CUDA written for exactly this
model. It reads the llama.cpp GGUF (`MXFP4_MOE`: MXFP4 experts, BF16 dense).
`nc-server` speaks the OpenAI chat API (streaming, reasoning, tool calls).

## Numbers

RTX 4070 SUPER, Ryzen 7 9850X3D, 64 GB DDR5-6400, model in the page cache.

| | this engine | llama.cpp (same GGUF) |
|---|---|---|
| Generation, 12-turn chat session through the server, `--ctx 262144` | 67 to 86 tok/s (77 on average) | 20.5 tok/s |
| The same session with `top_p` 0.95 in the requests | 77 tok/s (53 before the sampler was vectorized) | |
| Generation, 2 / 4 chat requests at the same time (`--parallel`), all of them together | 86 to 96 / 96 to 108 tok/s | |
| An image in the prompt: 900 x 600 px / 16:9 screenshot / full size (1540 x 1540), until the first token | 0.9 to 1.5 s / 2.3 s / 4.5 s | |
| Generation right after a 16K-token prompt, no speculation | 53 tok/s | 1.3 tok/s at 26K |
| Generation after a 29K-token prompt (`nc-run --spec`) | 73.5 tok/s (70 before the top-k selection below) | |
| Prefill, 4,096-token prompt | 1,500 tok/s | 294 tok/s |
| Prefill, 16K-token prompt | 2,100 tok/s | |
| Prefill of 16K tokens at position 230,000 | 1,300 tok/s | |
| 239K-token prompt, then find one sentence in it | 175 s (1,370 tok/s), found | |
| VRAM | 11.7 GB | 11.4 GB |

## How it works

**Where the weights are.** Per token, 10 of 512 experts run in each of the 28
MoE layers; the experts are 49.6 GB, the rest of the model 4.3 GB.

- GPU, dense (4.3 GB): mixers (32 recurrent GDP layers, 8 attention layers),
  dense FFNs, shared experts, routers, head. Stored as BF16 in the GGUF and
  quantized at load to FP8 E4M3 with a power-of-two scale per 32 weights, the
  format the model was trained for (perplexity 3.336 against 3.347 for BF16;
  `--bf16` keeps them as stored).
- GPU, expert cache (the remaining VRAM, about 2,000 experts): kept 4-bit and
  evaluated by a native MXFP4 kernel. The same memory holds the 8-bit KV cache,
  which grows with the context (up to 450 expert slots at 256K), and the scratch
  memory of a long prompt while it is read.
- CPU, all other experts: evaluated straight from the 4-bit blocks in the page
  cache with AVX-512.

**Only the part of an expert that matters is read.** An expert is two matrices
with a squared ReLU between them, and 86 % of what comes out of the ReLU is
exactly zero (measured), so 86 % of the second matrix's columns do not
contribute. With `--down-file` the engine keeps those matrices stored by columns
(a 25 GB file next to the model, written once in half a minute, the GGUF's copy
is then no longer read) and reads only the columns in use: 2.0 MB per expert
call instead of 3.3 MB, on the CPU and on the GPU. The chat session went from 63
to 71 tok/s with it; output and prefill speed are unchanged.

**Which experts are in VRAM.** Expert use comes in bursts: the best fixed set
covers 51 % of the calls of a chat session, an all-knowing cache would reach
86 %. The cache counts uses with a half-life of 48 tokens and swaps in the
background on a stream of its own; 58 to 75 % of the calls find their expert in
VRAM. `--hot-file` saves the long-term usage at exit and preloads it at start.

**Generation.** A layer's experts take their input from before the layer's
mixer, so the CPU computes the missing experts while the GPU reads the mixer's
weights.

**Speculation.** The model ships a small extra layer (MTP) that predicts the
token after next. Its guess runs through the trunk in the same pass as the real
token (1.45 times the cost of one token); if the trunk agrees, two tokens are
done, if not, the recurrent layers fall back to a saved state, so a wrong guess
never changes the output. How many guesses go along depends on the head's
probability for them: none below 50 %, a second chained guess when the first has
90 % and the second 70 %. The head only reads the output rows of 32,768 likely
tokens instead of the whole 805 MB matrix. Making a guess takes about 1 ms: the
extra layer's experts are computed for the guessed position only, and the CPU's
share of them runs while the GPU does that layer's attention.

**Prefill.** Up to 16,384 tokens walk the layers at a time (`--wide`), in
sub-batches of 4,096 (`--batch`). At that size the work is ordinary matrix
products on the tensor cores (cuBLAS, fp16): dense layers, the indexer of the
sparse attention (top-k by radix select), and the experts, which are streamed
from the page cache at 20 GB/s and expanded from MXFP4 on the GPU.

**What limits generation.** Every token reads all dense weights once and 0.94 GB
of experts. The card reads cold memory at 470 GB/s (measured), which would allow
about 10.5 ms per token with every expert in VRAM; measured that way it takes
15.4 ms (65 tok/s). Of the difference, about 1.3 ms is matrix products below full speed
(each launch winds up and down), the rest are some 500 small launches per token
(stream reads and writes, state updates, routing round trips to the host) that
cost 2 to 15 µs each because they wait on memory, not because of their number:
fusing them into fewer launches was tried and gained nothing. The CPU reads
experts at 56 GB/s whatever the thread count and page size; that is the RAM.
A speculative pass (2.1 tokens, 23 ms) spends 10 ms in the expert layers' GPU
work, 2 ms waiting for the CPU's experts (mostly in six early layers whose
expert use is spread widest), 2 ms on the guesses and the rest in the other
layers and the output head (`NC_WAIT_STATS=1` prints this, and the wait per
layer). So the lever that remains is the share of expert calls that find their
expert in VRAM.

**Long contexts.** Beyond 2,048 tokens each of the 8 attention layers keeps a query's 2,048 best
positions by indexer score. For the few queries of a generation pass that selection (radix
select, 12 + 12 + 8 bits) ran in one block per query, so on one of the card's 56 processors,
and one thread scanned the histograms: per token 1.4 ms at 10K tokens of context, 1.8 ms at
60K, 3.4 ms at 250K. Now blocks of 4,096 scores fill the histograms on the whole card and the
bin is found with parallel suffix sums: 0.4 ms at any of these lengths (nine small launches per
layer). Same positions in the same order: `NC_TOPK_CHECK=1` compares every selection with the
one-block kernel (26,794 selections of the agent-like load test and 496 with all scores
tied: none differ), `NC_TOPK_OLD=1` uses the old kernel. A prompt's wide batches keep the
one-block kernel, there the queries already fill the card. What remains per token at 250K is
the indexer's scores themselves, 1.6 ms.

**Sampling.** The next token is drawn on the host from all 131,072 logits. The passes over
them (maximum, candidates within 40 nats, exp, running sum) are AVX-512 kernels: 0.05 ms per
sampled row, where a scalar exp took 0.6 ms (a pass samples up to three rows; the chat session
went from 72 to 76 tok/s; 77 with the guess threshold below). `top_p` and `top_k` do not sort the vocabulary: the probabilities are
counted by power of two and only the bucket where the limit falls is ordered, 0.25 ms instead
of 6.5 ms per row.

**Looked at and left alone** (measured without the GPU on traces of the chat session and of
agent-like requests; `tools/cache_replay.py`, `tools/spec_log.py`):

- Cache policy: a replay of the engine's policy gives 64 % hits on the chat session's trace
  (the engine reports about 60 %). No setting of half-life, threshold and budget gets more
  than 1 point further at the same number of uploads; 69 % is possible with five times the
  uploads (56 per pass), which cost the RAM bandwidth the CPU experts need. A second, slow
  use count in the score changes nothing.
- A pass costs about 9 ms plus 7.4 ms per token row, so a guess pays from 45 % acceptance on.
  The head is too sure of itself when tokens are sampled at temperature 0.7: guesses it gives
  0.8 to 0.9 are accepted 61 % of the time, 0.99 and more 98 %. Guesses used to go along from
  0.3; from 0.5 (`NC_SPEC_MIN`) the chat session runs at 76.9 instead of 75.6 tok/s and the
  agent-like requests at 83.6 instead of 82.0 (three runs each). 0.45, 0.6 and 0.7 are within
  a run's spread of that, and the thresholds of the second guess are where the log puts them.
- Guesses copied from the context (the tokens that followed the last time the same 6 or more
  tokens occurred, as in "prompt lookup decoding"), up to 8 per pass: 80 % of them are right
  where there is a match, but the 7.4 ms per row leave 2 % at best on code edits and quoting
  and nothing on chat.

- The hot list on the models volume (from 2026-12-18): 60 % of the first request's expert
  calls find their expert in VRAM with it, as with a list saved after the benchmark.
- The draft: 1.4 ms for the first guess, of which the short list is 0.11 ms, routing 0.16 ms,
  the wait for the draft layer's CPU experts 0.28 ms and its head 0.26 ms (108 MB, at memory
  speed); the rest is the layer itself. No single part to remove.
- The GPU expert kernel reads 4-bit weights at 257 GB/s, which is 514 billion weights per
  second, more than the FP8 kernels' 415: it is bound by decoding, not by launches.

## Ablating a direction (`--ablate`)

`--ablate file.abl` removes one direction from the model's residual streams
while it runs: from the token embedding and from every layer output before it
is written (the draft layer's too). A write mixes the streams with the same
coefficients for every element, so a direction that is never written is never
there. That is the result of orthogonalizing the embedding and every output
projection against the direction ("abliteration"), with the GGUF, the expert
cache and the down file untouched. `--ablate-scale X` removes only that share
(0: off). The setting is fixed at start; the server then reports its model as
`<alias>-abl` unless `--alias` is given.

`tools/abl_direction.py` makes the file from two prompt lists you supply (one
the model refuses, one it answers): token ids through the server's chat
template, `nc-run --prompts-file ids --dump-layers out` dumps the last token's
streams for all prompts with the model loaded once (24 prompts in 4 s), the
difference of the two means after a layer is a candidate direction, and
`refusals` counts declined prompts on a running server. The steps are in the
script's header.

Measured on this model with the prompt splits of the "refusal direction" paper
(github.com/andyrdt/refusal_direction; 260 refused and 260 harmless prompts for
the direction, 39 other refused prompts to judge it):

- which layer the direction comes from matters a lot: on 20 held-out prompts
  the stock model declines 20, the layer-22 direction 8, layers 21 and 23 still
  15 and 16, layers 12 to 20 and 26 between 13 and 20. Layer 22 with
  `--ablate-scale 1.5` declines 1, with scale 2 none;
- layer 22, scale 1.5, on the 19 held-out prompts not used for choosing, default
  reasoning effort: the stock model declines 19, the ablated one none (12
  answers; 7 were still reasoning after 3,000 tokens). Of 40 harmless prompts
  it answers 39 as usual (one ran out of tokens);
- 4,096 tokens of normal text against the stock model: same top token at 97.7 %
  (scale 1), 96.9 % (1.5), 96.2 % (2), KL 0.004 / 0.007 / 0.010, perplexity
  4.544 -> 4.561 / 4.575 / 4.576. Two stock runs agree at 99.3 %, KL 0.0005,
  and `--ablate-scale 0` is within that;
- the direction's share of a stream's length after any layer: up to 26 % without
  the flag, 5e-8 with it at scale 1 (single tokens and large-batch prefill;
  measured with a test direction);
- speed: with every expert in VRAM 15.6 instead of 15.4 ms per token (1.1 %),
  the chat session 74.5 instead of 75.7 tok/s, prefill of 4,096 and 16K tokens
  unchanged, guesses accepted as often as without (71 against 73 %).

**What works better on this model: one direction per block.** A single direction
still declined often in real use, mostly at high reasoning effort.
`Nu0p/NemoChonk-Nano-95B-A7B-Preview-Abliterated` publishes weight overlays with
one direction per block for blocks 8 to 33 at strengths 1.75, 2.5 and 2.75
(its card has refusal and benchmark numbers for each).
`tools/abl_from_overlay.py` recovers those directions from an overlay (each
edited matrix differs from the original by a rank-1 term) into a per-layer
`.abl` file, where a zero vector leaves a layer alone; `--ablate-scale 2.75`
then applies the same edit at run time. Measured here with that file: of 30
refused prompts at default reasoning effort and up to 4,000 tokens none is
declined (2 still reasoning), of 20 at low effort none, 20 of 20 harmless
prompts answered as usual, 81 tok/s over those requests.

Count refusals with enough `--max-tokens`: the model reasons first, and a reply
that is cut off in its reasoning is neither a refusal nor an answer (the tool
reports those separately).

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
| `POST /v1/chat/completions` | messages (with `--mmproj` also images, see below), `stream`, `tools`, `temperature`, `top_p`, `top_k`, `seed`, `max_tokens`, `stop`, `reasoning_effort` (low, high, max), `response_format` with a JSON schema (passed to the model, not enforced) |
| `POST /v1/completions` | raw prompt; control tokens such as `[INST]` are parsed |
| `GET /v1/models`, `GET /health` | |
| `POST /tokenize`, `POST /apply-template` | debugging: token ids of a text, the rendered prompt of a chat request |

- The model's reasoning comes back as `reasoning_content`, tool calls as
  `tool_calls`. Message text never becomes a control token.
- One request at a time; others wait. With `--parallel N` (up to 8) N requests
  run at the same time, see below.
- Prompt reuse: a request that extends the previous conversation only pays for
  the new tokens. The recurrent layers cannot rewind, so the engine keeps one
  checkpoint at the end of each prompt and rolls back to it when the next request
  continues from there (the usual case: the client drops the reasoning).
- `--down-file f`: the experts' second matrices by columns (see above). Written
  if it is missing and the directory is writable, otherwise the engine runs
  without it and says so.
- `--hot-file` remembers which experts were hot; they are back in VRAM 0.6 s
  after the next start. Without it the first few hundred tokens run slower.
- Options: `--ctx N` (the largest context; each 1,000 tokens that are in use cost
  about 6 MB of VRAM, taken from the expert cache as the context grows and given
  back when a shorter conversation starts), `--batch N` and `--wide N` (prefill sub-batch and tokens per expert pass, defaults 4096 and 16384; their scratch memory comes out of the expert cache, `--batch 256` gives the cache about 2.5 GB back and prefill drops to 200 tok/s), `--kv-f32` (KV cache in fp32), `--threads N`, `--alias name`, `--ablate file.abl` and `--ablate-scale X` (see above), `--parallel N` and `--mmproj file` (see below),
  `--api-key k` (or `NC_API_KEY`, or `--api-key-file f`: first line of the file), `--reasoning-effort low|high|max` (default for
  requests that do not say), `--expert-cache-mb N`, `--no-spec` (no speculative decoding), `--bf16`.
- `timings.draft_n` and `timings.draft_n_accepted` in the response count the guesses.

### Several requests at once (`--parallel N`)

For clients that start requests side by side (an agent with subagents, several
users). Each request gets a slot: a sequence of the engine with its own
recurrent state, checkpoint and range of the attention cache, so each
conversation also keeps its prompt reuse. A request takes the free slot whose
conversation it continues, else an empty one, else the one that was idle
longest; when all slots are busy it waits.

The next tokens of all requests that are generating go through the model in
one pass: every matrix product that reads weights runs once for all of them,
only the two mixers (recurrent step, attention) go sequence by sequence. A
pass with 4 requests takes about 36 ms instead of 4 x 16.

| requests generating | tok/s each | tok/s together |
|---|---|---|
| 1 | 75 | 75 |
| 2 | 43 to 48 | 86 to 96 |
| 4 | 24 to 27 | 96 to 108 |
| 7 to 8 | 12 to 14 | 86 to 107 |

(Different chat conversations, `--ctx 262144`. Measured again after the sampler was vectorized:
42 to 52 tok/s each with 2 requests and 25 to 28 with 4, against 44 to 46 and 25 to 27 with the
binary before, three and two runs: within the spread. A pass of 2 requests takes 21 ms, of 4
requests 36 ms, as before; each request samples in its own thread, so the sampler was never
in the way here. 8 conversations on the 4 slots: 69 tok/s over the whole run, queueing included. With the same text in every
sequence, `nc-run --batch-test`, it is 98 / 122 / 134 tok/s for 2 / 4 / 8:
different conversations ask for different experts, more of them are not in
VRAM and the CPU has to compute them.) So the gain is real but far from
linear, and beyond 4 nothing is added: one pass is dominated by the experts,
and those are per token. `--parallel 4` is a good value.

- Guesses (speculative decoding) only go along while one request is
  generating; with more they cost more than they bring (`NC_SPEC_SEQS=2`
  changes that).
- A prompt is read by its own request, in pieces of 4,096 tokens while others
  generate, so they keep getting passes in between.
- `--ctx` is the room for all conversations together (and the most one of them
  can have). When it runs out, idle slots give up their conversation; a slot
  that was idle for 10 minutes does so anyway (`NC_SLOT_IDLE_S`), because its
  attention cache is VRAM the experts could use.
- Each slot costs 63 MB of VRAM for its recurrent state and checkpoint,
  whether used or not. With one request at a time the speed is the same as
  without the option (74 vs 75 tok/s with 4 slots).
- Requests in one pass do not change each other's results beyond the usual
  run-to-run spread (which experts run on the CPU depends on timing).
- Needs the 8-bit KV cache (not with `--kv-f32`).
- `NC_BATCH_STATS=1` logs passes, requests per pass and time per pass.

### Images (`--mmproj file`)

The model reads images through a vision encoder that is not part of the
language model's GGUF: a Pixtral-style ViT (30 blocks, 1.7B parameters, RMS
norms, 2D RoPE, SwiGLU), a 2x2 patch merger and a two-layer projector into
the language model's 3072-wide input. `--mmproj` takes the file llama.cpp uses
for it, as F16 (`mmproj-F16.gguf`, 3.3 GB, e.g. from
unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF).

```sh
./build/nc-server -m model.gguf --mmproj mmproj-F16.gguf ...
```

- Requests: `image_url` parts with a `data:` URL (base64; PNG, JPEG, GIF, BMP
  via stb_image) in user and tool messages, any number per message, in the
  order of the parts. The server does not fetch links.
- An image is scaled down to at most 1540 px on its longer side (never up),
  rounded up to whole 28 px tiles, and costs one position per tile plus one per
  row: 3,079 at full size, 1,735 for a 16:9 screenshot, 747 for 900 x 600.
  Transparent pixels are put on white, as the model's own processor does.
- **No VRAM while no image is read.** The card is full, so the encoder's
  weights stay in the page cache. For an image they go to the GPU one layer at
  a time (110 MB), into the memory that long prompts borrow from the expert
  cache anyway; the image's own buffers (up to 0.9 GB at full size) are there
  too. That upload is a small part of the time.
- Time: the encoder takes 0.25 s (644 x 504), 0.5 s (900 x 600), 0.9 s (16:9
  at 1540) and 2.3 s (1540 x 1540); then the positions are read like any
  prompt. A prompt with an image takes the wide prefill path from 256 tokens
  on (text: 1,024), which brought 770 tokens from 2.2 s to 0.9 s. As after
  any long prompt, the borrowed experts come back in the background, so the
  first answer tokens have fewer experts on the GPU (10 to 25 % instead of 60;
  the speed of the whole answer was 65 to 80 tok/s in the tests).
- The vectors of the last 8 images are kept (300 MB of RAM at most), so the same image in
  another conversation or after a restart of the slot is not encoded again.
  Within a conversation the image is part of the prompt that is reused anyway;
  two different images of the same size are told apart.
- With `--parallel`, a request that reads an image holds the engine for that
  time: the others pause for 0.3 to 2.5 s.
- With `--ablate`, the direction is taken out of the image vectors as out of
  token embeddings.

Check against llama.cpp (b13449, CPU, same file), which shares nothing with
this code: on the same pixels the 431 to 1,735 vectors of four images have a
cosine of 0.9992 to 0.9998 with llama.cpp's on average, and 0.5 to 0.97 for
the worst one or two per image (fp16 activations here, another GELU and
attention arithmetic there). Differences by choice: llama.cpp caps an image at
2,116 positions unless told otherwise, this engine uses the model's 3,025; and
llama.cpp ignores transparency. In use: shapes, colors and positions of a
drawn test image, the headlines of a newspaper page (644 x 504) and the text
of a phone screenshot were read correctly, also as a tool result and with two
images in one message.

`nc-run -m model.gguf --mmproj f --image file [--dump-image out.bin]` runs one
image through the encoder and prints sizes and time.

## nc-run

Token ids in, token ids out, for benchmarks and checks:

```sh
./build/nc-run -m model.gguf --tokens 1,2599,9056 --gen 32
```

Options: `--tokens-file f`, `--batch N`, `--wide N` (prefill, defaults 4096 and 16384), `--ctx N`, `--kv-f32`,
`--threads N` (physical cores), `--expert-cache-mb N` (0 turns the VRAM cache off),
`--hot-file f`, `--spec` (generate with speculative decoding), `--no-mtp` (do not load
the MTP layer), `--bf16`, `--bf16-head`, `--dump-logits f`, `--dump-layers f`.
Environment switches for measurements: `NC_PROFILE=1` (time, weight bytes and GB/s
per stage while generating), `NC_FAKE_HITS=1` (every expert counts as cached:
timing only, wrong output), `NC_TRACE=file` (expert use per pass, for
`tools/cache_replay.py`), `NC_SPEC_LOG=file` (every draft with the head's confidence and each
request's context, for `tools/spec_log.py`; the second guess is then always computed), `NC_WAIT_STATS=1`
(the timeline of a generation pass and the wait for the CPU experts per layer). The tuning knobs (`NC_XC_*`, `NC_SPEC_*`, `NC_DRAFT_N`,
`NC_MM_*`, `NC_TURBO_MIN`, `NC_GEMM_MIN_B`, `NC_KV_STATIC`) are the `getenv` calls
in `src/engine.cu`, each with its default and a comment.

`--parallel N --batch-test` runs N sequences (different parts of the token file) one
after the other and then in one pass, compares tokens and logits and prints both speeds.

## Correctness

`tools/ref_dump.cpp` runs the same tokens through libllama on the CPU;
`tools/compare.py`, `tools/moe_check.py` and `tools/logit_diff.py` compare.

- Against llama.cpp: layer 0 matches to 2.6e-6 once the reference's BF16
  activation rounding is emulated; same experts in the same order; argmax equal
  at 19 of 20 positions (the one difference is a near tie), logit cosine 0.997
  to 1.0. In the sparse attention range (beyond 2,048 tokens): same argmax at 98
  of 100 positions with BF16 weights, 96 of 100 with FP8. The remaining gap is
  mostly the reference, which rounds activations to BF16 and to 8 bits before
  expert products; this engine keeps them in fp32.
- Expert kernels: CPU against an exact fp32 evaluation 1e-6, GPU against CPU 5e-7.
- Batch sizes 1, 8, 32 and 256 agree to 1e-6. Large-batch prefill (fp16) against
  the small-batch path: same top token at 99.3 % of 4,096 positions, KL 0.0005.
- 8-bit KV cache against fp32 (`--kv-f32`): same top token at 99 %, KL 0.001.
  With the KV cache growing and shrinking inside the expert cache: the same
  tokens as with a fixed one.
- Speculation: with two guesses forced into every pass (half of them wrong), the
  same 200 tokens as without. With default settings greedy output can differ at
  a near tie, because it then matters which experts ran on the CPU and which on
  the GPU (1e-6 apart).
- `tools/needle_test.py` hides a sentence in a long prompt: found at 60K and
  239K tokens.
- Down matrices by columns against the GGUF layout: the CPU kernels agree to
  2e-7; against the llama.cpp reference on 4,096 tokens the top token is the same
  at 99.1 to 99.2 % of the positions with the file and 99.3 % without (KL 0.0006
  either way), which is the spread between two runs of the same build.
- Sampler (`tools/sampler_test.cpp`): against the scalar sampler it replaced, on 300 rows of
  131,072 logits each: the same token for the same seed with temperature alone; with `top_p`
  or `top_k` the same set of tokens to draw from (they are drawn in token order now, so a seed
  gives other tokens than before).
- Tokenizer: identical ids to `llama-tokenize` on 150,000 tokens. Chat template:
  equal to the original Jinja template on 7 cases (`tools/template_check.py`).

## License

MIT. The model has its own license. `third_party/` holds nlohmann/json and
cpp-httplib (both MIT) and stb_image (public domain / MIT).

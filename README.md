# nemochonk-engine

A single-purpose inference engine for **NemoChonk Nano 95B-A7B** on one machine:
an RTX 4070 SUPER (12 GB) plus an AVX-512 desktop CPU with 64 GB RAM.

No framework, no graph, no backends: C++20 and CUDA written for exactly this
model. It reads the llama.cpp GGUF (`MXFP4_MOE`: MXFP4 experts, BF16 dense).

## Status

The forward pass is complete, checked against llama.cpp, and fast. It still takes
token ids on the command line: tokenizer, chat template and server come next.

| | |
|---|---|
| Forward pass (40 layers: GDP, MQA + DSA indexer, hyper-connections, MoE) | done |
| Native MXFP4 experts on the CPU (AVX-512, no dequantized copy) | done |
| Native MXFP4 experts on the GPU + hot-expert VRAM cache | done |
| FP8 E4M3 dense weights (the format the model was trained for) | done |
| Batched prefill, GPU top-k for the sparse attention | done |
| Tokenizer, chat template, OpenAI-compatible server | planned |
| MTP head (speculative decoding) | planned |

## Numbers

RTX 4070 SUPER, Ryzen 7 9850X3D, 64 GB RAM, model in the page cache.

| | this engine | llama.cpp (same GGUF) |
|---|---|---|
| Generation, short context | 43 tok/s | 20.5 tok/s |
| Generation at 29K context | 34 tok/s (before batching work) | 1.3 tok/s at 26K |
| Prefill (batch 32) | 150 tok/s | 294 tok/s |
| VRAM | 11.5 GB (4.3 dense, 6.6 expert cache) | 11.4 GB |

Prefill is the weak spot: expert calls that miss the VRAM cache run on the CPU at
memory bandwidth.

How the speed came about, each step measured on a 1,600-token text:

| step | generation |
|---|---|
| v0: BF16 dense on the GPU, all experts on the CPU | 22.8 tok/s |
| hot experts in VRAM, native MXFP4 kernel (59 % of calls) | 29.3 tok/s |
| FP8 dense: half the bandwidth, room for 2,100 experts (73 % of calls) | 40.6 tok/s |
| batched engine, CPU misses split over the cores | 43.5 tok/s |

## How the model is split

- **GPU, dense** (4.3 GB as FP8): mixers (32 GDP recurrent layers, 8 attention
  layers), dense FFNs, shared experts, routers, the head. The GGUF stores them as
  BF16; they are quantized at load, on the GPU, to FP8 E4M3 with one power-of-two
  scale per 32 weights, which is what the model's config says it was trained for.
  Perplexity on a 600-token text: 3.336 (FP8) against 3.347 (BF16). `--bf16`
  keeps them as stored.
- **GPU, expert cache** (whatever VRAM is left, about 2,100 experts): the most
  used routed experts, kept 4-bit and evaluated by a native MXFP4 kernel. Expert
  use is very skewed: 2,000 of the 14,336 experts cover 71 % of the calls. LFU
  with aging; `--hot-file` saves the usage at exit and preloads at start.
- **CPU, the other experts** (49.6 GB MXFP4 in the page cache): evaluated straight
  from the 4-bit blocks with AVX-512, rows split over the cores.

Per token, 10 of 512 experts run in each of the 28 MoE layers.

## Build

```sh
cmake -B build -G Ninja && cmake --build build
./build/nc-run -m NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE.gguf --tokens 1,2599,9056 --gen 32
```

Options: `--tokens-file f`, `--batch N` (prefill batch, default 32), `--ctx N`,
`--threads N` (physical cores), `--expert-cache-mb N` (0 turns the VRAM cache off),
`--hot-file f`, `--bf16`, `--bf16-head`, `--dump-logits f`, `--dump-layers f`.
`NC_PROFILE=1` prints the time per stage, `NC_PREFAULT=1` faults the model in at start.

Needs CUDA 12+ and a CPU with AVX-512. `-DNC_CUDA_ARCH` and `-DNC_MARCH` change
the targets.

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
- Batch sizes 1, 8 and 32 agree to 1e-6 on 601 positions.

The rest of the gap is the reference, not the engine: ggml's CPU backend rounds
activations to BF16 in dense products and quantizes them to 8 bits (Q8_0) before
MXFP4 products, about 0.5 % error per expert matmul. This engine keeps
activations in fp32.

Not yet checked against the reference: the sparse attention path beyond 2,048
tokens (it runs and generates sensibly at 29K, but has no reference comparison).

## License

MIT. The model has its own license.

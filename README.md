# nemochonk-engine

A single-purpose inference engine for **NemoChonk Nano 95B-A7B** on one machine:
an RTX 4070 SUPER (12 GB) plus an AVX-512 desktop CPU with 64 GB RAM.

No framework, no graph, no backends: C++20 and CUDA written for exactly this
model. It reads the llama.cpp GGUF (`MXFP4_MOE`: MXFP4 experts, BF16 dense).

## Status

Early. The forward pass is complete and checked against llama.cpp; speed work
has only started.

| | |
|---|---|
| Forward pass (40 layers: GDP, MQA + DSA indexer, hyper-connections, MoE) | done |
| Native MXFP4 experts on the CPU (AVX-512, no dequantized copy) | done |
| Native MXFP4 experts on the GPU + hot-expert VRAM cache | planned |
| FP8 dense weights | planned |
| Batched prefill | planned |
| Tokenizer, chat template, OpenAI-compatible server | planned |
| MTP head (speculative decoding) | planned |

First numbers (20-token prompt, greedy, fp32 activations): 12.3 tok/s, 8.1 GiB
VRAM, 6 s load. A token costs 22 ms on the GPU and 59 ms in the CPU experts,
which is where the next work goes.

## How the model is split

- **GPU**: everything dense (10 GB BF16): mixers (32 GDP recurrent layers, 8
  attention layers), dense FFNs, shared experts, routers, the head.
- **CPU**: the 14,336 routed experts (49.6 GB MXFP4) stay in the page cache and
  are evaluated straight from the 4-bit blocks. Only 10 of 512 experts run per
  MoE layer, 280 expert evaluations per token.

## Build

```sh
cmake -B build -G Ninja && cmake --build build
./build/nc-run -m NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE.gguf --tokens 1,2599,9056 --gen 32
```

Needs CUDA 12+ and a CPU with AVX-512. `-DNC_CUDA_ARCH` and `-DNC_MARCH` change
the targets.

## Correctness

`tools/ref_dump.cpp` runs the same tokens through libllama on the CPU and dumps
logits and the residual streams per layer; `tools/compare.py` and
`tools/moe_check.py` compare.

- Layer 0 (GDP + dense FFN) matches to 2.6e-6 once the reference's BF16
  activation rounding is emulated (`NC_REF_ROUND=1`).
- The expert path matches an exact fp32 numpy evaluation to 1e-6.
- Same experts in the same order; argmax equal at 19 of 20 positions, the one
  difference is a near tie; logit cosine 0.997 to 1.0.

The rest of the gap is the reference, not the engine: ggml's CPU backend rounds
activations to BF16 in dense products and quantizes them to 8 bits (Q8_0) before
MXFP4 products, about 0.5 % error per expert matmul. This engine keeps
activations in fp32.

## License

MIT. The model has its own license.

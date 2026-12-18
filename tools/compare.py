#!/usr/bin/env python3
"""Compare engine dumps against the llama.cpp reference (tools/ref_dump.cpp)."""
import sys
import numpy as np

V, E, S = 262144, 3072, 3
ref_logits, nc_logits, ref_layers, nc_layers = sys.argv[1:5]

a = np.fromfile(ref_logits, np.float32).reshape(-1, V)
b = np.fromfile(nc_logits, np.float32).reshape(-1, V)
n = min(len(a), len(b))
print(f"positions: ref {len(a)}, engine {len(b)}")
for i in range(n):
    d = np.abs(a[i] - b[i])
    cos = float(a[i] @ b[i] / np.linalg.norm(a[i]) / np.linalg.norm(b[i]))
    ta, tb = np.argsort(-a[i])[:5], np.argsort(-b[i])[:5]
    print(f"pos {i:3d}: max|d|={d.max():.4f} mean|d|={d.mean():.5f} cos={cos:.6f} "
          f"argmax {ta[0]}/{tb[0]} {'OK' if ta[0] == tb[0] else 'DIFF'} top5 overlap {len(set(ta) & set(tb))}")

ra = np.fromfile(ref_layers, np.float32).reshape(-1, E, S)
rb = np.fromfile(nc_layers, np.float32).reshape(-1, E, S)
print(f"layers: ref {len(ra)}, engine {len(rb)}")
for il in range(min(len(ra), len(rb))):
    x, y = ra[il].ravel(), rb[il].ravel()
    rel = np.linalg.norm(x - y) / np.linalg.norm(x)
    print(f"layer {il:2d}: rel err {rel:.2e}  |ref| {np.linalg.norm(x):.2f}")

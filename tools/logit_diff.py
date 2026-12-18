#!/usr/bin/env python3
"""Compare two logit dumps (nc-run --dump-logits) on the same tokens:
top-1 agreement, KL(a||b), and each run's perplexity on the actual next tokens.
usage: logit_diff.py tokens.ids a.bin b.bin [n_vocab]"""
import sys, re, numpy as np
ids = [int(x) for x in re.findall(r'\d+', open(sys.argv[1]).read())]
V = int(sys.argv[4]) if len(sys.argv) > 4 else 262144
a = np.memmap(sys.argv[2], np.float32, 'r').reshape(-1, V); b = np.memmap(sys.argv[3], np.float32, 'r').reshape(-1, V)
n = min(len(a), len(b), len(ids) - 1)
def lsm(x):
    x = x.astype(np.float64); x = x - x.max(); return x - np.log(np.exp(x).sum())
same = 0; kl = 0.0; nll_a = 0.0; nll_b = 0.0
for i in range(n):
    la, lb = lsm(a[i]), lsm(b[i])
    same += int(la.argmax() == lb.argmax()); kl += float((np.exp(la) * (la - lb)).sum())
    nll_a -= la[ids[i + 1]]; nll_b -= lb[ids[i + 1]]
print(f'{n} positions: top-1 agreement {100 * same / n:.2f} %, mean KL {kl / n:.5f}, ppl a {np.exp(nll_a / n):.4f}, ppl b {np.exp(nll_b / n):.4f}')

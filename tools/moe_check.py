#!/usr/bin/env python3
"""Check the reference's MoE intermediates (ref_dump REF_MOE_FILE) against an
exact fp32 evaluation of the MXFP4 experts, and against Q8_0-quantized activations.
usage: moe_check.py model.gguf ref_moe.bin layer"""
import sys, struct, numpy as np
sys.path.insert(0, '/work/ref/llama.cpp/gguf-py')
from gguf import GGUFReader

KV = np.array([0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12], np.float32)

def decode(raw, rows, cols):
    b = np.asarray(raw).reshape(rows, cols // 32, 17)
    e = b[:, :, 0].astype(np.int32)
    scale = np.ldexp(np.float32(1), e - 128).astype(np.float32)
    q = b[:, :, 1:]
    w = np.concatenate([KV[q & 15], KV[q >> 4]], axis=2)
    return (w * scale[:, :, None]).reshape(rows, cols)

def q8(x):
    x = x.reshape(-1, 32)
    d = np.abs(x).max(axis=1, keepdims=True) / 127.0
    idd = np.where(d > 0, 1.0 / np.where(d > 0, d, 1), 0)
    return (np.round(x * idd) * d.astype(np.float16).astype(np.float32)).reshape(-1).astype(np.float32)

def rel(a, b): return float(np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-30))

recs = {}
with open(sys.argv[2], 'rb') as f:
    while True:
        h = f.read(76)
        if len(h) < 76: break
        name = h[:64].split(b'\0')[0].decode(); typ, n = struct.unpack('<iq', h[64:])
        recs.setdefault(name, np.frombuffer(f.read(n), np.int32 if typ == 26 else np.float32))
il = int(sys.argv[3])
r = GGUFReader(sys.argv[1])
t = {x.name: x for x in r.tensors}
up, dn = t[f'blk.{il}.ffn_up_exps.weight'], t[f'blk.{il}.ffn_down_exps.weight']
print('up', up.shape, up.data.shape, 'down', dn.shape, dn.data.shape)
n_lat, n_ff, n_exp = [int(v) for v in up.shape]
upb = np.asarray(up.data).reshape(n_exp, -1); dnb = np.asarray(dn.data).reshape(n_exp, -1)
ids = recs[f'ffn_moe_up-{il}.ids']; x = recs[f'ffn_moe_up-{il}.x']
ref_up = recs[f'ffn_moe_up-{il}'].reshape(-1, n_ff); ref_act = recs[f'ffn_moe_relu_sqr-{il}'].reshape(-1, n_ff)
ref_dx = recs[f'ffn_moe_down-{il}.x'].reshape(-1, n_ff); ref_dn = recs[f'ffn_moe_down-{il}'].reshape(-1, n_lat)
print('ids', ids, 'weights', recs.get(f'ffn_moe_weights_scaled-{il}'))
for i, e in enumerate(ids):
    Wu = decode(upb[e], n_ff, n_lat); Wd = decode(dnb[e], n_lat, n_ff)
    h = Wu @ x; hq = Wu @ q8(x)
    act = lambda v: np.maximum(16 * np.tanh(v / 16), 0) ** 2
    a = act(ref_up[i])
    sc = ref_dx[i] / np.where(ref_act[i] != 0, ref_act[i], 1); sc = sc[ref_act[i] != 0]
    d = Wd @ ref_dx[i]; dq = Wd @ q8(ref_dx[i])
    print(f'exp {e:3d}: up exact {rel(h, ref_up[i]):.2e} q8 {rel(hq, ref_up[i]):.2e} | act {rel(a, ref_act[i]):.2e} '
          f'| down.x/act {sc.min():.4g}..{sc.max():.4g} | down exact {rel(d, ref_dn[i]):.2e} q8 {rel(dq, ref_dn[i]):.2e}')

if len(sys.argv) > 4:   # engine dump (NC_MOE_DUMP) of the same layer and token
    raw = open(sys.argv[4], 'rb').read()
    n = len(ids)
    eids = np.frombuffer(raw, np.int32, n); ew = np.frombuffer(raw, np.float32, n, 4 * n)
    ex = np.frombuffer(raw, np.float32, n_lat, 8 * n); eo = np.frombuffer(raw, np.float32, n * n_lat, 8 * n + 4 * n_lat).reshape(n, n_lat)
    print('engine ids', eids, 'same order' if (eids == ids).all() else 'DIFF', 'weights rel', rel(ew, recs[f'ffn_moe_weights_scaled-{il}']))
    print('latent x rel', rel(ex, x))
    for i, e in enumerate(eids):
        j = list(ids).index(e) if e in ids else -1
        if j >= 0: print(f'exp {e:3d}: engine out vs ref down {rel(eo[i], ref_dn[j]):.2e}')
    # the engine's own expert path against exact fp32 numpy on the engine's input
    for i, e in enumerate(eids):
        Wu = decode(upb[e], n_ff, n_lat); Wd = decode(dnb[e], n_lat, n_ff)
        print(f'exp {e:3d}: engine out vs exact(engine x) {rel(eo[i], Wd @ (np.maximum(16 * np.tanh((Wu @ ex) / 16), 0) ** 2)):.2e}')

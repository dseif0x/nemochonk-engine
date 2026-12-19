#!/usr/bin/env python3
"""Turn a published abliteration overlay into a direction file (.abl) for `--ablate`.

An overlay holds weight matrices edited as W' = W - s * u (u^T W), one unit direction u per
decoder block. W' - W has rank 1 and its column space is u, so u comes back from one edited
matrix per block and the same matrix of the original checkpoint. With those directions,
`--ablate file.abl --ablate-scale s` removes the same component from what each block writes,
while the model runs, and the original GGUF stays in use.

Written for the overlays of Nu0p/NemoChonk-Nano-95B-A7B-Preview-Abliterated (manifest format
nemochonk-abliteration-overlay-v1): checkpoint layers that are edited map, in order, to the
GGUF blocks given by --blocks (8-33 there). Blocks outside get a zero vector: not ablated.

  abl_from_overlay.py --manifest overlays/strong-x2.75/manifest.json \\
      --overlay overlays/strong-x2.75/overlay.safetensors --out nemochonk-nu0p-blocks8-33.abl

The original tensors (BF16, 26 x 5 MB) are fetched from Hugging Face by byte range. Needs numpy.
"""
import argparse, json, struct, urllib.request

import numpy as np


def http_range(url, a, b):
    req = urllib.request.Request(url, headers={"Range": "bytes=%d-%d" % (a, b - 1)})
    return urllib.request.urlopen(req, timeout=300).read()


def bf16(buf, shape):
    return (np.frombuffer(buf, "<u2").astype(np.uint32) << 16).view(np.float32).reshape(shape).astype(np.float64)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True); ap.add_argument("--overlay", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--blocks", default="8-33", help="GGUF blocks the edited layers map to, in order")
    ap.add_argument("--n-layer", type=int, default=40); ap.add_argument("--embd", type=int, default=3072)
    a = ap.parse_args()

    man = json.load(open(a.manifest))
    base_url = "https://huggingface.co/%s/resolve/%s/" % (man["base_repo"], man["base_revision"])
    f = open(a.overlay, "rb")
    n = struct.unpack("<Q", f.read(8))[0]
    over_head, over_base = json.loads(f.read(n)), 8 + n
    heads = {}

    def base_tensor(name, shard):
        if shard not in heads:
            n = struct.unpack("<Q", http_range(base_url + shard, 0, 8))[0]
            heads[shard] = (json.loads(http_range(base_url + shard, 8, 8 + n)), 8 + n)
        head, b0 = heads[shard]
        e = head[name]
        return e, http_range(base_url + shard, b0 + e["data_offsets"][0], b0 + e["data_offsets"][1])

    layers = sorted({int(k.split(".")[1]) for k in man["tensors"]})
    lo, hi = (int(x) for x in a.blocks.split("-"))
    if len(layers) != hi - lo + 1:
        raise SystemExit("%d edited layers, but --blocks names %d" % (len(layers), hi - lo + 1))
    dirs = np.zeros((a.n_layer, a.embd), np.float32)
    for blk, layer in zip(range(lo, hi + 1), layers):
        # a matrix that is stored as plain BF16 (the FP8 ones carry rounding of their own)
        name = next((c for c in ("layers.%d.routed_expert_up_proj.weight" % layer, "layers.%d.attention.wo.weight" % layer)
                     if c in man["tensors"] and c.replace(".weight", ".qscale_weight") not in man["tensors"]), None)
        if name is None:
            raise SystemExit("layer %d: no BF16 matrix among the edited tensors" % layer)
        eo = over_head[name]
        f.seek(over_base + eo["data_offsets"][0])
        w1 = bf16(f.read(eo["data_offsets"][1] - eo["data_offsets"][0]), eo["shape"])
        eb, buf = base_tensor(name, man["tensors"][name]["shard"])
        if eb["dtype"] != "BF16" or eo["dtype"] != "BF16" or eb["shape"] != eo["shape"]:
            raise SystemExit("%s: unexpected type or shape" % name)
        w0 = bf16(buf, eb["shape"])
        d = w1 - w0
        u, s, _ = np.linalg.svd(d, full_matrices=False)
        proj = u[:, 0] @ w0
        strength = -float((u[:, 0] @ d) @ proj / (proj @ proj))
        if s[0] < 50 * s[1]:
            raise SystemExit("%s: the edit is not of rank 1 (singular values %.3g, %.3g)" % (name, s[0], s[1]))
        dirs[blk] = u[:, 0]
        print("block %2d (layer %2d): rank-1 to 1 in %.0f, strength %.3f" % (blk, layer, s[0] / s[1], strength), flush=True)
    with open(a.out, "wb") as o:
        o.write(struct.pack("<4I", 0x4241434E, 1, a.embd, a.n_layer))
        o.write(dirs.astype("<f4").tobytes())
    print("%s: %d directions; run with --ablate-scale %s for the overlay's level" % (a.out, hi - lo + 1, man.get("strength", "?")))


if __name__ == "__main__":
    main()

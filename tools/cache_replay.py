# Replays an expert-use trace (NC_TRACE=file) against the engine's cache policy as it is now
# (cache_token / lend / xc_rerank, passes with guesses, the draft layer) and reports the share of
# expert calls of generation passes that find their expert in VRAM, and uploads per pass.
# tools/cache_grid.py runs it over a grid of settings (NC_XC_HALF, NC_XC_THR, NC_XC_ADD,
# NC_XC_BUDGET) and a score with a second, slow count (lam, slow_half).
#   python3 tools/cache_replay.py trace.bin [slots] [slots that stay during a long prompt]
import sys, numpy as np
d = np.fromfile(sys.argv[1], dtype=np.int32)
SLOTS = int(sys.argv[2]) if len(sys.argv) > 2 else 1867
FIXED = int(sys.argv[3]) if len(sys.argv) > 3 else SLOTS - 922
NE = 512; NK = 41 * NE
ev = []; i = 0; n = len(d)
while i < n:
    if d[i] < 0:
        B = -int(d[i]); m = int(d[i + 1]); ev.append(('t', B, d[i + 2:i + 2 + m].copy())); i += 2 + m
    else:
        B = int(d[i]); lay = d[i + 1] // NE; j = i
        while j < n and d[j] == B and d[j] > 0 and d[j + 1] // NE == lay: j += 3
        blk = d[i:j].reshape(-1, 3); ev.append(('w', B, blk[:, 1].copy(), blk[:, 2].copy())); i = j
trunk_layers = sorted({int(e[2][0]) // NE for e in ev if e[0] == 't' and int(e[2][0]) // NE < 40})
LAST = trunk_layers[-1]
if __name__ == '__main__':
    print("events", len(ev), "t:", sum(e[0] == 't' for e in ev), "w:", sum(e[0] == 'w' for e in ev), "last trunk MoE layer", LAST, file=sys.stderr)

def run(half=48.0, thr=1.25, add=4.0, budget=24, lam=0.0, slow_half=2048.0, warm=None, mtp_w=1.0, lag=0, per_req=None, verbose=False):
    rng = np.random.default_rng(1)
    fast = np.zeros(NK); slow = np.zeros(NK); inc = 1.0; sinc = 1.0
    cached = np.zeros(NK, bool); filled = 0; slots = SLOTS
    if warm is not None:
        fast[:] = 2.0 * warm / max(warm.max(), 1e-9); slow[:] = warm
        top = np.argsort(-warm)[:SLOTS]; top = top[warm[top] > 0]; cached[top] = True; filled = len(top)
    hits = calls = ups = passes = 0
    tok = []; lent = False; in_prompt = False
    seg_h = seg_c = 0; segs = []
    def score(k): return fast[k] / inc + lam * slow[k] / sinc
    def rerank():
        nonlocal filled, ups
        out = np.nonzero(~cached & (fast > 0))[0]
        out = out[np.argsort(-score(out))]
        inn = np.nonzero(cached)[0]; inn = inn[np.argsort(score(inn))]; vi = 0
        for k in out:
            if filled < slots: cached[k] = True; filled += 1; ups += 1; continue
            if vi >= len(inn) or score(k) <= thr * score(inn[vi]) + add: break
            cached[inn[vi]] = False; cached[k] = True; vi += 1; ups += 1
    def cache_token(B):
        nonlocal inc, sinc, filled, ups, tok
        inc *= 2.0 ** (B / half); sinc *= 2.0 ** (B / slow_half)
        if inc > 1e200: fast[:] /= inc; inc = 1.0
        if sinc > 1e200: slow[:] /= sinc; sinc = 1.0
        if not tok: return
        keys = np.concatenate(tok); tok = []
        w = np.where(keys // NE >= 40, mtp_w, 1.0)
        np.add.at(fast, keys, inc * w); np.add.at(slow, keys, sinc * w)
        if lent: return
        cand = np.unique(keys); cand = cand[~cached[cand]]
        if len(cand) == 0: return
        cand = cand[np.argsort(-score(cand))]
        bud = budget + B // 2; vict = None; vi = 0
        for k in cand:
            if bud <= 0: break
            bud -= 1
            if filled < slots: cached[k] = True; filled += 1; ups += 1; continue
            if vict is None:
                inn = np.nonzero(cached)[0]; vict = inn[np.argsort(score(inn))][:bud + 1]
            if vi >= len(vict) or score(k) <= thr * score(vict[vi]) + add: break
            cached[vict[vi]] = False; cached[k] = True; vi += 1; ups += 1
    for e in ev:
        if e[0] == 'w':
            B = e[1]
            if not lent:
                # the prompt begins: fresh evidence, older uses fade; the arena's experts leave
                if segs is not None and seg_c: segs.append((seg_h, seg_c)); seg_h = seg_c = 0
                inc *= 2.0 ** (min(B, 256) / half)
                inn = np.nonzero(cached)[0]
                if len(inn) > FIXED:
                    drop = rng.choice(inn, len(inn) - FIXED, replace=False); cached[drop] = False
                filled = int(cached.sum()); slots = FIXED; lent = True
            fw = min(1.0, 256.0 / B)
            np.add.at(fast, e[2], fw * e[3] * inc); np.add.at(slow, e[2], min(1.0, 2048.0 / B) * e[3] * sinc)
            continue
        B, keys = e[1], e[2]
        lay = int(keys[0]) // NE
        if lent and B <= 3 and lay < 40:
            lent = False; slots = SLOTS; rerank()
        if B <= 3:
            h = int(cached[keys].sum()); hits += h; calls += len(keys); seg_h += h; seg_c += len(keys)
        tok.append(keys)
        if lay == LAST:
            cache_token(B); passes += B <= 3
    segs.append((seg_h, seg_c))
    return hits / max(1, calls), ups / max(1, passes), segs

if __name__ == '__main__':
    r, u, segs = run()
    print("engine policy, cold start: hits %.3f, uploads/pass %.1f" % (r, u))
    # warm start from this trace's own long-term counts is optimistic; from its first half, less so
    print("after-prompt segments:", " ".join("%.2f" % (h / c) for h, c in segs))

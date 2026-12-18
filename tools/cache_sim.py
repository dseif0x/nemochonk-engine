# Replays an expert-use trace (nc-run / nc-server with NC_TRACE=file) against cache policies:
# decayed use counts with a half-life in tokens, a swap threshold and an upload budget.
# Prints the miss rate, uploads per token and a cost (misses + 3 per upload) for a grid.
#   python3 tools/cache_sim.py trace.bin [slots]
import sys, numpy as np, itertools
d = np.fromfile(sys.argv[1], dtype=np.int32)
SLOTS = int(sys.argv[2]) if len(sys.argv) > 2 else 2015
NK = 41 * 512
ev = []; i = 0; n = len(d)
while i < n:
    if d[i] < 0:
        B = -d[i]; m = d[i + 1]; ev.append(('t', B, d[i + 2:i + 2 + m])); i += 2 + m
    else:
        B = d[i]; ks = []; cs = []; lay = d[i + 1] // 512
        while i < n and d[i] == B and d[i + 1] // 512 == lay: ks.append(d[i + 1]); cs.append(d[i + 2]); i += 3
        ev.append(('w', B, np.array(ks), np.array(cs)))
first_layer = min(int(e[2][0]) // 512 for e in ev if e[0] == 't')
# group into steps: ('w', B, keys, cnts) per wide batch (all layers), ('t', B, keys) per forward call
steps = []
for e in ev:
    if e[0] == 'w':
        if steps and steps[-1][0] == 'w' and steps[-1][1] == e[1] and int(e[2][0]) // 512 > steps[-1][4]:
            steps[-1][2].append(e[2]); steps[-1][3].append(e[3]); steps[-1][4] = int(e[2][0]) // 512
        else: steps.append(['w', e[1], [e[2]], [e[3]], int(e[2][0]) // 512])
    else:
        if int(e[2][0]) // 512 == first_layer or not steps or steps[-1][0] != 't': steps.append(['t', e[1], [e[2]]])
        else: steps[-1][2].append(e[2])
for s in steps:
    s[2] = np.concatenate(s[2])
    if s[0] == 'w': s[3] = np.concatenate(s[3])
ntok = sum(1 for s in steps if s[0] == 't' and s[1] == 1)
print("steps", len(steps), "gen tokens", ntok, file=sys.stderr)

def run(half=128, thr=1.25, add=1.0, budget=8, span=2048, lru=False, min_cnt=0.0):
    dec = 0.5 ** (1.0 / half)
    cnt = np.zeros(NK, np.float64); inc = 1.0; slot = np.zeros(NK, bool); filled = 0
    last = np.zeros(NK, np.int64); t = 0
    hits = uses = ups = 0
    def swap_in(cands, bud):
        nonlocal filled, ups
        if len(cands) == 0: return
        cands = cands[np.argsort(-cnt[cands])]
        inn = np.nonzero(slot)[0]
        order = inn[np.argsort(last[inn] if lru else cnt[inn])]; vi = 0
        for k in cands[:bud]:
            if cnt[k] < min_cnt * inc: break
            if filled < SLOTS: slot[k] = True; filled += 1; ups += 1; continue
            if vi >= len(order): break
            v = order[vi]
            if not lru and cnt[k] <= thr * cnt[v] + add * inc: break
            slot[v] = False; slot[k] = True; vi += 1; ups += 1
    for s in steps:
        t += 1
        if s[0] == 'w':
            B = s[1]; w = min(1.0, span / B)
            inc /= dec ** min(B, span)
            np.add.at(cnt, s[2], w * s[3] * inc); last[s[2]] = t
            swap_in(np.nonzero(~slot & (cnt > 0.5 * inc))[0], 4000)
        else:
            B, keys = s[1], s[2]
            h = slot[keys]
            if B == 1: hits += int(h.sum()); uses += len(keys)
            inc /= dec ** B
            np.add.at(cnt, keys, inc); last[keys] = t
            swap_in(np.unique(keys[~h]), budget + (B // 2 if budget < 100 else 0))
        if inc > 1e100: cnt /= inc; inc = 1.0
    return 1 - hits / uses, ups / ntok
res = []
for half, thr, add, budget in itertools.product([32, 64, 128, 256, 512], [1.0, 1.25, 2.0], [0.5, 1.0, 2.0, 4.0], [8, 1000]):
    m, u = run(half=half, thr=thr, add=add, budget=budget)
    res.append((280 * m + 3 * u, 280 * m + 1 * u, m, u, half, thr, add, budget))
res.sort()
print("cost3  cost1  miss   upl/tok  half thr add budget")
for r in res[:14]: print("%6.1f %6.1f  %.3f  %5.2f   %4d %.2f %.1f %d" % r)
print("... by cost1")
for r in sorted(res, key=lambda r: r[1])[:6]: print("%6.1f %6.1f  %.3f  %5.2f   %4d %.2f %.1f %d" % r)
for b in [8, 1000]:
    m, u = run(lru=True, budget=b); print("LRU budget %d: miss %.3f upl/tok %.2f cost3 %.1f" % (b, m, u, 280 * m + 3 * u))
    m, u = run(lru=True, budget=b, min_cnt=1.5, half=64); print("LRU admit>=1.5 (half 64) budget %d: miss %.3f upl/tok %.2f cost3 %.1f" % (b, m, u, 280 * m + 3 * u))

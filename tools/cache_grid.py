import itertools, sys
from multiprocessing import Pool
import cache_replay as sim2
def f(p):
    r, u, _ = sim2.run(**p); return (r, u, p)
if __name__ == '__main__':
    base = dict(half=48.0, thr=1.25, add=4.0, budget=24)
    ps = [base]
    for half, thr, add, bud in itertools.product([16, 24, 48, 96, 192], [1.0, 1.25, 2.0], [0.5, 1, 2, 4, 8], [24, 64]):
        ps.append(dict(half=half, thr=thr, add=add, budget=bud))
    for half, lam, sh, add in itertools.product([24, 48, 96], [0.25, 1, 4, 16], [512, 2048, 8192], [1, 4]):
        ps.append(dict(half=half, lam=lam, slow_half=sh, add=add))
    with Pool(8) as pool: res = pool.map(f, ps)
    print("baseline: hits %.3f uploads/pass %.1f" % res[0][:2])
    res.sort(key=lambda r: -r[0])
    for r, u, p in res[:25]: print("%.3f %5.1f  %s" % (r, u, p))
    print("-- best with uploads/pass <= 12")
    for r, u, p in [x for x in res if x[1] <= 12][:10]: print("%.3f %5.1f  %s" % (r, u, p))

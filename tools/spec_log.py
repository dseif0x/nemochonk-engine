# Reads a draft log (nc-server / nc-run with NC_SPEC_LOG=file: every draft with the head's confidence,
# and each request's context) and answers two questions without the GPU:
#   1. how often is a guess right for a given confidence, and which thresholds (NC_SPEC_MIN,
#      NC_SPEC_CHAIN1, NC_SPEC_CHAIN2) give the most tokens per second under a cost model
#      (a pass costs F ms plus T ms per token row);
#   2. what would guesses copied from the context ("the tokens that followed the last time these
#      n tokens occurred") bring, alone or where the context has a match.
#   python3 tools/spec_log.py spec.log
import sys, collections
rows=[l.split() for l in open(sys.argv[1]) if l.startswith('D ')]
# per sequence streams; a new request restarts or continues positions. Build actual token at pos via following lines.
recs=[]  # (p1, ok1, p2, ok2 or None, ng)
by=collections.defaultdict(list)
for r in rows: by[int(r[1])].append((int(r[2]),int(r[3]),int(r[4]),float(r[5]),int(r[6]),float(r[7]),int(r[8])))
for s,L in by.items():
    for i,(pos,nxt,g1,p1,g2,p2,ng) in enumerate(L):
        if i+1>=len(L): continue
        npos,nnxt=L[i+1][0],L[i+1][1]
        d=npos-pos
        if d<1 or d>3: continue       # request boundary
        # tokens at pos+1.. : accepted guesses then nnxt at npos
        actual={npos:nnxt}
        if d>=2: actual[pos+1]=g1
        if d>=3: actual[pos+2]=g2
        ok1=actual.get(pos+1)==g1
        ok2=(actual.get(pos+2)==g2) if (pos+2) in actual else None
        if not ok1: ok2=None
        recs.append((p1,ok1,p2,ok2,ng,d))
n=len(recs); print("drafts",n)
import bisect
def cal(vals,name,edges=(0,.1,.2,.3,.4,.5,.6,.7,.8,.9,.95,.99,1.01)):
    print(name)
    for a,b in zip(edges,edges[1:]):
        v=[ok for p,ok in vals if a<=p<b]
        if v: print("  p in [%.2f,%.2f): n=%5d (%4.1f%%)  accepted %.3f"%(a,b,len(v),100*len(v)/len(vals),sum(v)/len(v)))
cal([(r[0],r[1]) for r in recs],"first guess: head confidence vs correct")
cal([(r[2],r[3]) for r in recs if r[3] is not None],"second guess given first correct (where known): p2 vs correct")
# joint: by p1 bucket, the share where 2nd is known
kn=[r for r in recs if r[1]]
print("first correct:",len(kn),"second outcome known:",sum(r[3] is not None for r in kn))
# cost model: pass = F + T per token row; evaluate policies over the stream (only where outcomes are known)
F,T=9.1,7.4; D2=0.4   # ms: fixed part of a pass, per token row, computing the 2nd guess
def simulate(min1,c1,c2,prod=None):
    time=0.0; toks=0; i=0
    # approximate: treat each record independently: expected tokens and time per pass
    for p1,ok1,p2,ok2,ng,d in recs:
        g=0
        if p1>=min1:
            g=1
            if p1>=c1:
                time+=D2
                if (prod is None and p2>=c2) or (prod is not None and p1*p2>=prod): g=2
        if g==2 and ok1 and ok2 is None: g=1   # unknown outcome: do not count on it
        acc = 0 if g==0 or not ok1 else (2 if g==2 and ok2 else 1)
        time+=F+T*(1+g); toks+=1+acc
    return toks*1000/time
print("model tok/s current (0.30,0.90,0.70): %.1f"%simulate(.30,.90,.70))
best=[]
for min1 in (.3,.4,.45,.5,.55,.6,.7):
    for c1 in (.5,.6,.7,.8,.9,.95):
        for c2 in (.6,.7,.8,.9,.95):
            best.append((simulate(min1,c1,c2),min1,c1,c2))
best.sort(reverse=True)
for b in best[:8]: print("  %.1f  min %.2f chain1 %.2f chain2 %.2f"%b)
print("no second guess: %.1f ; no guesses: %.1f"%(simulate(.3,2,2),simulate(2,2,2)))

# ---- guesses copied from the context
D1=1.28
reqs=[]  # each: dict(hist=[...], recs=[(pos,next,g1,p1,g2,p2,ng)])
cur={}
for l in open(sys.argv[1]):
    a=l.split()
    if a[0]=='H':
        r={'hist':[int(x) for x in a[3:]],'recs':[]}; cur[int(a[1])]=r; reqs.append(r)
    elif a[0]=='D':
        cur[int(a[1])]['recs'].append((int(a[2]),int(a[3]),int(a[4]),float(a[5]),int(a[6]),float(a[7]),int(a[8])))
def analyze(reqs, K=2, mmin=3, c_min=.30, c1=.90, c2=.70, mode='hybrid', verbose=False):
    tot_t=0.0; tot_n=0; n_lk=0; lk_acc=0; lk_g=0; n_pass=0
    for r in reqs:
        seq=list(r['hist']); recs=r['recs']
        if not recs: continue
        # full sequence: hist + generated
        n0=len(seq)
        for i,(pos,nxt,g1,p1,g2,p2,ng) in enumerate(recs):
            while len(seq)<pos: seq.append(None)
            if len(seq)==pos: seq.append(nxt)
            else: seq[pos]=nxt
            if i+1<len(recs):
                d=recs[i+1][0]-pos
                if d>=2: seq.append(g1)
                if d>=3: seq.append(g2)
        N=len(seq)
        # n-gram index built incrementally: for each m, map tuple of last m tokens ending at i -> i (latest)
        MS=[12,8,6,4,3,2]
        idx={m:{} for m in MS}; built=0
        def extend(upto):
            nonlocal built
            for i in range(built,upto):
                for m in MS:
                    if i-m+1>=0: idx[m][tuple(seq[i-m+1:i+1])]=i
            built=upto
        for i,(pos,nxt,g1,p1,g2,p2,ng) in enumerate(recs):
            if i+1>=len(recs): continue
            extend(pos)        # contexts ending before pos (the match must lie in the past)
            actual=seq[pos+1:pos+1+8]
            # lookup: longest suffix ending at pos
            lk=[]; ml=0
            for m in MS:
                if m<mmin or pos-m+1<0: continue
                j=idx[m].get(tuple(seq[pos-m+1:pos+1]))
                if j is not None:
                    lk=seq[j+1:j+1+K]; lk=[x for x in lk if x is not None][:min(K,pos-j)]; ml=m; break
            # mtp plan
            mg=[]; mt=D1
            if p1>=c_min:
                mg=[g1]
                if p1>=c1:
                    mt+=D2
                    if g2>=0 and p2>=c2: mg=[g1,g2]
            use_lk = mode=='hybrid' and len(lk)>0
            if mode=='lookup_only': use_lk=True
            if use_lk:
                g=lk; dt=0.15
                n_lk+=1
            else: g=mg; dt=mt
            acc=0
            for a,b in zip(g,actual):
                if a==b: acc+=1
                else: break
            if use_lk: lk_acc+=acc; lk_g+=len(g)
            tot_t+=F+T*(1+len(g))+dt; tot_n+=1+acc; n_pass+=1
    return tot_n*1000/tot_t, n_lk/max(1,n_pass), lk_acc/max(1,lk_g), tot_n/max(1,n_pass)
print("requests",len(reqs),"context sizes",[len(r['hist']) for r in reqs])
for name,rs in (("all requests",reqs),):
    print(name)
    print("  MTP only (current):        model %.1f tok/s, tokens/pass %.2f"%((lambda x:(x[0],x[3]))(analyze(rs,mode='mtp'))))
    for K in (2,4,8):
        for mmin in (3,6,8):
            v=analyze(rs,K=K,mmin=mmin)
            print("  hybrid K=%d match>=%d: %.1f tok/s, lookup used in %.0f%% of passes, its guesses accepted %.0f%%, tokens/pass %.2f"%(K,mmin,v[0],100*v[1],100*v[2],v[3]))

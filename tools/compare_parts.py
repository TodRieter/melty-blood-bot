"""Like melty.py test, but says which parts of the save differ.   py -3.13 tools/compare_parts.py <pid> <seeds...>"""
import sys,collections; sys.path.insert(0,r"C:\Users\Thomas Wilson\Documents\Melty Blood Bot\tools")
import melty,numpy as np
g=melty.Melty(int(sys.argv[1])); R=melty.RUNS
g.rewind_too(*melty.COUNTERS)
sites=g.sites()
def part(s,i):
    best=None
    for site,st in zip(sites,s.parts):
        if st<=i and site and (best is None or st>=best[0]): best=(st,site)
    return best
def show(t,X,Y):
    where=collections.Counter(); ff={}; size=0; bad=0
    for f,(x,y) in enumerate(zip(X,Y)):
        if x==y: continue
        bad+=1
        for k,(s,st) in enumerate(zip(sites,x.parts)):   # compare each part on its own, so a length change elsewhere cannot hide anything
            if not s or st==0xffffffff or y.parts[k]==0xffffffff: continue
            ends=lambda z: min([p for p in z.parts if p!=0xffffffff and p>z.parts[k]]+[len(z)])
            if x[st:ends(x)]!=y[y.parts[k]:ends(y)]:
                where[hex(s)]+=1; ff.setdefault(hex(s),f)
    print(t,"saves",len(X),"differ",bad,"| parts:",{k:(v,"first",ff[k]) for k,v in where.items()})
for seed in (int(x) for x in sys.argv[2:]):
    g.run(melty.RECORD,R/"live.bin",frames=600,random=1,seed=seed,wait=60)
    for n in ("replay1.bin","replay2.bin"): g.run(melty.REPLAY,R/n)
    L,A,B=[melty.states(R/n) for n in ("live.bin","replay1.bin","replay2.bin")]
    print("seed",seed,"speed",round(600e6/g.replay_us))
    show(" replay/replay",A,B); show(" live/replay",L,A)
    if seed==int(sys.argv[2]): print([(hex(s),p) for s,p in zip(sites,L[100].parts) if s])

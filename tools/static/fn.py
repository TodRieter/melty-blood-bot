import sys,bisect
L=[l.rstrip() for l in open('mb.asm',errors='replace')]
I={}
for i,l in enumerate(L):
    if len(l)>11 and l[10]==':': I.setdefault(l[2:10],i)
def show(a,n=80):
    i=I.get('%08X'%a); print('==',hex(a)); k=0
    for l in L[i:i+n]:
        print(l[2:88]); 
        if 'int         3' in l: break
for a in sys.argv[1:]:
    x,_,n=a.partition(':'); show(int(x,16),int(n or 80))

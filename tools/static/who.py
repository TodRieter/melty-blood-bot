import sys; from bisect import bisect_right
import re
L=[l.rstrip() for l in open('mb.asm',errors='replace')]; calls=sorted({int(m[1],16) for l in L for m in [re.search(r'call +([0-9A-F]{8})$',l)] if m})
for a in sys.argv[1:]:
    x=int(a,16); i=bisect_right(calls,x)-1; print(a,'in',hex(calls[i]))

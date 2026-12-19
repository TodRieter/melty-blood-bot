# MSVC RTTI: class -> vtable -> functions, for the rewind library's classes
import struct,re
p=r'E:\SteamLibrary\steamapps\common\MELTY BLOOD TYPE LUMINA\MBTL.exe'; d=open(p,'rb').read()
pe=struct.unpack_from('<I',d,0x3c)[0]; n=struct.unpack_from('<H',d,pe+6)[0]; o=struct.unpack_from('<H',d,pe+20)[0]; base=struct.unpack_from('<I',d,pe+24+28)[0]
S=[(d[h:h+8].rstrip(b'\0').decode(),)+struct.unpack_from('<4I',d,h+8) for h in (pe+24+o+40*i for i in range(n))]
def va(f):
    for nm,vs,v,rs,ro in S:
        if ro<=f<ro+rs: return f-ro+v+base
def off(a):
    for nm,vs,v,rs,ro in S:
        if v+base<=a<v+base+rs: return a-base-v+ro
print('base',hex(base),'entry',hex(struct.unpack_from('<I',d,pe+24+16)[0]),'dllchar',hex(struct.unpack_from('<H',d,pe+24+70)[0]),S)
text=S[0]; tl,th=text[2]+base,text[2]+base+text[1]
def refs(a): 
    b=struct.pack('<I',a); i=d.find(b); r=[]
    while i>=0: r.append(i); i=d.find(b,i+1)
    return r
for m in re.finditer(rb'\.\?A[UV][^\0]{0,60}(?:GGPO|SyncTest|Peer2Peer|PeerToPeer|Spectator|Backend|IPoll|IQuark)[^\0]{0,60}\0',d):
    nm=m.group()[:-1].decode(); td=va(m.start()-8); 
    for r in refs(td):
        col=r-12
        if d[col:col+4]!=b'\0\0\0\0': continue
        for q in refs(va(col)):
            vt=q+4; f=[]
            while True:
                x=struct.unpack_from('<I',d,vt+4*len(f))[0]
                if not tl<=x<th or len(f)>24: break
                f.append(hex(x))
            if f: print(nm,'vtable',hex(va(vt)),f)
for s in (b'ggpo.network.delay\0',b'ggpo.oop.percent\0',b'CreateMutex',b'SteamAPI_RestartAppIfNecessary\0'):
    i=d.find(s); print(s,hex(va(i)) if i>=0 else None,[hex(va(r)) for r in refs(va(i))][:6] if i>=0 else '')

import re,json,collections,numpy as np,os
from pathlib import Path
from PIL import Image,ImageDraw
C=["Aircraft Carrier","Bulkers","Car Carrier","Container Ship","Cruise","DDG","Recreational","Sailboat","Submarine","Tug"]
R=Path('.')
imgs=sorted(p for s in('train','valid','test') for p in (R/s/'images').iterdir() if p.suffix.lower() in('.jpg','.jpeg','.png'))
def lab(p):
    l=p.parent.parent/'labels'/(p.name.rsplit('.',1)[0]+'.txt'); return int([x for x in open(l) if x.strip()][0].split()[0])
def dh(p):
    a=np.asarray(Image.open(p).convert('L').resize((17,16),Image.LANCZOS),dtype=np.int16); return np.packbits((a[:,1:]>a[:,:-1]).ravel()).tobytes()
def sk(n):
    s=n.rsplit('.',1)[0]; s=re.sub(r'\.rf\.[0-9a-f]{32}$','',s); s=re.sub(r'_(jpg|jpeg|png)$','',s,flags=re.I); return s.lower()
par={}
def f(x):
    par.setdefault(x,x)
    while par[x]!=x: par[x]=par[par[x]]; x=par[x]
    return x
def u(a,b): par[f(a)]=f(b)
L=[lab(p) for p in imgs]
for i,p in enumerate(imgs): u(('i',i),('s',sk(p.name))); u(('i',i),('h',dh(p)))
G=collections.defaultdict(list)
for i in range(len(imgs)): G[f(('i',i))].append(i)
mixed=[g for g in G.values() if len({L[i] for i in g})>1]
print('groups',len(G),'mixed',len(mixed),'imgs',sum(map(len,mixed)))
test=set(json.load(open(os.environ['TESTJSON'])) ) if 'TESTJSON' in os.environ else set()
mixed.sort(key=lambda g:imgs[g[0]].name)
out=Path(os.environ['OUT']); out.mkdir(exist_ok=True)
rec=[[(imgs[i].name,C[L[i]]) for i in g] for g in mixed]
json.dump(rec,open(out/'mixed_all.json','w'))
TW,TH,PER=120,84,12
rows=[]
for gi,g in enumerate(mixed):
    for k in range(0,len(g),PER): rows.append((gi,k,g[k:k+PER]))
RPS=14; n=0
for s in range(0,len(rows),RPS):
    chunk=rows[s:s+RPS]; im=Image.new('RGB',(TW*PER+60,(TH+14)*len(chunk)),'white'); d=ImageDraw.Draw(im)
    for r,(gi,k,g) in enumerate(chunk):
        y=r*(TH+14); d.text((2,y+30),f'G{gi}',fill='red')
        for j,i in enumerate(g):
            t=Image.open(imgs[i]).convert('RGB'); t.thumbnail((TW-4,TH)); im.paste(t,(60+j*TW,y))
            d.text((60+j*TW,y+TH),f'{k+j}:{C[L[i]][:10]}',fill='black')
    im.save(out/f'ts{n:02d}.jpg',quality=80); n+=1
print('sheets',n)

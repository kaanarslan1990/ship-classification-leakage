import re,json,collections,numpy as np,sys
from pathlib import Path
from PIL import Image,ImageDraw
C=["Aircraft Carrier","Bulkers","Car Carrier","Container Ship","Cruise","DDG","Recreational","Sailboat","Submarine","Tug"]
R=Path('.'); OUT=Path(sys.argv[1]); OUT.mkdir(exist_ok=True)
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
clean=[g for g in G.values() if len({L[i] for i in g})==1]
print('groups',len(G),'consistent',len(clean),'imgs',sum(map(len,clean)))
# one representative per stem
items=[]  # (class, stem, rep image, members)
for g in clean:
    bys=collections.defaultdict(list)
    for i in g: bys[sk(imgs[i].name)].append(i)
    for st,m in bys.items():
        m.sort(key=lambda i:imgs[i].name); items.append((L[m[0]],st,m))
items.sort(key=lambda t:(t[0],t[1]))
print('stems',len(items),collections.Counter(C[t[0]] for t in items))
rec=[]
TW,TH,COLS,ROWS=170,120,10,8
for c in range(10):
    its=[t for t in items if t[0]==c]
    for s in range(0,len(its),COLS*ROWS):
        ch=its[s:s+COLS*ROWS]; sid=f'{c}_{s//(COLS*ROWS):02d}'
        im=Image.new('RGB',(TW*COLS,(TH+16)*((len(ch)+COLS-1)//COLS)),'white'); d=ImageDraw.Draw(im)
        for k,(cl,st,m) in enumerate(ch):
            x=(k%COLS)*TW; y=(k//COLS)*(TH+16)
            t=Image.open(imgs[m[0]]).convert('RGB'); t.thumbnail((TW-6,TH)); im.paste(t,(x+3,y))
            d.text((x+3,y+TH+1),f'{k}',fill='red')
            rec.append({'sheet':sid,'k':k,'class':C[cl],'stem':st,'files':[imgs[i].name for i in m],'split_dirs':[imgs[i].parent.parent.name for i in m]})
        im.save(OUT/f'{sid}.jpg',quality=85)
json.dump(rec,open(OUT/'index.json','w'))
print('sheets',len({r['sheet'] for r in rec}))

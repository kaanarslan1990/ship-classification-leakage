import re, collections, json, numpy as np
from pathlib import Path
from PIL import Image
C=["Aircraft Carrier","Bulkers","Car Carrier","Container Ship","Cruise","DDG","Recreational","Sailboat","Submarine","Tug"]
D=Path('ds'); imgs=sorted((D/'test_images').iterdir())
def cls_of(n):
    l=(D/'labels'/(n.rsplit('.',1)[0]+'.txt')); lines=[x for x in open(l) if x.strip()]; return int(lines[0].split()[0])
def dhash(p,size=16):
    im=Image.open(p).convert('L').resize((size+1,size),Image.LANCZOS); a=np.asarray(im,dtype=np.int16)
    return np.packbits((a[:,1:]>a[:,:-1]).ravel()).tobytes()
def stem_key(name):
    s=name.rsplit('.',1)[0]; s=re.sub(r'\.rf\.[0-9a-f]{32}$','',s); s=re.sub(r'_(jpg|jpeg|png)$','',s,flags=re.I); return s.lower()
parent={}
def find(x):
    parent.setdefault(x,x)
    while parent[x]!=x: parent[x]=parent[parent[x]]; x=parent[x]
    return x
def union(a,b): parent[find(a)]=find(b)
for i,p in enumerate(imgs):
    union(('i',i),('s',stem_key(p.name))); union(('i',i),('h',dhash(p)))
G=collections.defaultdict(list)
for i in range(len(imgs)): G[find(('i',i))].append(i)
groups=[[ (imgs[i].name, C[cls_of(imgs[i].name)]) for i in g] for g in G.values()]
mixed=[g for g in groups if len(set(c for _,c in g))>1]
print('test groups',len(groups),'mixed',len(mixed),'images in mixed',sum(len(g) for g in mixed))
json.dump({'groups':groups,'mixed':mixed},open('test_groups.json','w'),indent=0)
cnt=collections.Counter(frozenset(c for _,c in g) for g in mixed)
for k,v in cnt.most_common(): print(v, sorted(k))

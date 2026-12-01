import json,collections,os
C=["Aircraft Carrier","Bulkers","Car Carrier","Container Ship","Cruise","DDG","Recreational","Sailboat","Submarine","Tug"]
d=json.load(open(os.path.join(os.environ.get('AUDIT_DIR','.'),'test_groups.json'))); P=json.load(open(os.path.join(os.environ.get('AUDIT_DIR','.'),'eval','preds.json')))
# per-group member index -> (category, note)
spec={0:{2:('mislabel','Djurgarden passenger ferry labelled Recreational')},
 5:{i:('ambiguous','crop shows container stack and car-carrier hull') for i in range(6)},
 9:{0:('ambiguous','general cargo ship partly hidden by car-carrier hull')},
 12:{3:('mislabel','police launch labelled Tug'),6:('mislabel','police launch labelled Tug'),7:('mislabel','police launch labelled Tug'),
     0:('unidentifiable','tiny blurred boat'),5:('unidentifiable','tiny blurred boat'),8:('unidentifiable','tiny blurred boat')},
 13:{i:('unidentifiable','heavily pixelated crop') for i in (0,2,5,6,7,8)},
 17:{2:('mislabel','pilot boat labelled Recreational'),3:('mislabel','pilot boat labelled Recreational')},
 18:{i:('mislabel','pilot boat labelled Recreational') for i in (0,2,3,6,7,8)},
 20:{i:('mislabel','small tanker labelled Bulkers') for i in (1,2,3)},
 28:{i:('unidentifiable','few-pixel object labelled Sailboat') for i in (0,2,4)},
 32:{i:('mislabel','aircraft-carrier crop labelled Tug') for i in (1,2,3)},
 34:{0:('unidentifiable','blurred object labelled Recreational'),2:('unidentifiable','distant hull labelled Bulkers')},
 35:{i:('ambiguous','destroyer in front of car carrier') for i in range(4)},
 36:{i:('mislabel','geared bulk/general cargo ship labelled Container Ship') for i in (0,2,14)}|{i:('unidentifiable','blurred crop labelled Container Ship') for i in (7,10,11)}}
rows=[]
for gi,g in enumerate(d['mixed']):
    for mi,(n,c) in enumerate(g):
        cat,note=spec.get(gi,{}).get(mi,('correct','crop of a different vessel from the same source photo; label matches the vessel shown'))
        rows.append(dict(group=gi,member=mi,file=n,label=c,category=cat,note=note,eff_pred=C[P['eff'][n]],yolo_pred=C[P['yolo'][n]] if P['yolo'][n]>=0 else None))
cnt=collections.Counter(r['category'] for r in rows)
gt=P['gt']; allf=list(gt)
def acc(m,ex):
    k=[f for f in allf if f not in ex]; return round(sum(P[m][f]==gt[f] for f in k)/len(k),4),len(k)
ex1={r['file'] for r in rows if r['category'] in('mislabel','unidentifiable')}
ex2=ex1|{r['file'] for r in rows if r['category']=='ambiguous'}
res={}
for m in('eff','yolo'):
    res[m]={'all':acc(m,set()),'excl_mislabel_unident':acc(m,ex1),'excl_all_flagged':acc(m,ex2),
      'errors_on_flagged':sum(P[m][f]!=gt[f] for f in ex2),'errors_total':sum(P[m][f]!=gt[f] for f in allf),
      'agree_with_label_on_mislabel':sum(P[m][r['file']]==gt[r['file']] for r in rows if r['category']=='mislabel')}
# recreational/tug confusions
def conf(m,ex):
    R,T=6,9; return sum(1 for f in allf if f not in ex and {gt[f],P[m][f]}=={R,T})
for m in('eff','yolo'): res[m]['rec_tug_conf_all']=conf(m,set()); res[m]['rec_tug_conf_clean']=conf(m,ex1)
# per-class recall Recreational/Tug
for m in('eff','yolo'):
  for c in(6,9):
    for tag,ex in(('all',set()),('clean',ex1)):
      k=[f for f in allf if gt[f]==c and f not in ex]; res[m][f'recall_{C[c]}_{tag}']=(round(sum(P[m][f]==c for f in k)/len(k),4),len(k))
print(cnt,len(rows),sum(1 for gi in range(40) if gi in spec)); print(json.dumps(res,indent=1))
json.dump(dict(description='Manual audit of the 40 label-conflicting duplicate groups (226 images) in the group-aware test split (seed 42, 796 images). Groups rebuilt with the same union-find (file stem + identical 256-bit dHash). Each image inspected visually on 2026-12-01.',
 n_test=len(allf),n_mixed_groups=40,n_images=len(rows),counts=dict(cnt),models={'EfficientNet-B4 (group split)':res['eff'],'YOLOv11s (group split)':res['yolo']},images=rows),open(os.environ.get('OUT','label_audit_test.json'),'w'),indent=1,ensure_ascii=False)

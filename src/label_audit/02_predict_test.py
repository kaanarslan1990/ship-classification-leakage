import json,sys,torch,torch.nn as nn,timm,pathlib
from PIL import Image
import torchvision.transforms as T
from ultralytics import YOLO
import os
A=os.environ.get('AUDIT_DIR','.')  # contains ds/test_images and ds/labels
K=os.environ.get('GROUP_RUN_DIR','kaggle_outputs/gemi-faz1-grup-split-egitim')  # group-split weights (Release artifacts-2026-11-09)
C=["Aircraft Carrier","Bulkers","Car Carrier","Container Ship","Cruise","DDG","Recreational","Sailboat","Submarine","Tug"]
imgs=sorted(pathlib.Path(A+'/ds/test_images').glob('*.jpg'))
stem=lambda p:p.name.rsplit('.',1)[0]
gt={p.name:int(open(A+'/ds/labels/'+stem(p)+'.txt').readline().split()[0]) for p in imgs}
class M(nn.Module):
    def __init__(s):
        super().__init__(); s.backbone=timm.create_model("efficientnet_b4",pretrained=False,num_classes=0,global_pool="")
        s.pool=nn.AdaptiveAvgPool2d(1); s.head=nn.Sequential(nn.Flatten(),nn.Linear(1792,512),nn.BatchNorm1d(512),nn.ReLU(True),nn.Dropout(.3),nn.Linear(512,10))
    def forward(s,x): return s.head(s.pool(s.backbone.forward_features(x)))
m=M(); m.load_state_dict(torch.load(K+'/best_efficientnet_b4_group.pth',map_location='cpu')); m.eval()
tf=T.Compose([T.Resize((380,380)),T.ToTensor(),T.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])])
torch.set_num_threads(8); eff={}
with torch.no_grad():
    for i in range(0,len(imgs),16):
        b=imgs[i:i+16]; x=torch.stack([tf(Image.open(p).convert('RGB')) for p in b])
        for p,y in zip(b,m(x).argmax(1).tolist()): eff[p.name]=y
y=YOLO(K+'/yolo_runs/yolov11s_group/weights/best.pt'); yol={}
for p in imgs:
    r=y.predict(str(p),verbose=False,conf=0.001)[0]
    yol[p.name]=int(r.boxes.cls[r.boxes.conf.argmax()]) if len(r.boxes) else -1
json.dump({'gt':gt,'eff':eff,'yolo':yol},open(A+'/eval/preds.json','w'))
print('done',sum(eff[k]==gt[k] for k in gt)/len(gt),sum(yol[k]==gt[k] for k in gt)/len(gt))

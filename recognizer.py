"""Распознаватель лекарственной формы: вырезка, сеть, вывод."""
import os, cv2, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from ultralytics.nn.tasks import ClassificationModel
SZ = 112


def patch(im,b,ctx,out,inter=None):
    r=max(b[2]-b[0],b[3]-b[1])*ctx/2;s=out/(2*r);cx,cy=(b[0]+b[2])/2,(b[1]+b[3])/2
    A=np.float32([[s,0,out/2-s*cx],[0,s,out/2-s*cy]])
    if s<.5:
        k=int(1/s);im=cv2.blur(im,(k,k)) if inter is None else im
    return cv2.warpAffine(im,A,(out,out),flags=cv2.INTER_LINEAR if inter is None else inter,borderMode=cv2.BORDER_REFLECT_101 if inter is None else cv2.BORDER_CONSTANT)


class Net(nn.Module):
    def __init__(s):
        super().__init__();m=ClassificationModel('yolo11n-cls.yaml',nc=1000,verbose=False)
        if os.path.exists('w/yolo11n-cls.pt'):m.load_state_dict(torch.load('w/yolo11n-cls.pt',weights_only=False)['model'].float().state_dict())
        s.body=m.model[:-1];h=m.model[-1];s.conv=h.conv;s.fc=nn.Linear(h.linear.in_features,3)
    def forward(s,x):
        f=F.adaptive_avg_pool2d(s.conv(s.body(x)),1).flatten(1);return s.fc(F.dropout(f,.3,s.training)),f


def crops(im,B): return np.stack([patch(im,b,1.25,SZ) for b in B]) if len(B) else np.zeros((0,SZ,SZ,3),np.uint8)


@torch.inference_mode()
def infer(net,im,B):
    x=crops(im,B)
    if not len(x):return np.zeros((0,3),np.float32),np.zeros((0,1280),np.float32)
    x=torch.from_numpy(x[...,::-1].copy()).permute(0,3,1,2).float()/255
    L=[];Q=[]
    for k in range(0,len(x),64):
        l,f=net(x[k:k+64]);l2,f2=net(x[k:k+64].rot90(1,(2,3)));L.append((l+l2)/2);Q.append((f+f2)/2)
    return torch.cat(L).numpy(),torch.cat(Q).numpy()

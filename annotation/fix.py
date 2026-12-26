import sys;sys.path.insert(0,'.')
from ann import *
import torch
from ultralytics import SAM
m=SAM('w/sam2.1_b.pt');ids={int(a[:4]):b for a,b in IDX}
def run(num,box,**k):
    f=f'{R}/images/{ids[num]}.jpg'
    with torch.inference_mode(): r=m(f,bboxes=[box],verbose=False,conf=0.0,**k)[0]
    return r.masks.data[0].cpu().numpy().astype(np.uint8)
out={}
# 0255: маска инвертирована -> дополнение
o=pickle.load(open(f'sam/{ids[255].split("/")[-1]}.pkl','rb'))[0]
im=cv2.imread(f'{R}/images/{ids[255]}.jpg');hsv=cv2.cvtColor(im,cv2.COLOR_BGR2HSV)
out[(255,0)]=clean(cv2.morphologyEx((hsv[...,1]>45).astype(np.uint8),cv2.MORPH_CLOSE,np.ones((9,9))))
# 0120:0 рамка исходной разметки обрезана снизу
im=cv2.imread(f'{R}/images/{ids[120]}.jpg');h,w=im.shape[:2]
b=pickle.load(open(f'sam/{ids[120].split("/")[-1]}.pkl','rb'));print([x['box'].round() for x in b[:3]])
x0,y0,x1,y1=b[0]['box'];y1n=b[1]['box'][3];out[(120,0)]=run(120,[x0,y0,x1+2,y1n+3])
out[(170,1)]=run(170,[262,331,358,421])
for k,v in out.items():
    ys,xs=np.where(v);print(k,xs.min(),ys.min(),xs.max(),ys.max(),v.sum())
for num in (377,392):
    for k,o in enumerate(pickle.load(open(f'sam/{ids[num].split("/")[-1]}.pkl','rb'))):
        if cls(num,k)==2:
            c=np.vstack(cv2.findContours(clean(mu.decode(o['rle'])),0,2)[0]);v=np.zeros(mu.decode(o['rle']).shape,np.uint8)
            cv2.fillPoly(v,[cv2.convexHull(c)],1);out[(num,k)]=v
pickle.dump({k:mu.encode(np.asfortranarray(v)) for k,v in out.items()},open('fix.pkl','wb'))
vis=[]
for num in (255,120,170,377):
    im=cv2.imread(f'{R}/images/{ids[num]}.jpg')
    for (n,k),v in out.items():
        if n==num: cv2.drawContours(im,cv2.findContours(v,0,2)[0],-1,(0,0,255),2)
    s=560/max(im.shape[:2]);im=cv2.resize(im,None,fx=s,fy=s);p=np.zeros((560,560,3),np.uint8);p[:im.shape[0],:im.shape[1]]=im;vis.append(p)
cv2.imwrite('fix.jpg',np.vstack([np.hstack(vis[:2]),np.hstack(vis[2:])]))

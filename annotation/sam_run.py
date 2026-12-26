import time,torch,glob,os,cv2,numpy as np,pickle
from pycocotools import mask as mu
from ultralytics import SAM
m=SAM('w/sam2.1_b.pt')
R='medical-pills';os.makedirs('sam',exist_ok=True)
fs=sorted(glob.glob(R+'/images/*/*.jpg'))
# разнородные кадры сначала, видео в конце
fs.sort(key=lambda f:os.path.basename(f).startswith('Frame'))
t=time.time()
for i,f in enumerate(fs):
    n=os.path.basename(f)[:-4];o=f'sam/{n}.pkl'
    if os.path.exists(o): continue
    lf=f.replace('/images/','/labels/')[:-3]+'txt'
    if not os.path.getsize(lf): pickle.dump([],open(o,'wb'));continue
    im=cv2.imread(f);h,w=im.shape[:2];L=np.loadtxt(lf,ndmin=2)
    b=np.stack([(L[:,1]-L[:,3]/2)*w,(L[:,2]-L[:,4]/2)*h,(L[:,1]+L[:,3]/2)*w,(L[:,2]+L[:,4]/2)*h],1)
    with torch.inference_mode(),torch.autocast('cpu',torch.bfloat16):
        r=m(f,bboxes=b.tolist(),verbose=False,conf=0.0)[0]
    M=r.masks.data.cpu().numpy().astype(np.uint8);assert len(M)==len(b),(n,len(M),len(b))
    pickle.dump([dict(box=b[k],rle=mu.encode(np.asfortranarray(M[k])),conf=float(r.boxes.conf[k])) for k in range(len(b))],open(o,'wb'))
    if i%20==0: print(i,n,round(time.time()-t),flush=True)
print('done',time.time()-t)

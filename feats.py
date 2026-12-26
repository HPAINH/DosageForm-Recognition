"""Вырезки по гипотезам детектора -> оценки распознавателя и признаки. python feats.py <det> <rec> <folds>"""
import os;os.environ.setdefault('X','1')
import sys;DT,RT,FS=sys.argv[1],sys.argv[2],[int(x) for x in sys.argv[3].split(',')]
sys.argv=['x',RT,'1','1']
from train_rec import *
from ev import nms,BY
for f in FS:
    o=pickle.load(open(f'out/{DT}_f{f}.pkl','rb'))['out'];net=Net();net.load_state_dict(torch.load(f'out/{RT}_f{f}.pt'));net.eval();R={};t=0;c=0
    for n,(b,s,_,_) in o.items():
        k=nms(b,s.max(1),.6);k=k[s[k].max(1)>.02][:150];b,s=b[k],s[k]
        im=cv2.imread(P+BY[n]['orig']+'.jpg');h,w=im.shape[:2];q=b.copy();q[:,[0,2]]=q[:,[0,2]].clip(0,w);q[:,[1,3]]=q[:,[1,3]].clip(0,h)
        ok=(q[:,2]-q[:,0]>2)&(q[:,3]-q[:,1]>2);q,s=q[ok],s[ok];t0=time.time();l,F_=infer(net,im,q);t+=time.time()-t0;c+=1
        R[n]=(q,s,l,F_/np.maximum(np.linalg.norm(F_,axis=1,keepdims=True),1e-6))
    pickle.dump(R,open(f'out/{DT}_{RT}_f{f}.pkl','wb'));print(f,'ms/img',1000*t/c,flush=True)

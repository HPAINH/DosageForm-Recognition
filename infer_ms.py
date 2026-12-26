"""Вывод детектора в двух масштабах: 640 для всех объектов, 320 только для крупных.
python infer_ms.py <метка весов> <исходные веса>  -> out/<метка>m_f*.pkl"""
import os,sys,pickle,time,math,cv2,numpy as np,torch
from core import nms
from ultralytics.nn.tasks import DetectionModel
TAG,W=sys.argv[1],sys.argv[2];torch.set_num_threads(2);BIG=.2
D=pickle.load(open('data.pkl','rb'));P=os.environ.get('PILL_DATA','../PillForm-507')+'/images/'
def build(sd):
    m=DetectionModel(W.replace('.pt','.yaml'),nc=80,verbose=False);H=m.model[-1]
    for n in('cv3','one2one_cv3'):
        for b in(getattr(H,n,None) or []):b[-1]=torch.nn.Conv2d(b[-1].in_channels,3,1)
    H.nc,H.no=3,3+4*H.reg_max;m.load_state_dict(sd);return m.float().eval()
@torch.inference_mode()
def run(e,im,TS):
    H=e.model[-1];h,w=im.shape[:2];s=TS/max(h,w);nh,nw=round(h*s),round(w*s);can=np.full((math.ceil(nh/32)*32,math.ceil(nw/32)*32,3),114,np.uint8)
    can[:nh,:nw]=cv2.resize(im,(nw,nh),interpolation=cv2.INTER_LINEAR if s<=1 else cv2.INTER_CUBIC);x=torch.from_numpy(can[...,::-1].copy()).permute(2,0,1)[None].float()/255
    E=getattr(H,'end2end',False)
    if E:H.end2end=False
    y=e(x);y=(H._inference(y[1]['one2one']) if E else y[0])[0].T.numpy()
    if E:H.end2end=True
    y=y[y[:,4:].max(1)>.005];y=y[np.argsort(-y[:,4:].max(1))[:3000]]
    return np.c_[y[:,0]-y[:,2]/2,y[:,1]-y[:,3]/2,y[:,0]+y[:,2]/2,y[:,1]+y[:,3]/2]/s,y[:,4:]
if __name__=='__main__':
    for f in range(5):
        e=build(torch.load(f'out/{TAG}_f{f}.pt',weights_only=True)['model']);out={};t=[]
        for i in D:
            if i['fold']!=f or(i['source']=='video' and i['num']%23):continue
            im=cv2.imread(P+i['orig']+'.jpg');t0=time.time();b,s=run(e,im,640);b2,s2=run(e,im,320);t.append(time.time()-t0)
            k=np.maximum(b2[:,2]-b2[:,0],b2[:,3]-b2[:,1])>BIG*max(i['w'],i['h'])
            q=s.max(1)>.3;c=b[q][nms(b[q],s[q].max(1))] if q.any() else np.zeros((0,4))
            if len(c) and k.any():   # крупная рамка, внутри которой лежат две и более найденных, — не препарат (тарелка, блистер)
                lt=np.maximum(c[:,None,:2],b2[None,:,:2]);rb=np.minimum(c[:,None,2:],b2[None,:,2:]);I=np.clip(rb-lt,0,None).prod(2)/np.prod(c[:,2:]-c[:,:2],1)[:,None]
                k&=(I>.8).sum(0)<2
            out[i['num']]=(np.r_[b,b2[k]].astype(np.float32),np.r_[s,s2[k]].astype(np.float32),None,1.)
        pickle.dump(dict(out=out,ms=1000*np.median(t)),open(f'out/{TAG}m_f{f}.pkl','wb'));print(TAG,f,round(1000*np.median(t)),'мс',flush=True)

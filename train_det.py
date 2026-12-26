"""Обучение одностадийного детектора на одной части перекрёстной проверки.
python train_det.py <веса> <часть> <uniform|scene> <метка>"""
import sys,pickle,time,math,copy,os,cv2,numpy as np,torch
from ultralytics.nn.tasks import DetectionModel
from ultralytics.cfg import get_cfg
from ultralytics.utils import DEFAULT_CFG
W,FOLD,SAMP,TAG=sys.argv[1],int(sys.argv[2]),sys.argv[3],sys.argv[4]
EP=int(os.environ.get('EP',25));SZ=480;TS=int(os.environ.get('TS',640));BS=8;SEED=int(os.environ.get('SEED',0))
torch.set_num_threads(2);cv2.setNumThreads(1);torch.manual_seed(SEED);rng=np.random.default_rng(SEED*100+FOLD)
D=pickle.load(open('data.pkl','rb'));P=os.environ.get('PILL_DATA','../PillForm-507')+'/images/'
tr=[i for i in D if i['fold']!=FOLD];te=[i for i in D if i['fold']==FOLD and not(i['source']=='video' and i['num']%23!=0)]
IM={i['num']:cv2.imread(P+i['orig']+'.jpg') for i in tr}
# веса выборки: видеосцена приравнена к VID кадрам
VID=12;nv=sum(i['source']=='video' for i in tr);w=np.array([VID/nv if (i['source']=='video' and SAMP=='scene') else 1. for i in tr]);N=int(round(sum(VID/nv if i['source']=='video' else 1. for i in tr)));w/=w.sum()
print(TAG,'fold',FOLD,'train',len(tr),'per epoch',N,'test',len(te),flush=True)
def place(can,i,cx,cy,s,ang,fx,fy,clip):
    im=IM[i['num']];h,w=im.shape[:2];c,sn=math.cos(ang)*s,math.sin(ang)*s
    A=np.array([[c*fx,-sn*fy,0],[sn*fx,c*fy,0]],np.float32);A[:,2]=[cx-A[0,0]*w/2-A[0,1]*h/2,cy-A[1,0]*w/2-A[1,1]*h/2]
    x0,y0,x1,y1=clip;A2=A.copy();A2[0,2]-=x0;A2[1,2]-=y0
    can[y0:y1,x0:x1]=cv2.warpAffine(im,A2,(x1-x0,y1-y0),flags=cv2.INTER_AREA if s<.7 else cv2.INTER_LINEAR,borderValue=(114,114,114))
    o=[]
    for a in i['ann']:
        q=np.array(a['poly'],np.float32)@A[:,:2].T+A[:,2];b=np.r_[q.min(0),q.max(0)];f=(b[2]-b[0])*(b[3]-b[1])
        b=np.r_[np.maximum(b[:2],[x0,y0]),np.minimum(b[2:],[x1,y1])];bw,bh=b[2]-b[0],b[3]-b[1]
        if bw>3 and bh>3 and bw*bh>.25*f:o.append((a['cls'],*b))
    return o
def geo():
    ang=rng.uniform(-.26,.26)+(math.pi/2*rng.integers(0,4) if rng.random()<.5 else 0);return ang,rng.choice([-1,1]),rng.choice([-1,1]) if rng.random()<.5 else 1
def sample(mos):
    can=np.full((SZ,SZ,3),114,np.uint8);o=[]
    if mos:
        xc,yc=rng.integers(int(SZ*.3),int(SZ*.7),2)
        for clip in((0,0,xc,yc),(xc,0,SZ,yc),(0,yc,xc,SZ),(xc,yc,SZ,SZ)):
            i=tr[rng.choice(len(tr),p=w)];h,wd=IM[i['num']].shape[:2];s=SZ/max(h,wd)*rng.uniform(.45,1.1);a,fx,fy=geo()
            o+=place(can,i,(clip[0]+clip[2])/2+rng.normal(0,25),(clip[1]+clip[3])/2+rng.normal(0,25),s,a,fx,fy,clip)
    else:
        i=tr[rng.choice(len(tr),p=w)];h,wd=IM[i['num']].shape[:2];s=SZ/max(h,wd)*math.exp(rng.uniform(math.log(.6),math.log(1.5)));a,fx,fy=geo()
        o+=place(can,i,SZ/2+rng.normal(0,30),SZ/2+rng.normal(0,30),s,a,fx,fy,(0,0,SZ,SZ))
    g=rng.uniform(-1,1,3)*[.015,.6,.4]+1;x=np.arange(256);hsv=cv2.cvtColor(can,cv2.COLOR_BGR2HSV)
    can=cv2.cvtColor(np.dstack([cv2.LUT(hsv[...,0],((x*g[0])%180).astype(np.uint8)),cv2.LUT(hsv[...,1],np.clip(x*g[1],0,255).astype(np.uint8)),cv2.LUT(hsv[...,2],np.clip(x*g[2],0,255).astype(np.uint8))]),cv2.COLOR_HSV2RGB)
    return can,o
m=DetectionModel(W.replace('.pt','.yaml'),nc=3,verbose=False);m.load(torch.load(f'w/{W}',weights_only=False)['model'].float(),verbose=False)
m.args=get_cfg(DEFAULT_CFG);m.args.epochs=EP;m=m.to(memory_format=torch.channels_last).train()
for k,v in m.named_parameters(): v.requires_grad_('dfl' not in k)
dec=[p for p in m.parameters() if p.requires_grad and p.ndim>1];nod=[p for p in m.parameters() if p.requires_grad and p.ndim<=1]
opt=torch.optim.AdamW([{'params':dec,'weight_decay':5e-4},{'params':nod,'weight_decay':0}],lr=1e-3,betas=(.9,.999))
ema=copy.deepcopy(m).eval();it=0;IT=math.ceil(N/BS);tot=IT*EP;t0=time.time()
for ep in range(EP):
    L=0
    for _ in range(IT):
        B=[sample(ep<EP-5 and rng.random()<.6) for _ in range(BS)]
        x=torch.from_numpy(np.stack([b[0] for b in B])).permute(0,3,1,2).contiguous(memory_format=torch.channels_last).float()/255
        T=np.array([(k,c,(a+cc)/2/SZ,(b+d)/2/SZ,(cc-a)/SZ,(d-b)/SZ) for k,(_,o) in enumerate(B) for c,a,b,cc,d in o],np.float32).reshape(-1,6);T=torch.from_numpy(T)
        lr=1e-3*(min(1,(it+1)/(1.5*IT)))*(.04+.96*(1+math.cos(math.pi*it/tot))/2)
        for g in opt.param_groups:g['lr']=lr
        with torch.autocast('cpu',torch.bfloat16):l,_=m(dict(img=x,batch_idx=T[:,0],cls=T[:,1:2],bboxes=T[:,2:]))
        l=l.sum();opt.zero_grad(set_to_none=True);l.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),10);opt.step();it+=1;L+=l.item()
        d=.9999*(1-math.exp(-it/2000))
        with torch.no_grad():
            for (a,b) in zip(ema.state_dict().values(),m.state_dict().values()):
                if a.dtype.is_floating_point:a.mul_(d).add_(b,alpha=1-d)
    if hasattr(getattr(m,'criterion',None),'update'):m.criterion.update()
    if ep%5==4 or ep==0:print(f'ep {ep+1} loss {L/IT:.2f} {time.time()-t0:.0f}s',flush=True)
os.makedirs('out',exist_ok=True);e=ema.float().eval();torch.save({'model':e.half().state_dict()},f'out/{TAG}_f{FOLD}.pt');e.float()
H=e.model[-1];E2E=getattr(H,'end2end',False);out={};tt=[]
with torch.inference_mode():
    for i in te:
        im=cv2.imread(P+i['orig']+'.jpg');h,w_=im.shape[:2];s=TS/max(h,w_);nh,nw=round(h*s),round(w_*s);ph,pw=math.ceil(nh/32)*32,math.ceil(nw/32)*32
        can=np.full((ph,pw,3),114,np.uint8);can[:nh,:nw]=cv2.resize(im,(nw,nh),interpolation=cv2.INTER_LINEAR if s<=1 else cv2.INTER_CUBIC)
        x=torch.from_numpy(can[...,::-1].copy()).permute(2,0,1)[None].float()/255;t=time.time()
        H.end2end=False if E2E else E2E;y=e(x);y=(H._inference(y[1]['one2one']) if E2E else y[0])[0].T.numpy()
        if E2E:H.end2end=True
        tt.append(time.time()-t);k=y[:,4:].max(1)>.005;y=y[k];y=y[np.argsort(-y[:,4:].max(1))[:3000]]
        bx=np.c_[y[:,0]-y[:,2]/2,y[:,1]-y[:,3]/2,y[:,0]+y[:,2]/2,y[:,1]+y[:,3]/2]/s if not E2E or abs(y[:,2]).max()<1e9 else None
        out[i['num']]=(bx.astype(np.float32),y[:,4:].astype(np.float32),y[:,:4].astype(np.float32),s)
pickle.dump(dict(out=out,ms=1000*np.median(tt),train_s=time.time()-t0),open(f'out/{TAG}_f{FOLD}.pkl','wb'));print('done',FOLD,f'{time.time()-t0:.0f}s infer {1000*np.median(tt):.0f} ms',flush=True)

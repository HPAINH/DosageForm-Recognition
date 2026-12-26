"""Обучение распознавателя лекарственной формы по вырезкам.
python train_rec.py <метка> <баланс 0/1> <замена фона 0/1>   (все пять частей)"""
import sys,pickle,time,math,copy,os,cv2,numpy as np,torch,torch.nn as nn,torch.nn.functional as F
from recognizer import patch,Net,crops,infer
from pycocotools import mask as mu
TAG,BAL,BGS=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]);FOLDS=[int(x) for x in os.environ.get('FOLDS','0,1,2,3,4').split(',')]
EP=int(os.environ.get('EP',12));NS=int(os.environ.get('NS',2400));SZ=112;PS=176;CTX=1.9;BS=48;SEED=int(os.environ.get('SEED',0))
torch.set_num_threads(2);cv2.setNumThreads(1);HUE=int(os.environ.get('HUE',0))
D=pickle.load(open('data.pkl','rb'));P=os.environ.get('PILL_DATA','../PillForm-507')+'/images/'
if __name__=='__main__':
    assert os.path.exists('w/yolo11n-cls.pt'),'нужны исходные веса w/yolo11n-cls.pt, см. run.sh'
    PT=[];BGI=[]
    for i in D:
        if i['source']=='video' and i['num']%10: continue
        im=cv2.imread(P+i['orig']+'.jpg')
        if i['source']=='background':BGI.append((i['fold'],im))
        for a in i['ann']:PT.append((patch(im,a['box'],CTX,PS),patch(mu.decode(a['rle']).copy(order='C')*255,a['box'],CTX,PS,cv2.INTER_LINEAR),a['cls'],i['scene'],i['num'],i['fold']))
    for FO in FOLDS:
        torch.manual_seed(SEED);rng=np.random.default_rng(SEED*10+FO);T=[k for k,p in enumerate(PT) if p[5]!=FO];C=np.array([PT[k][2] for k in T]);T=np.array(T)
        BG=[b for f,b in BGI if f!=FO];tree={}
        for k in T:tree.setdefault(PT[k][2],{}).setdefault(PT[k][3],{}).setdefault(PT[k][4],[]).append(k)
        def draw():
            if not BAL:return rng.choice(T)
            t=tree[rng.integers(3)]
            for _ in range(2):t=t[rng.choice(list(t))]
            return rng.choice(t)
        def aug(k):
            p,m,c=PT[k][:3];a=rng.uniform(0,2*math.pi);s=SZ/(PS/CTX*1.25)*math.exp(rng.uniform(-.2,.2));co,si=math.cos(a)*s,math.sin(a)*s;fx=rng.choice([-1,1])
            A=np.float32([[co*fx,-si,0],[si*fx,co,0]]);t=rng.normal(0,3,2);A[:,2]=[SZ/2+t[0]-A[0].sum()*PS/2,SZ/2+t[1]-A[1].sum()*PS/2]
            x=cv2.warpAffine(p,A,(SZ,SZ),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT_101)
            if BGS and rng.random()<.35:
                mm=cv2.GaussianBlur(cv2.warpAffine(m,A,(SZ,SZ)),(3,3),0)
                if rng.random()<.5:
                    b=BG[rng.integers(len(BG))];q=rng.integers(120,300);y0,x0=rng.integers(0,b.shape[0]-q),rng.integers(0,b.shape[1]-q);b=cv2.resize(b[y0:y0+q,x0:x0+q],(SZ,SZ),interpolation=cv2.INTER_AREA)
                else:b=cv2.warpAffine(PT[rng.choice(T)][0],A,(SZ,SZ),borderMode=cv2.BORDER_REFLECT_101);b=cv2.GaussianBlur(b,(0,0),6)
                mm=mm[...,None].astype(np.float32)/255;x=(x*mm+b*(1-mm)).astype(np.uint8)
            h=cv2.cvtColor(x,cv2.COLOR_BGR2HSV);g=np.arange(256);r=rng.uniform(-1,1,3);r[0]*=5 if (HUE and rng.random()<.5) else 1
            h=np.dstack([cv2.LUT(h[...,0],((g+r[0]*18)%180).astype(np.uint8)),cv2.LUT(h[...,1],np.clip(g*(1+.5*r[1]),0,255).astype(np.uint8)),cv2.LUT(h[...,2],np.clip(g*(1+.4*r[2]),0,255).astype(np.uint8))]);x=cv2.cvtColor(h,cv2.COLOR_HSV2RGB)
            if rng.random()<.3:
                q=int(rng.integers(28,80));x=cv2.resize(cv2.resize(x,(q,q),interpolation=cv2.INTER_AREA),(SZ,SZ),interpolation=cv2.INTER_LINEAR)
            return x,c
        net=Net().to(memory_format=torch.channels_last).train();opt=torch.optim.AdamW([{'params':[p for n,p in net.named_parameters() if 'fc' not in n],'k':1.},{'params':net.fc.parameters(),'k':4.}],lr=5e-4,weight_decay=.02)
        ema=copy.deepcopy(net).eval();IT=NS//BS;tot=IT*EP;it=0;t0=time.time()
        for ep in range(EP):
            L=0
            for _ in range(IT):
                B=[aug(draw()) for _ in range(BS)];x=torch.from_numpy(np.stack([b[0] for b in B])).permute(0,3,1,2).contiguous(memory_format=torch.channels_last).float()/255;y=torch.tensor([b[1] for b in B])
                lr=5e-4*min(1,(it+1)/IT)*(.02+.98*(1+math.cos(math.pi*it/tot))/2)
                for g in opt.param_groups:g['lr']=lr*g['k']
                with torch.autocast('cpu',torch.bfloat16):o,_=net(x);l=F.cross_entropy(o.float(),y,label_smoothing=.05)
                opt.zero_grad();l.backward();opt.step();it+=1;L+=l.item();d=.998*(1-math.exp(-it/200))
                with torch.no_grad():
                    for a,b in zip(ema.state_dict().values(),net.state_dict().values()):
                        if a.dtype.is_floating_point:a.mul_(d).add_(b,alpha=1-d)
        torch.save(ema.state_dict(),f'out/{TAG}_f{FO}.pt')
        ok=[[0,0] for _ in range(3)]
        for i in D:
            if i['fold']!=FO or (i['source']=='video' and i['num']%23) or not i['ann']:continue
            l,_=infer(ema,cv2.imread(P+i['orig']+'.jpg'),[a['box'] for a in i['ann']])
            for a,z in zip(i['ann'],l.argmax(1)):ok[a['cls']][0]+=z==a['cls'];ok[a['cls']][1]+=1
        print(TAG,FO,f'{time.time()-t0:.0f}s loss {L/IT:.3f}','recall by class',[f'{a}/{b}' for a,b in ok],flush=True)

"""Итоговая оценка: вложенный подбор параметров, парный бутстрэп по сценам, таблицы."""
from consensus import *
SC=np.array([i['scene'] for i in EVAL]);NUM=[i['num'] for i in EVAL];POS={n:k for k,n in enumerate(NUM)};FO=np.array([i['fold'] for i in EVAL])
_c={}
def flags(det,ev=EVAL):
    """флаги совпадений по правилам COCO: класс -> (кадр, оценка, TP[10 порогов]), число объектов"""
    key=tuple(i['num'] for i in ev)
    if key not in _c:_c[key]=coco(ev)
    c=_c[key];R=[]
    for i in ev:
        b,s=det[i['num']][:2]
        for k in range(len(b)):
            x=[float(b[k,0]),float(b[k,1]),float(b[k,2]-b[k,0]),float(b[k,3]-b[k,1])]
            for j in range(3):
                if s[k,j]>.001:R.append(dict(image_id=i['num'],category_id=j,bbox=x,score=float(s[k,j])))
    with contextlib.redirect_stdout(io.StringIO()):
        e=COCOeval(c,c.loadRes(R),'bbox');e.params.maxDets=[300];e.params.areaRng=[[0,1e10]];e.params.areaRngLbl=['all'];e.evaluate()
    out=[]
    for j in range(3):
        I,S,T,G=[],[],[],np.zeros(len(ev))
        for q in e.evalImgs:
            if q is None or q['category_id']!=j:continue
            p=[z for z,i in enumerate(ev) if 0] ;a=POS2[key][q['image_id']];G[a]=len(q['gtIds']);n=len(q['dtScores']);I+=[a]*n;S+=q['dtScores'];T.append((np.array(q['dtMatches'])>0).reshape(10,-1))
        o=np.argsort(-np.array(S),kind='mergesort');out.append((np.array(I)[o],np.array(S)[o],np.concatenate(T,1)[:,o],G))
    return out
POS2={}
def reg(ev):POS2[tuple(i['num'] for i in ev)]={i['num']:k for k,i in enumerate(ev)}
reg(EVAL)
RT=np.linspace(0,1,101)
def apw(fl,w=None,only50=False):
    r=[]
    for I,S,T,G in fl:
        ww=np.ones(len(G)) if w is None else w;wi=ww[I];P=(ww*G).sum();v=[]
        for t in range(1 if only50 else 10):
            tp=np.cumsum(T[t]*wi);fp=np.cumsum(~T[t]*wi);rc=tp/max(P,1e-9);pr=tp/np.maximum(tp+fp,1e-9);pr=np.maximum.accumulate(pr[::-1])[::-1]
            k=np.searchsorted(rc,RT-1e-12);v.append(np.append(pr,0)[np.minimum(k,len(pr))].mean() if P>0 else np.nan)
        r.append(v)
    return np.array(r)          # [класс, порог]
def counts(det,ev,thr):
    """матрица ошибок по кадрам и признак верного состава"""
    M=np.zeros((len(ev),4,4),int);X=np.zeros(len(ev))
    for z,i in enumerate(ev):
        t=thr[i['fold']] if isinstance(thr,dict) else thr
        _,e,_,C=macroF1(det,[i],t);M[z]=C;X[z]=e
    return M,X
def f1(M):
    C=M.sum(0) if M.ndim==3 else M;return np.array([2*C[j,j]/max(C[j].sum()+C[:,j].sum(),1) for j in range(3)])
def form(M):C=M.sum(0) if M.ndim==3 else M;return np.trace(C[:3,:3])/C[:3,:3].sum()
THR=[.2,.25,.3,.35,.4,.45,.5,.55,.6]
def pick_thr(det,ev):
    return max(THR,key=lambda t:f1(counts(det,ev,t)[0]).mean()+counts(det,ev,t)[1].mean())
def nested(H,stages=('al','mu'),verbose=False,al0=0.):
    """параметры для части f подбираются по остальным четырём частям"""
    det={};par={};thr={}
    for f in range(5):
        ev=[i for i in EVAL if i['fold']!=f];reg(ev);P=dict(al=al0,mu=0.,nu=0.,kap=5.)
        A50=lambda P:apw(flags({i['num']:method2(H[i['num']],**P) for i in ev},ev),only50=True).mean()
        if 'al' in stages:
            v=[(A50({**P,'al':a}),a) for a in(.4,.5,.6,.7,.8)];P['al']=max(v)[1]
        if 'mu' in stages:
            v=[(A50({**P,'mu':m,'kap':k}),m,k) for m in(.3,.5,.7,.9) for k in(5.,10.)];_,P['mu'],P['kap']=max(v)
        if 'nu' in stages:
            v=[]
            for nu in(0.,.5,1.,1.5,2.,2.5,3.):
                d={i['num']:method2(H[i['num']],**{**P,'nu':nu}) for i in ev};t=pick_thr(d,ev);M,X=counts(d,ev,t);v.append((f1(M).mean()+X.mean()+apw(flags(d,ev),only50=True).mean(),nu,t))
            _,P['nu'],t=max(v)
        else:t=pick_thr({i['num']:method2(H[i['num']],**P) for i in ev},ev)
        par[f]=P;thr[f]=t
        for i in EVAL:
            if i['fold']==f:det[i['num']]=method2(H[i['num']],**P)
    if verbose:print(par,thr)
    return det,par,thr
def base(tag):
    """детектор без дополнений. Для средней точности — все пары «рамка, форма» с подавлением по формам
    (обычный порядок оценки), для решений по объектам — форма с наибольшей оценкой."""
    dap,dec={},{}
    for f in range(5):
        for n,(b,s,_,_) in pickle.load(open(f'out/{tag}_f{f}.pkl','rb'))['out'].items():
            B=[np.zeros((0,4))];S=[np.zeros((0,3))]
            for j in range(3):
                q=np.where(s[:,j]>.005)[0]
                if len(q):
                    k=q[nms(b[q],s[q,j])] if '26' not in tag else q
                    B.append(b[k]);z=np.zeros((len(k),3));z[:,j]=s[k,j];S.append(z)
            dap[n]=(np.concatenate(B),np.concatenate(S))
            c=s.argmax(1);K=[]
            for j in range(3):
                q=np.where((c==j)&(s.max(1)>.01))[0]
                if len(q):K+=list(q[nms(b[q],s[q,j])] if '26' not in tag else q)
            K=np.array(sorted(K,key=lambda k:-s[k].max())[:300],int);z=np.zeros((len(K),3));z[np.arange(len(K)),c[K]]=s[K,c[K]];dec[n]=(b[K],z)
    thr={f:pick_thr(dec,[i for i in EVAL if i['fold']!=f]) for f in range(5)};return dec,thr,dap
def summ(det,thr,dap=None):
    fl=flags(dap or det);A=apw(fl);M,X=counts(det,EVAL,thr);return dict(fl=fl,A=A,M=M,X=X,ap50=A[:,0],ap=A.mean(1),f1=f1(M),form=form(M),exact=X.mean())
def pr(n,r):print(f"{n:26s} AP50 {r['ap50'].round(3)} {r['ap50'].mean():.4f} AP {r['ap'].mean():.4f} F1 {r['f1'].round(3)} {r['f1'].mean():.4f} form {r['form']:.4f} exact {r['exact']:.4f}",flush=True)
def boot(a,b,B=1000,seed=0):
    """парный бутстрэп по сценам: b относительно a, доли от базового"""
    u=np.unique(SC);rng=np.random.default_rng(seed);O=[]
    ix=[np.where(SC==g)[0] for g in u]
    for _ in range(B):
        k=np.bincount(rng.integers(0,len(u),len(u)),minlength=len(u));w=np.zeros(len(SC))
        for z,g in enumerate(ix):w[g]=k[z]
        r=[]
        for x in(a,b):
            A=apw(x['fl'],w);M=(x['M']*w[:,None,None]).sum(0);r.append([np.nanmean(A[:,0]),np.nanmean(A),f1(M).mean(),form(M),(x['X']*w).sum()/w.sum()])
        O.append(r)
    O=np.array(O);d=O[:,1]/O[:,0]-1;e=(1-O[:,1])/(1-O[:,0])-1
    return d,e

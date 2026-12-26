"""Подавление повторных рамок, слияние оценок и внутрикадровое согласование (формулы (3)–(5) статьи)."""
import numpy as np


def iou(a,b):
    l=np.maximum(a[:,None,:2],b[None,:,:2]);r=np.minimum(a[:,None,2:],b[None,:,2:]);w=np.clip(r-l,0,None).prod(2)
    return w/(np.prod(a[:,2:]-a[:,:2],1)[:,None]+np.prod(b[:,2:]-b[:,:2],1)[None]-w+1e-9)


def nms(b,s,t=.6):
    o=np.argsort(-s);k=[]
    M=iou(b,b)
    sup=np.zeros(len(b),bool)
    for i in o:
        if sup[i]:continue
        k.append(i);sup|=M[i]>t
    return np.array(k,int)


def sm(x):x=x-x.max(1,keepdims=True);e=np.exp(x);return e/e.sum(1,keepdims=True)


def lg(x):x=np.clip(x,1e-4,1-1e-4);return np.log(x/(1-x))


def sg(x):return 1/(1+np.exp(-x))


def method2(h,al=.7,mu=.5,kap=10.,sig=.5,w0=.5,pool='geo',temp=1.,nu=0.,u0=.5,nest=0.,tau=1.):
    """h = (рамки, оценки детектора, логиты распознавателя, признаки) -> рамки, оценки форм, уверенность.
    al, mu, kap, sig, w0 — это α, μ, κ, σ и S0 статьи; nu и nest в статье не используются (равны нулю)."""
    b,s,l,f=h
    if len(b)==0:return b,s,np.zeros(0)
    o=s.max(1);d=s/s.sum(1,keepdims=True);n=len(b)
    lp=(1-al)*np.log(d+1e-4)+al*np.log(sm(l*temp)+1e-4);p=sm(lp*tau);q=p
    if n>1 and (mu>0 or nu>0):
        A=np.log(np.maximum((b[:,2]-b[:,0])*(b[:,3]-b[:,1]),1));w=np.exp(kap*(f@f.T-1))*np.exp(-(A[:,None]-A[None])**2/(2*sig**2))
        ov=iou(b,b)>.3;w=w*o[None]**2;w[ov]=0;S=w.sum(1,keepdims=True)
        m=mu*S/(S+w0);wb=w/np.maximum(S,1e-9)
        if mu>0:
            q=sm((1-m)*np.log(p+1e-6)+m*(wb@np.log(p+1e-6))) if pool=='geo' else (1-m)*p+m*(wb@p)
        if nu>0:
            tot=(o**2).sum()-o**2;u=S[:,0]/np.maximum(tot,1e-6);c=np.minimum(tot/3,1);o=sg(lg(o)+nu*c*(u-u0))
    if nest>0 and n>1:
        lt=np.maximum(b[:,None,:2],b[None,:,:2]);rb=np.minimum(b[:,None,2:],b[None,:,2:]);I=np.clip(rb-lt,0,None).prod(2);ar=np.prod(b[:,2:]-b[:,:2],1);ins=I/ar[:,None]   # доля рамки i внутри j
        for i in range(n):
            j=(ins[i]>.8)&(ar>ar[i]*1.3)&(s.max(1)>s[i].max())
            if j.any():o[i]*=1-nest
    return b,o[:,None]*q,o

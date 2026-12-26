"""Чтение гипотез и матрица ошибок."""
import os
os.environ.setdefault('OMP_NUM_THREADS','1');os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
from ev import *
from core import *


def load(tag,fs):
    R={}
    for f in fs:R.update(pickle.load(open(f'out/{tag}_f{f}.pkl','rb')))
    return R


def macroF1(det,ev,thr=.4,ret=False):
    """сопоставление по IoU>=0.5 без учёта класса; матрица ошибок 4x4 (последняя — фон)"""
    C=np.zeros((4,4),int);exact=0;cnt=0;n=0
    for i in ev:
        b,s=det[i['num']][:2];o_=det[i['num']][2] if len(det[i['num']])>2 else s.max(1);k=o_>thr;b,s,o_=b[k],s[k],o_[k];c=s.argmax(1);g=np.array([a['box'] for a in i['ann']],float).reshape(-1,4);y=[a['cls'] for a in i['ann']];used=set();og=np.argsort(-o_) if len(s) else []
        M=iou(b,g) if len(b) and len(g) else np.zeros((len(b),len(g)))
        for a in og:
            r=[(M[a,j],j) for j in range(len(g)) if j not in used and M[a,j]>=.5]
            if r:j=max(r)[1];used.add(j);C[y[j],c[a]]+=1
            else:C[3,c[a]]+=1
        for j in range(len(g)):
            if j not in used:C[y[j],3]+=1
        if True:
            n+=1;exact+=all((np.array(y)==z).sum()==(c==z).sum() for z in range(3));cnt+=len(b)==len(g)
    F=[2*C[j,j]/max(C[j].sum()+C[:,j].sum(),1) for j in range(3)]
    return (np.array(F),exact/n,cnt/n,C)

"""Таблицы статьи и доверительные интервалы. Нужны файлы out/*.pkl, см. run.sh"""
import time,os,json;t0=time.time()
from evaluation import *
MAIN,BAL,NOBG,SEEDS=NAMES=('rec','recbal','recnobg',())
src=np.array([i['source'] for i in EVAL]);OUT={};B=int(os.environ.get('B',1000))
ok=lambda t:all(os.path.exists(f'out/{t}_f{f}.pkl') for f in range(5))
def add(n,r):
    OUT[n]=r;pr(n,r)
    for s in('photo','generated'):
        q=src==s;r[s]=dict(ap50=apw(r['fl'],q.astype(float))[:,0],f1=f1(r['M'][q]),form=form(r['M'][q]))
for tag in('y11','y26'):
    if not ok(tag+'m'):continue
    dec,th,dap=base(tag+'m');add(tag+' base',summ(dec,th,dap))
    if tag=='y11':pickle.dump((dec,th),open('det_base.pkl','wb'))
    if not ok(f'{tag}m_{MAIN}'):continue
    H=load(f'{tag}m_{MAIN}',range(5))
    if tag=='y11':d,p,th=nested(H,(),al0=1.);add('y11 rec only',summ(d,th))
    d,p,th=nested(H,('al',));add(tag+' fusion',summ(d,th))
    d,p,th=nested(H,('al','mu'));add(tag+' full',summ(d,th));OUT[tag+' par']=(p,th);print(p,th)
    if tag=='y11':pickle.dump((d,p,th),open('det_prop.pkl','wb'))
for n,v in(('bal',BAL),('nobg',NOBG),*((f'seed{k+1}',s) for k,s in enumerate(SEEDS))):
    if ok('y11m_'+v):H=load('y11m_'+v,range(5));d,p,th=nested(H,('al','mu'));add('y11 full '+n,summ(d,th))
C={}
for a,b in(('y11 base','y11 full'),('y11 base','y11 fusion'),('y11 fusion','y11 full'),('y26 base','y26 full'),('y26 fusion','y26 full'),('y11 full bal','y11 full'),('y11 full nobg','y11 full')):
    if a in OUT and b in OUT:
        x,e=boot(OUT[a],OUT[b],B);C[(a,b)]=(np.percentile(100*x,[2.5,97.5],axis=0),np.percentile(100*e[:,3],[2.5,50,97.5]),(x<=0).mean(0))
        A,D_=OUT[a],OUT[b];pt=[D_['ap50'].mean()/A['ap50'].mean()-1,D_['ap'].mean()/A['ap'].mean()-1,D_['f1'].mean()/A['f1'].mean()-1,D_['form']/A['form']-1,D_['exact']/A['exact']-1]
        print(a,'->',b,'%',np.round(100*np.array(pt),1).tolist(),'CI',C[(a,b)][0].round(1).tolist(),'form err',round(100*((1-D_['form'])/(1-A['form'])-1),1),C[(a,b)][1].round(1),'P<=0',C[(a,b)][2].round(3))
OUT['ci']=C;pickle.dump(OUT,open('tables.pkl','wb'))
for n in('y11 base','y11 fusion','y11 full','y26 base','y26 full'):
    if n in OUT:print(n,{s:(OUT[n][s]['ap50'].round(3).tolist(),round(float(OUT[n][s]['form']),4)) for s in('photo','generated')});print(OUT[n]['M'].sum(0).tolist())
print(round(time.time()-t0),'s')

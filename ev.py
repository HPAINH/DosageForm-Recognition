import pickle,numpy as np,io,contextlib
from core import iou,nms
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
D=pickle.load(open('data.pkl','rb'));BY={i['num']:i for i in D}
EVAL=[i for i in D if not(i['source']=='video' and i['num']%23!=0)]
def coco(ev,cls=True):
    g=dict(images=[],annotations=[],categories=[dict(id=c) for c in((0,1,2) if cls else (0,))]);q=1
    for i in ev:
        g['images'].append(dict(id=i['num'],width=i['w'],height=i['h']))
        for a in i['ann']:
            b=a['box'];g['annotations'].append(dict(id=q,image_id=i['num'],category_id=a['cls'] if cls else 0,bbox=[b[0],b[1],b[2]-b[0],b[3]-b[1]],area=(b[2]-b[0])*(b[3]-b[1]),iscrowd=0));q+=1
    with contextlib.redirect_stdout(io.StringIO()):
        c=COCO();c.dataset=g;c.createIndex()
    return c
def ap(det,ev=EVAL,cls=True,full=False):
    """det: num -> (boxes, scores[N,3]) ; класс — все три оценки"""
    c=coco(ev,cls);R=[]
    for i in ev:
        b,s=det[i['num']][:2]
        for k in range(len(b)):
            x=[float(b[k,0]),float(b[k,1]),float(b[k,2]-b[k,0]),float(b[k,3]-b[k,1])]
            if cls:
                for j in range(3):
                    if s[k,j]>.001:R.append(dict(image_id=i['num'],category_id=j,bbox=x,score=float(s[k,j])))
            else:R.append(dict(image_id=i['num'],category_id=0,bbox=x,score=float(s[k].max())))
    with contextlib.redirect_stdout(io.StringIO()):
        e=COCOeval(c,c.loadRes(R),'bbox');e.params.maxDets=[1,10,300];e.evaluate();e.accumulate()
    p=e.eval['precision'];n=3 if cls else 1  # T,R,K,A,M
    a50=np.array([p[0,:,k,0,2].mean() for k in range(n)]);a=np.array([p[:,:,k,0,2].mean() for k in range(n)])
    return (a50,a,e) if full else (a50,a)

import sys;sys.path.insert(0,'.')
from ann import *
FIX=pickle.load(open('fix.pkl','rb'))
imgs=[];tot=0
for a,b in IDX:
    num=int(a[:4]);n=b.split('/')[-1];im=cv2.imread(f'{R}/images/{b}.jpg');h,w=im.shape[:2]
    S=pickle.load(open(f'sam/{n}.pkl','rb'));K=list(range(len(S)))
    if num==170: S.append(dict(box=None,rle=None));K.append(1)
    an=[]
    for k in K:
        if num in DROP and k in DROP[num]: continue
        m=mu.decode(FIX[(num,k)]) if (num,k) in FIX else clean(mu.decode(S[k]['rle']))
        m=np.ascontiguousarray(m)
        cs=[c for c in cv2.findContours(m,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)[0] if len(c)>=3]
        c=max(cs,key=cv2.contourArea);p=cv2.approxPolyDP(c,max(0.4,0.004*cv2.arcLength(c,True)),True)[:,0,:]
        ys,xs=np.where(m)
        an.append(dict(k=k,cls=cls(num,k),box=[int(xs.min()),int(ys.min()),int(xs.max())+1,int(ys.max())+1],area=int(m.sum()),
                       poly=p.tolist(),rle=mu.encode(np.asfortranarray(m)),src_box=None if S[k]['box'] is None else [round(float(v),2) for v in S[k]['box']],low=num in LOW))
    imgs.append(dict(num=num,name=a,orig=b,split=a[5:],w=w,h=h,source=src(b),group=group(num,b),ann=an));tot+=len(an)
pickle.dump(imgs,open('data.pkl','wb'))
import collections
print(len(imgs),tot,collections.Counter(x['cls'] for i in imgs for x in i['ann']))
def iou(a,b):
    x=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    return x/((a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-x)
U=[(iou(x['box'],x['src_box']),(x['src_box'][2]-x['src_box'][0])*(x['src_box'][3]-x['src_box'][1])/((x['box'][2]-x['box'][0])*(x['box'][3]-x['box'][1]))) for i in imgs for x in i['ann'] if x['src_box']]
U=np.array(U);print('IoU median',np.median(U[:,0]),'mean',U[:,0].mean(),'share<.9',(U[:,0]<.9).mean(),'area ratio median',np.median(U[:,1]),'share larger',(U[:,1]>1).mean())
pv=[len(x['poly']) for i in imgs for x in i['ann']];print('poly verts',np.percentile(pv,[5,50,95]))
# точность полигона
q=[]
for i in imgs[::7]:
    for x in i['ann'][:5]:
        v=np.zeros((i['h'],i['w']),np.uint8);cv2.fillPoly(v,[np.array(x['poly'],np.int32)],1);m=mu.decode(x['rle']);q.append((v&m).sum()/(v|m).sum())
print('poly/mask IoU',np.mean(q),np.min(q))

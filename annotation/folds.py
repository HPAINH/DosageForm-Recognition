import pickle,numpy as np,collections
D=pickle.load(open('data.pkl','rb'));F=np.load('emb.npy');N=[i['num'] for i in D];ix={n:k for k,n in enumerate(N)}
MAN=[[131,158,172,178,184,188,190,211,216,237,238,243,246,249,254,292],[193,214,231,416,422,446,462,466,468],[201,226,405,417,445,461,473],[137,168,208],[147,290],
[117,165,169,218,229,233,235,291,460],[116,119,129,132,135,151,221,289,299,301,400,418,467],[156,176,207,273,265,295],[408,434,447,455],[419,444,456],[423,448,464],[396,436],
[130,230,244,261,284,288,294],[125,126,170],[136,232],[177,187],[140,398],[430,469],[139,253,285],[276,287],[205,227,247],[272,280],[200,293,271,179],[411,186]]
p=list(range(len(D)))
def f(x):
    while p[x]!=x:p[x]=p[p[x]];x=p[x]
    return x
def u(a,b):p[f(a)]=f(b)
for g in MAN:
    for a in g[1:]:u(ix[g[0]],ix[a])
S=F@F.T
ph=[k for k,i in enumerate(D) if i['source'] in('photo','background')]
for x,a in enumerate(ph):
    for b in ph[x+1:]:
        if S[a,b]>=.80:u(a,b)
g0={}
for k,i in enumerate(D):
    if i['source'] in('video','generated'):
        if i['group'] in g0:u(g0[i['group']],k)
        else:g0[i['group']]=k
G=np.array([f(k) for k in range(len(D))]);ug=np.unique(G);print('сцен',len(ug),'из них',collections.Counter(D[g]['source'] for g in ug))
# признаки для балансировки: число кадров каждого источника и кадров с каждой формой
def row(k):
    i=D[k];c={x['cls'] for x in i['ann']};s=i['source']
    if s=='video': return [0]*8
    return [s=='photo',s=='generated',s=='background',1 in c and s=='photo',2 in c and s=='photo',1 in c and s=='generated',2 in c and s=='generated',len(i['ann'])/20]
X=np.array([row(k) for k in range(len(D))],float);GX=np.stack([X[G==g].sum(0) for g in ug]);T=GX.sum(0)/5
W=np.array([1,1,.5,2.5,2,1.5,1.5,.7])/np.maximum(T,1)
rng=np.random.default_rng(0);best=(9e9,None)
order=np.argsort(-(GX*W).sum(1))
for t in range(4000):
    o=order.copy();j=rng.integers(0,len(o)-6);o=o[np.argsort(np.arange(len(o))+rng.normal(0,4,len(o)))]
    L=np.zeros((5,8));A=np.zeros(len(ug),int)
    for q in o:
        c=[(((L+np.eye(5)[z][:,None]*GX[q]-T)*W)**2).sum() for z in range(5)];z=int(np.argmin(c));A[q]=z;L[z]+=GX[q]
    s=(((L-T)*W)**2).sum()
    if s<best[0]:best=(s,A.copy(),L.copy())
A=best[1];fold=np.array([A[np.where(ug==g)[0][0]] for g in G])
vg=[k for k in range(len(D)) if D[k]['source']=='video']
print(best[0]);print(best[2].round(1));print('video fold',fold[vg[0]],np.bincount(fold))
for k,i in enumerate(D): i['scene']=int(np.where(ug==G[k])[0][0]);i['fold']=int(fold[k])
pickle.dump(D,open('data.pkl','wb'))
for z in range(5): print(z,collections.Counter(x['cls'] for i in D if i['fold']==z and i['source']!='video' for x in i['ann']))

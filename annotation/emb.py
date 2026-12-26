import pickle,cv2,numpy as np,torch
from ultralytics import YOLO
D=pickle.load(open('data.pkl','rb'))
m=YOLO('w/yolo11n-cls.pt').model.eval();feat=[]
m.model[-1].drop.register_forward_hook(lambda a,i,o:feat.append(o))
R='medical-pills/images/'
X=[]
for i in D:
    im=cv2.cvtColor(cv2.imread(R+i['orig']+'.jpg'),cv2.COLOR_BGR2RGB);X.append(cv2.resize(im,(224,224),interpolation=cv2.INTER_AREA))
X=torch.from_numpy(np.stack(X)).permute(0,3,1,2).float()/255
with torch.inference_mode():
    for k in range(0,len(X),32): m(X[k:k+32])
F=torch.cat(feat).flatten(1);F=(F/F.norm(dim=1,keepdim=True)).numpy();np.save('emb.npy',F)
S=F@F.T
ph=[k for k,i in enumerate(D) if i['source']=='photo']
P=[(S[a,b],D[a]['num'],D[b]['num']) for x,a in enumerate(ph) for b in ph[x+1:]]
P.sort(reverse=True);print([(round(float(s),2),a,b) for s,a,b in P[:110]])
v=[k for k,i in enumerate(D) if i['source']=='video'];print('video min sim',S[np.ix_(v,v)].min())

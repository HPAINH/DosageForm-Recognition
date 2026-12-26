import pickle,json,os,shutil,csv,hashlib,collections,sys
from classes import DROP,LOW
D=pickle.load(open('data.pkl','rb'));O='PillForm-507';shutil.rmtree(O,ignore_errors=True)
NAMES=['tablet','hard_capsule','soft_capsule'];S='renamed/'
for d in('images/train','images/val','labels/train','labels/val','labels_box/train','labels_box/val','annotations'):os.makedirs(f'{O}/{d}')
coco={s:dict(info=dict(description='PillForm-507: instance masks and dosage form labels for Ultralytics Medical Pills',version='1.0',year=2026,url='https://docs.ultralytics.com/datasets/detect/medical-pills/'),
  licenses=[dict(id=1,name='AGPL-3.0 (annotations); images keep their individual licenses',url='https://www.gnu.org/licenses/agpl-3.0.html')],
  images=[],annotations=[],categories=[dict(id=k+1,name=n,supercategory='pill') for k,n in enumerate(NAMES)]) for s in('train','val')}
q=1;M=[]
for i in D:
    s=i['split'];f=i['name']+'.jpg';shutil.copyfile(S+f,f'{O}/images/{s}/{f}');W,H=i['w'],i['h'];seg=[];bx=[]
    coco[s]['images'].append(dict(id=i['num'],file_name=f'{s}/{f}',width=W,height=H,license=1,original_name=i['orig'].split('/')[-1]+'.jpg',source=i['source'],scene_id=i['scene'],fold=i['fold']))
    for a in i['ann']:
        x0,y0,x1,y1=a['box'];p=a['poly'];c=a['cls']
        seg.append(f'{c} '+' '.join(f'{min(max(x/W,0),1):.6f} {min(max(y/H,0),1):.6f}' for x,y in p))
        bx.append(f'{c} {(x0+x1)/2/W:.6f} {(y0+y1)/2/H:.6f} {(x1-x0)/W:.6f} {(y1-y0)/H:.6f}')
        coco[s]['annotations'].append(dict(id=q,image_id=i['num'],category_id=c+1,bbox=[x0,y0,x1-x0,y1-y0],area=a['area'],segmentation=[[v for pt in p for v in pt]],iscrowd=0,form_uncertain=bool(a['low']),
            source_bbox=None if a['src_box'] is None else [round(a['src_box'][0],2),round(a['src_box'][1],2),round(a['src_box'][2]-a['src_box'][0],2),round(a['src_box'][3]-a['src_box'][1],2)]));q+=1
    n=i['name'];open(f'{O}/labels/{s}/{n}.txt','w').write('\n'.join(seg)+('\n' if seg else ''));open(f'{O}/labels_box/{s}/{n}.txt','w').write('\n'.join(bx)+('\n' if bx else ''))
    c=collections.Counter(a['cls'] for a in i['ann'])
    M.append([f,s,i['orig'].split('/')[-1]+'.jpg',i['source'],i['scene'],i['fold'],W,H,len(i['ann']),c[0],c[1],c[2],int(i['num'] in LOW),hashlib.sha256(open(S+f,'rb').read()).hexdigest()])
for s in coco:json.dump(coco[s],open(f'{O}/annotations/instances_{s}.json','w'),ensure_ascii=False)
w=csv.writer(open(f'{O}/metadata.csv','w',newline=''));w.writerow('file split original_name source scene_id fold width height n_objects n_tablet n_hard_capsule n_soft_capsule form_uncertain sha256'.split());w.writerows(M)
w=csv.writer(open(f'{O}/corrections.csv','w',newline=''));w.writerow(['file','action','source_object_index','reason'])
nm={i['num']:i['name'] for i in D}
tr={'пустая ячейка':'empty blister cell','рисунок на упаковке':'pill printed on the package'}
for n,v in sorted(DROP.items()):
    for k,r in v.items():w.writerow([nm[n]+'.jpg','removed',k,tr[r]])
w.writerow([nm[170]+'.jpg','added','','second tablet partly hidden behind the first one']);w.writerow([nm[120]+'.jpg','box_extended',0,'source box cut the lower part of the tablet'])
open(f'{O}/data.yaml','w').write('# PillForm-507. labels/ holds polygons: suitable for both detection and segmentation in Ultralytics\npath: PillForm-507\ntrain: images/train\nval: images/val\nnames:\n  0: tablet\n  1: hard_capsule\n  2: soft_capsule\n')
shutil.copyfile('medical-pills/LICENSE.txt',f'{O}/LICENSE.txt')
print(q-1,{s:(len(v['images']),len(v['annotations'])) for s,v in coco.items()})

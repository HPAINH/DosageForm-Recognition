"""Чтение набора PillForm-507 в рабочий файл data.pkl.  python prepare.py [путь к PillForm-507]"""
import csv, json, os, pickle, sys
import cv2, numpy as np
from pycocotools import mask as mu
ROOT = sys.argv[1] if len(sys.argv) > 1 else os.environ.get('PILL_DATA', '../PillForm-507')
meta = {r['file']: r for r in csv.DictReader(open(f'{ROOT}/metadata.csv', encoding='utf-8'))}
D = []
for split in ('train', 'val'):
    C = json.load(open(f'{ROOT}/annotations/instances_{split}.json', encoding='utf-8'))
    by = {}
    for a in C['annotations']:
        by.setdefault(a['image_id'], []).append(a)
    for i in C['images']:
        name = os.path.basename(i['file_name'])[:-4]; m = meta[name + '.jpg']; ann = []
        for a in by.get(i['id'], []):
            p = np.array(a['segmentation'][0], np.int32).reshape(-1, 2); v = np.zeros((i['height'], i['width']), np.uint8)
            cv2.fillPoly(v, [p], 1); x, y, w, h = a['bbox']
            ann.append(dict(cls=a['category_id'] - 1, box=[x, y, x + w, y + h], area=a['area'], poly=p.tolist(), rle=mu.encode(np.asfortranarray(v))))
        D.append(dict(num=i['id'], name=name, orig=f'{split}/{name}', split=split, w=i['width'], h=i['height'],
                      source=m['source'], scene=int(m['scene_id']), fold=int(m['fold']), ann=ann))
D.sort(key=lambda i: i['num'])
pickle.dump(D, open('data.pkl', 'wb'))
print(len(D), 'изображений,', sum(len(i['ann']) for i in D), 'объектов')

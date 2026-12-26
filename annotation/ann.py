"""Сборка расширенной разметки: рамка исходного набора + маска + класс лекарственной формы."""
import os,pickle,json,cv2,numpy as np
from pycocotools import mask as mu
from classes import *
R='medical-pills'
IDX=[l.split() for l in open('index.tsv')]
def src(b): return 'video' if 'Frame' in b else 'generated' if '/g' in b else 'background' if 'coco' in b else 'photo'
def group(num,b):
    s=src(b);n=b.split('/')[-1]
    return 'video' if s=='video' else n.rsplit('_',1)[0] if s=='generated' else n
def clean(m):
    """оставить крупнейшую связную область и залить отверстия"""
    m=(m>0).astype(np.uint8)
    k,l,s,_=cv2.connectedComponentsWithStats(m)
    if k<2: return m
    j=1+np.argmax(s[1:,4]);m=(l==j).astype(np.uint8)
    c,_=cv2.findContours(m,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE);o=np.zeros_like(m);cv2.drawContours(o,c,-1,1,-1);return o

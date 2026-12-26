#!/usr/bin/env bash
# Полное воспроизведение опытов статьи (около 3 часов на двух ядрах процессора)
set -e
mkdir -p w out
R=https://github.com/ultralytics/assets/releases/download
[ -f w/yolo11n.pt ]     || curl -L -o w/yolo11n.pt     $R/v8.3.0/yolo11n.pt
[ -f w/yolo11n-cls.pt ] || curl -L -o w/yolo11n-cls.pt $R/v8.3.0/yolo11n-cls.pt
[ -f w/yolo26n.pt ]     || curl -L -o w/yolo26n.pt     $R/v8.4.0/yolo26n.pt
python prepare.py "${PILL_DATA:-../PillForm-507}"
for f in 0 1 2 3 4; do python train_det.py yolo11n.pt $f scene y11; done
for f in 0 1 2 3 4; do python train_det.py yolo26n.pt $f scene y26; done
python infer_ms.py y11 yolo11n.pt    # вывод в двух масштабах
python infer_ms.py y26 yolo26n.pt
export EP=20 NS=4800
python train_rec.py rec      0 1          # основной вариант
python train_rec.py recbal   1 1          # уравновешенная выборка
python train_rec.py recnobg  0 0          # без замены фона
unset EP NS
for r in rec recbal recnobg; do python feats.py y11m $r 0,1,2,3,4; done
python feats.py y26m rec 0,1,2,3,4
python tables.py

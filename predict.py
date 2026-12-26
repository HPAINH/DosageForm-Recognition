"""Поиск таблеток и капсул на снимке.  python predict.py фото.jpg [порог уверенности]"""
import math, os, sys
import cv2, numpy as np, torch
from ultralytics.nn.tasks import DetectionModel
from core import method2, nms
from recognizer import Net, infer

HERE = os.path.dirname(os.path.abspath(__file__))
NAMES = ['таблетка', 'твёрдая капсула', 'мягкая капсула']
EN = ['tablet', 'hard capsule', 'soft capsule']
COLOR = [(178, 114, 0), (0, 94, 213), (115, 158, 0)]          # BGR
PAR = dict(al=0.8, mu=0.9, kap=10.0)                         # значения, выбранные при перекрёстной проверке


def load():
    det = DetectionModel('yolo11n.yaml', nc=80, verbose=False)
    head = det.model[-1]                                     # ширина слоёв как у исходных весов, на выходе три класса
    for branch in head.cv3:
        branch[-1] = torch.nn.Conv2d(branch[-1].in_channels, 3, 1)
    head.nc, head.no = 3, 3 + 4 * head.reg_max
    det.load_state_dict(torch.load(f'{HERE}/weights/detector.pt', weights_only=True)['model'])
    rec = Net(); rec.load_state_dict(torch.load(f'{HERE}/weights/recognizer.pt', weights_only=True))
    return det.float().eval(), rec.float().eval()


@torch.inference_mode()
def hypotheses(im, det, size):
    h, w = im.shape[:2]; s = size / max(h, w); nh, nw = round(h * s), round(w * s)
    x = np.full((math.ceil(nh / 32) * 32, math.ceil(nw / 32) * 32, 3), 114, np.uint8)
    x[:nh, :nw] = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_LINEAR if s <= 1 else cv2.INTER_CUBIC)
    y = det(torch.from_numpy(x[..., ::-1].copy()).permute(2, 0, 1)[None].float() / 255)[0][0].T.numpy()
    y = y[y[:, 4:].max(1) > 0.02]
    return np.c_[y[:, 0] - y[:, 2] / 2, y[:, 1] - y[:, 3] / 2, y[:, 0] + y[:, 2] / 2, y[:, 1] + y[:, 3] / 2] / s, y[:, 4:]


def predict(im, det, rec, thr=0.6):
    h, w = im.shape[:2]
    b, c = hypotheses(im, det, 640)                          # все объекты
    b2, c2 = hypotheses(im, det, 320)                        # только крупные
    k = np.maximum(b2[:, 2] - b2[:, 0], b2[:, 3] - b2[:, 1]) > 0.2 * max(h, w)
    q = c.max(1) > 0.3
    if q.any() and k.any():                                  # крупная рамка с несколькими объектами внутри — не препарат
        g = b[q][nms(b[q], c[q].max(1))]
        lt = np.maximum(g[:, None, :2], b2[None, :, :2]); rb = np.minimum(g[:, None, 2:], b2[None, :, 2:])
        inside = np.clip(rb - lt, 0, None).prod(2) / np.prod(g[:, 2:] - g[:, :2], 1)[:, None]
        k &= (inside > 0.8).sum(0) < 2
    b, c = np.r_[b, b2[k]], np.r_[c, c2[k]]
    k = nms(b, c.max(1))[:150]; b, c = b[k], c[k]
    b[:, [0, 2]] = b[:, [0, 2]].clip(0, w); b[:, [1, 3]] = b[:, [1, 3]].clip(0, h)
    k = ((b[:, 2:] - b[:, :2]) > 2).all(1); b, c = b[k], c[k]
    l, f = infer(rec, im, b); f = f / np.maximum(np.linalg.norm(f, axis=1, keepdims=True), 1e-6)
    b, q, o = method2((b, c, l, f), **PAR)
    k = o > thr
    return b[k], q[k].argmax(1), o[k]


if __name__ == '__main__':
    path = sys.argv[1]; im = cv2.imread(path)
    if im is None:
        sys.exit(f'Не удалось прочитать {path}')
    b, c, o = predict(im, *load(), thr=float(sys.argv[2]) if len(sys.argv) > 2 else 0.6)
    t = max(2, round(max(im.shape) / 400))
    for q, k, p in zip(b.round().astype(int).tolist(), c, o):
        cv2.rectangle(im, tuple(q[:2]), tuple(q[2:]), COLOR[k], t, cv2.LINE_AA)
        cv2.putText(im, f'{EN[k]} {p:.2f}', (q[0], max(12, q[1] - 4)), 0, 0.22 * t, COLOR[k], max(1, t // 2), cv2.LINE_AA)
    out = os.path.splitext(path)[0] + '_pred.jpg'; cv2.imwrite(out, im)
    print('найдено объектов:', len(c)); [print(f'  {n}: {(c == k).sum()}') for k, n in enumerate(NAMES)]; print('снимок с рамками:', out)

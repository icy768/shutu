"""把指定图的真值框和预测框画在一起，看错在哪。

python tools/vis_hard.py --weights <best.pt> --imgsz 2048 --conf 0.55 --out outputs/vis/hard \
    PipeHBB00000828 RebarHBB00000629 ...

颜色：绿 = 预测与真值匹配（IoU ≥ 0.5）；黄 = 漏检的真值；红 = 多出来的预测（没有匹配的真值）。
图片取 data/yolo_r2048（长边 2048），左上角写真值数 / 预测数 / 漏检 / 多检。
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import custom_modules  # noqa: E402,F401
from ultralytics.utils.metrics import box_iou

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "yolo_r2048"


def find(stem):
    for p in (DATA / "images").rglob(stem + ".jpg"):
        return p
    raise SystemExit(f"找不到 {stem}")


def greedy_match(iou, thr=0.5):
    """按 IoU 从大到小一对一匹配，返回 (匹配到的真值下标集合, 匹配到的预测下标集合)。"""
    g, p = set(), set()
    if iou.size == 0:
        return g, p
    for k in np.argsort(-iou, axis=None):
        i, j = np.unravel_index(k, iou.shape)
        if iou[i, j] < thr:
            break
        if i not in g and j not in p:
            g.add(i), p.add(j)
    return g, p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stems", nargs="+")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--imgsz", type=int, default=2048)
    ap.add_argument("--conf", type=float, required=True)
    ap.add_argument("--out", default=str(ROOT / "outputs" / "vis" / "hard"))
    ap.add_argument("--data-root", default=None, help="换数据集，如 data/rebardsc（结构同 MACO：images/<材料>/、labels/<材料>/）")
    a = ap.parse_args()
    if a.data_root:
        global DATA
        DATA = Path(a.data_root).resolve()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    model = YOLO(a.weights)
    for stem in a.stems:
        p = find(stem)
        im = cv2.imread(str(p))
        h, w = im.shape[:2]
        lab = np.loadtxt(str(p).replace("\\images\\", "\\labels\\").replace("/images/", "/labels/")[:-4] + ".txt",
                         ndmin=2)
        gb = np.stack([(lab[:, 1] - lab[:, 3] / 2) * w, (lab[:, 2] - lab[:, 4] / 2) * h,
                       (lab[:, 1] + lab[:, 3] / 2) * w, (lab[:, 2] + lab[:, 4] / 2) * h], 1) if len(lab) else np.zeros((0, 4))
        r = model.predict(str(p), imgsz=a.imgsz, conf=a.conf, iou=0.7, max_det=5000, verbose=False)[0]
        pb = r.boxes.xyxy.cpu().numpy()
        iou = box_iou(torch.as_tensor(gb, dtype=torch.float32), torch.as_tensor(pb, dtype=torch.float32)).numpy() \
            if len(gb) and len(pb) else np.zeros((len(gb), len(pb)))
        mg, mp = greedy_match(iou)
        t = max(2, round(max(h, w) / 800))
        for j, b in enumerate(pb):
            if j in mp:
                cv2.rectangle(im, tuple(map(int, b[:2])), tuple(map(int, b[2:])), (0, 200, 0), t)
        for j, b in enumerate(pb):
            if j not in mp:
                cv2.rectangle(im, tuple(map(int, b[:2])), tuple(map(int, b[2:])), (0, 0, 255), t + 1)
        for i, b in enumerate(gb):
            if i not in mg:
                cv2.rectangle(im, tuple(map(int, b[:2])), tuple(map(int, b[2:])), (0, 220, 255), t + 1)
        txt = f"{stem}  GT {len(gb)}  pred {len(pb)}  missed {len(gb) - len(mg)}  extra {len(pb) - len(mp)}"
        s = max(h, w) / 1400
        cv2.rectangle(im, (0, 0), (int(len(txt) * 19 * s), int(48 * s)), (0, 0, 0), -1)
        cv2.putText(im, txt, (int(8 * s), int(34 * s)), cv2.FONT_HERSHEY_SIMPLEX, 1.0 * s, (255, 255, 255), max(1, int(2 * s)))
        dst = out / f"{stem}.jpg"
        cv2.imwrite(str(dst), im, [cv2.IMWRITE_JPEG_QUALITY, 90])
        print(f"{txt} -> {dst}")


if __name__ == "__main__":
    main()

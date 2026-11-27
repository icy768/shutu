"""传统图像处理计数基线（课程对比实验）。

  hough    : 灰度 -> CLAHE -> 中值滤波 -> HoughCircles，圆的个数即计数（钢筋、圆钢管）
  watershed: 灰度 -> CLAHE -> Otsu 二值化 -> 开运算 -> 距离变换 -> 局部极大值作标记 -> 分水岭，
             区域个数即计数（方钢管；也可用于圆形材料作对照）

参数（半径范围按图像长边的比例给出，避免依赖单图真值）在验证集上网格搜索，选 MAE 最小的一组，
再在测试集上报告，与深度模型的阈值选择协议一致。

python src/traditional.py --material rebar --method hough
python src/traditional.py --material square_tube --method watershed
"""
import argparse
import itertools
import json
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
YOLO = ROOT / "data" / "yolo"
WORK_SIDE = 1024  # 统一缩放到长边 1024 处理

GRIDS = {
    "hough": {
        "r_min": [0.008, 0.012, 0.018],      # 最小半径 / 长边
        "r_max": [0.03, 0.05, 0.08],         # 最大半径 / 长边
        "min_dist": [1.6, 2.0],              # 圆心最小距离 / 最小半径
        "param1": [80, 120],                 # Canny 高阈值
        "param2": [24, 32, 40, 50, 60],      # 累加器阈值，越小圆越多
    },
    "watershed": {
        "peak_rel": [0.3, 0.45, 0.6],        # 距离变换峰值阈值（相对最大值）
        "min_size": [0.008, 0.015, 0.025],   # 局部极大值邻域半径 / 长边
        "invert": [0, 1],                    # 端面比背景暗时取反
    },
}


def read_list(p):
    return [l.strip() for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]


def gt_count(img):
    lp = Path(str(img).replace("/images/", "/labels/")).with_suffix(".txt")
    return sum(1 for l in lp.read_text().splitlines() if l.strip())


def load_gray(img):
    im = cv2.imdecode(np.fromfile(img, np.uint8), cv2.IMREAD_GRAYSCALE)
    s = WORK_SIDE / max(im.shape)
    im = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    im = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(im)
    return im


def hough(gray, p, return_shapes=False):
    g = cv2.medianBlur(gray, 5)
    L = max(gray.shape)
    rmin, rmax = max(3, int(p["r_min"] * L)), int(p["r_max"] * L)
    if rmax <= rmin:
        return (0, []) if return_shapes else 0
    c = cv2.HoughCircles(g, cv2.HOUGH_GRADIENT, dp=1.2, minDist=p["min_dist"] * rmin, param1=p["param1"],
                         param2=p["param2"], minRadius=rmin, maxRadius=rmax)
    n = 0 if c is None else c.shape[1]
    if return_shapes:
        return n, [] if c is None else c[0].tolist()
    return n


def watershed(gray, p, return_shapes=False):
    g = cv2.GaussianBlur(gray, (5, 5), 0)
    if p["invert"]:
        g = 255 - g
    _, bw = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8), iterations=2)
    dist = cv2.distanceTransform(bw, cv2.DIST_L2, 5)
    k = max(3, int(p["min_size"] * max(gray.shape)) | 1)
    dil = cv2.dilate(dist, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    peaks = ((dist == dil) & (dist > p["peak_rel"] * dist.max())).astype(np.uint8)
    n, markers = cv2.connectedComponents(peaks)
    if return_shapes:
        markers = markers + 1
        markers[(bw == 0)] = 0
        markers = cv2.watershed(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), markers.astype(np.int32))
        return n - 1, markers
    return n - 1


METHODS = {"hough": hough, "watershed": watershed}


def eval_params(args):
    method, p, imgs = args
    f = METHODS[method]
    return [f(load_gray(i), p) for i in imgs]


def metrics(pred, gt):
    pred, gt = np.asarray(pred, float), np.asarray(gt, float)
    e = pred - gt
    rel = np.abs(e) / np.maximum(gt, 1)
    return {"n": len(gt), "MAE": float(np.mean(np.abs(e))), "RMSE": float(np.sqrt(np.mean(e ** 2))),
            "rel_err": float(np.mean(rel)), "within_2pct": float(np.mean(rel <= 0.02)), "bias": float(np.mean(e))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--material", required=True, choices=["rebar", "steel_pipe", "square_tube"])
    ap.add_argument("--method", required=True, choices=list(METHODS))
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()

    lists = YOLO / "lists"
    val = read_list(lists / f"{a.material}_val.txt")
    test = read_list(lists / f"{a.material}_test.txt")
    vgt = [gt_count(i) for i in val]
    tgt = [gt_count(i) for i in test]

    grid = GRIDS[a.method]
    combos = [dict(zip(grid, v)) for v in itertools.product(*grid.values())]
    print(f"{a.material}/{a.method}: grid {len(combos)} combos on {len(val)} val images")
    with Pool(a.workers) as pool:
        preds = pool.map(eval_params, [(a.method, p, val) for p in combos])
    maes = [np.mean(np.abs(np.array(pr) - vgt)) for pr in preds]
    best = combos[int(np.argmin(maes))]
    print("best params on val:", best, "val MAE", round(min(maes), 2))

    import time
    t0 = time.perf_counter()
    tpred = eval_params((a.method, best, test))
    fps = len(test) / (time.perf_counter() - t0)
    out = {"material": a.material, "method": a.method, "params": best,
           "val": metrics(preds[int(np.argmin(maes))], vgt), "test": metrics(tpred, tgt), "fps": fps,
           "per_image": [{"img": i, "gt": g, "pred": p} for i, g, p in zip(test, tgt, tpred)]}
    dst = ROOT / "outputs" / "eval" / f"trad_{a.material}_{a.method}.json"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "per_image"}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()

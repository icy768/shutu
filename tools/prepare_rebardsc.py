"""RebarDSC（IJCAI 2021，2,125 张钢筋图）转成和 MACO 一样的目录结构，只用于跨数据集评测（不训练）。

python tools/prepare_rebardsc.py --raw data/rebardsc_raw --out data/rebardsc

原始数据（解压 RebarDSC.zip）：images/*.jpg；annotations/100_percent_train.csv 与 test.csv，
每行 `文件名,x1 y1 x2 y2`（像素坐标）。两份合计 350,348 个框，与论文一致。
- 所有图 EXIF 方向都是 1 或未设置，框都落在原始像素尺寸内（rebar_1864 有几个框超出下边 ≤ 6 px，裁到图内）。
- 长边 > 2048 的缩到 2048（与 MACO 评测用的 2048 版相同：INTER_AREA，JPEG 质量 95）；标注是归一化坐标，不受缩放影响。
- 输出 images/rebar/、labels/rebar/（类别 0 = rebar），lists/rebardsc_all.txt 与 rebardsc_test.txt（原论文测试集）。
- 再写两个评测配置：
  configs/r2048/rebardsc.yaml       val = MACO 钢筋验证集（阈值在 MACO 上选），test = RebarDSC 全部
  configs/r2048/rebardsc_self.yaml  val = test = RebarDSC 全部（在 RebarDSC 自身选阈值：参考上限，不是泛化结果）
"""
import argparse
import csv
import collections
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
NAMES = "names:\n  0: rebar\n  1: steel_pipe\n  2: square_tube\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=str(ROOT / "data" / "rebardsc_raw"))
    ap.add_argument("--out", default=str(ROOT / "data" / "rebardsc"))
    ap.add_argument("--long", type=int, default=2048)
    ap.add_argument("--maco2048", default=str(ROOT / "data" / "yolo_r2048"), help="MACO 2048 版根目录（取钢筋验证集）")
    a = ap.parse_args()
    raw, out = Path(a.raw), Path(a.out)

    boxes, split = collections.defaultdict(list), {}
    for f, sp in (("100_percent_train.csv", "train"), ("test.csv", "test")):
        for r in csv.reader(open(raw / "annotations" / f, encoding="utf-8")):
            boxes[r[0]].append([float(v) for v in r[1].split()])
            split[r[0]] = sp
    imgs = sorted((raw / "images").glob("*.jpg"))
    (out / "images" / "rebar").mkdir(parents=True, exist_ok=True)
    (out / "labels" / "rebar").mkdir(parents=True, exist_ok=True)
    (out / "lists").mkdir(parents=True, exist_ok=True)

    n_box, clipped, degenerate, resized, lst_all, lst_test = 0, 0, 0, 0, [], []
    for k, p in enumerate(imgs):
        im = cv2.imread(str(p), cv2.IMREAD_COLOR)  # OpenCV 会按 EXIF 转正；本数据没有需要旋转的图
        h, w = im.shape[:2]
        b = np.array(boxes[p.name], float)
        c = np.clip(b, 0, [w, h, w, h])
        clipped += int((np.abs(c - b) > 0).any(1).sum())
        ok = (c[:, 2] > c[:, 0]) & (c[:, 3] > c[:, 1])
        degenerate += int((~ok).sum())  # 原始标注里宽或高为 0 的框
        c = c[ok]
        lab = np.stack([(c[:, 0] + c[:, 2]) / 2 / w, (c[:, 1] + c[:, 3]) / 2 / h,
                        (c[:, 2] - c[:, 0]) / w, (c[:, 3] - c[:, 1]) / h], 1)
        s = a.long / max(h, w)
        if s < 1:
            im = cv2.resize(im, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
            resized += 1
        dst = out / "images" / "rebar" / p.name
        cv2.imwrite(str(dst), im, [cv2.IMWRITE_JPEG_QUALITY, 95])
        (out / "labels" / "rebar" / (p.stem + ".txt")).write_text(
            "".join(f"0 {x:.6f} {y:.6f} {bw:.6f} {bh:.6f}\n" for x, y, bw, bh in lab), encoding="utf-8")
        n_box += len(lab)
        lst_all.append(dst.resolve().as_posix())
        if split[p.name] == "test":
            lst_test.append(dst.resolve().as_posix())
        if (k + 1) % 200 == 0:
            print(f"  {k + 1}/{len(imgs)}", flush=True)
    (out / "lists" / "rebardsc_all.txt").write_text("\n".join(lst_all) + "\n", encoding="utf-8")
    (out / "lists" / "rebardsc_test.txt").write_text("\n".join(lst_test) + "\n", encoding="utf-8")
    per = [len(boxes[p.name]) for p in imgs]
    raw_n = sum(per)
    print(f"图 {len(imgs)}（应为 2125），原始框 {raw_n}（应为 350348），去掉宽或高为 0 的坏框 {degenerate} 个，写出 {n_box} 个；"
          f"单图最多 {max(per)}，平均 {np.mean(per):.1f}；缩放 {resized} 张，裁剪越界框 {clipped} 个；原论文测试集 {len(lst_test)} 张")
    if len(imgs) != 2125 or raw_n != 350348 or n_box + degenerate != raw_n:
        raise SystemExit("!! 图数或框数对不上，停下来查")

    m = Path(a.maco2048).resolve().as_posix()
    cfg = ROOT / "configs" / "r2048"
    allp = (out / "lists" / "rebardsc_all.txt").resolve().as_posix()
    (cfg / "rebardsc.yaml").write_text(
        "# 跨数据集评测：阈值在 MACO 钢筋验证集上选，在 RebarDSC 全部 2125 张上报结果（tools/prepare_rebardsc.py 生成）\n"
        f"path: {m}\ntrain: lists/rebar_train.txt\nval: lists/rebar_val.txt\ntest: {allp}\n" + NAMES, encoding="utf-8")
    (cfg / "rebardsc_self.yaml").write_text(
        "# 参考上限：在 RebarDSC 自身上选阈值（不是泛化结果）\n"
        f"path: {m}\ntrain: lists/rebar_train.txt\nval: {allp}\ntest: {allp}\n" + NAMES, encoding="utf-8")
    print("configs ->", cfg / "rebardsc.yaml", cfg / "rebardsc_self.yaml")


if __name__ == "__main__":
    main()

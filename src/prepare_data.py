"""MACO HBB(VOC XML) -> YOLO 检测格式，并生成固定划分。

产物：
  data/yolo/images/<mat>/<stem>.jpg   长边缩到 <= --max-side，去掉 EXIF（避免方向歧义）
  data/yolo/labels/<mat>/<stem>.txt   cls cx cy w h（归一化），cls = 材料编号（B 套）；
                                       A 套（单类）训练时用 single_cls=True，不另存标签
  data/yolo/meta.csv                  每图元数据（原尺寸、目标数、EXIF 处理方式、框尺寸中位数）
  splits/<mat>_{train,val,test}.txt   固定划分（只存 stem，入 git；已存在则不覆盖）
  data/yolo/lists/*.txt               绝对路径列表（由 splits 生成，供 yaml 使用）
  configs/{rebar,steel_pipe,square_tube,joint}.yaml

python src/prepare_data.py              # 转换 + 生成划分/列表/yaml
python src/prepare_data.py --lists-only # 只根据已有 splits 重新生成列表和 yaml
"""
import argparse
import csv
import xml.etree.ElementTree as ET
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "yolo"
SPLITS = ROOT / "splits"
CONFIGS = ROOT / "configs"

# 材料编号即 B 套类别号
MATERIALS = {  # key -> (类别号, 原始文件夹, 期望 HBB 图片数)
    "rebar": (0, "Rebar", 996),
    "steel_pipe": (1, "Steel pipe", 1025),
    "square_tube": (2, "Square steel tube", 577),
}
NAMES = {v[0]: k for k, v in MATERIALS.items()}
SEED = 2026
RATIO = (0.7, 0.1, 0.2)


def parse_xml(p):
    r = ET.parse(p).getroot()
    sz = r.find("size")
    wh = (int(float(sz.find("width").text)), int(float(sz.find("height").text)))
    boxes, names = [], []
    for o in r.iter("object"):
        b = o.find("bndbox")
        if b is None:
            continue
        boxes.append([float(b.find(k).text) for k in ("xmin", "ymin", "xmax", "ymax")])
        names.append(o.find("name").text.strip())
    return wh, np.array(boxes, dtype=np.float64).reshape(-1, 4), names


def convert_one(job):
    mat, xml_path, max_side = job
    cls = MATERIALS[mat][0]
    stem = xml_path.stem
    img_path = xml_path.with_suffix(".jpg")
    rec = {"material": mat, "stem": stem, "status": "ok"}
    try:
        xml_wh, boxes, names = parse_xml(xml_path)
        im = Image.open(img_path)
        raw_wh = im.size
        ori = im.getexif().get(0x0112, 1)
        oriented_wh = raw_wh[::-1] if ori in (5, 6, 7, 8) else raw_wh
        # 判断标注坐标系：EXIF 旋转后的，还是原始像素的
        if tuple(xml_wh) == tuple(oriented_wh):
            im = ImageOps.exif_transpose(im)
            frame = "oriented" if ori != 1 else "plain"
            if ori in (5, 6, 7, 8) and raw_wh[0] == raw_wh[1]:
                frame = "ambiguous_square"  # 方图，靠尺寸无法区分，需要人眼抽查
        elif tuple(xml_wh) == tuple(raw_wh):
            frame = "raw_ignoring_exif"  # 标注在未旋转像素上，保留原始像素
        else:
            # 尺寸对不上：若宽高比一致则按比例缩放，否则跳过
            W, H = oriented_wh
            if abs(xml_wh[0] / xml_wh[1] - W / H) < 0.01:
                im = ImageOps.exif_transpose(im)
                boxes = boxes * np.array([W / xml_wh[0], H / xml_wh[1]] * 2)
                xml_wh = (W, H)
                frame = "rescaled"
            else:
                rec.update(status=f"size_mismatch xml={xml_wh} raw={raw_wh} exif={ori}")
                return rec
        im = im.convert("RGB")
        W, H = xml_wh
        n0 = len(boxes)
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, W)
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, H)
        bw, bh = boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1]
        keep = (bw >= 2) & (bh >= 2)
        boxes, bw, bh = boxes[keep], bw[keep], bh[keep]

        s = min(1.0, max_side / max(W, H))
        if s < 1:
            im = im.resize((round(W * s), round(H * s)), Image.LANCZOS)
        dst_img = OUT / "images" / mat / f"{stem}.jpg"
        dst_lbl = OUT / "labels" / mat / f"{stem}.txt"
        dst_img.parent.mkdir(parents=True, exist_ok=True)
        dst_lbl.parent.mkdir(parents=True, exist_ok=True)
        im.save(dst_img, quality=95)
        cx, cy = (boxes[:, 0] + boxes[:, 2]) / 2 / W, (boxes[:, 1] + boxes[:, 3]) / 2 / H
        lines = [f"{cls} {a:.6f} {b:.6f} {c:.6f} {d:.6f}" for a, b, c, d in zip(cx, cy, bw / W, bh / H)]
        dst_lbl.write_text("\n".join(lines) + ("\n" if lines else ""))
        # 框尺寸按 640 长边折算，直接反映训练时目标有多大
        k640 = 640 / max(W, H)
        rec.update(orig_w=W, orig_h=H, exif=ori, frame=frame, n_obj=int(keep.sum()), n_dropped=int(n0 - keep.sum()),
                   box_w_med=float(np.median(bw)) if len(bw) else 0, box_h_med=float(np.median(bh)) if len(bh) else 0,
                   box_min_side_med_at640=float(np.median(np.minimum(bw, bh)) * k640) if len(bw) else 0,
                   class_names=";".join(sorted(set(names))))
    except Exception as e:
        rec.update(status=f"error {type(e).__name__}: {e}")
    return rec


def convert(max_side, workers):
    jobs = []
    for mat, (_, folder, expect) in MATERIALS.items():
        xmls = sorted((RAW / folder / "HBB").glob("*.xml"))
        xmls = [x for x in xmls if x.with_suffix(".jpg").exists()]
        print(f"{mat}: {len(xmls)} xml+jpg pairs (expected {expect})")
        jobs += [(mat, x, max_side) for x in xmls]
    with Pool(workers) as pool:
        recs = []
        for k, r in enumerate(pool.imap_unordered(convert_one, jobs, chunksize=4)):
            recs.append(r)
            if (k + 1) % 200 == 0:
                print(f"  {k + 1}/{len(jobs)}")
    recs.sort(key=lambda r: (r["material"], r["stem"]))
    keys = sorted({k for r in recs for k in r}, key=lambda k: (k not in ("material", "stem", "status"), k))
    with open(OUT / "meta.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(recs)
    bad = [r for r in recs if r["status"] != "ok"]
    print(f"converted {len(recs) - len(bad)} ok, {len(bad)} bad")
    for r in bad[:20]:
        print("  BAD", r["material"], r["stem"], r["status"])
    from collections import Counter
    print("frame:", Counter(r.get("frame") for r in recs))
    print("class names in xml:", Counter(n for r in recs for n in str(r.get("class_names", "")).split(";")))


def make_splits(allow_partial):
    SPLITS.mkdir(exist_ok=True)
    for mat, (_, _, expect) in MATERIALS.items():
        files = [SPLITS / f"{mat}_{s}.txt" for s in ("train", "val", "test")]
        if all(f.exists() for f in files):
            print(f"{mat}: splits exist, keep fixed")
            continue
        stems = sorted(p.stem for p in (OUT / "labels" / mat).glob("*.txt"))
        if len(stems) < expect and not allow_partial:
            print(f"{mat}: only {len(stems)}/{expect} converted, NOT creating splits (use --allow-partial)")
            continue
        rng = np.random.default_rng(SEED)
        perm = [stems[i] for i in rng.permutation(len(stems))]
        n_tr, n_va = round(len(perm) * RATIO[0]), round(len(perm) * RATIO[1])
        parts = {"train": perm[:n_tr], "val": perm[n_tr:n_tr + n_va], "test": perm[n_tr + n_va:]}
        for s, lst in parts.items():
            (SPLITS / f"{mat}_{s}.txt").write_text("\n".join(sorted(lst)) + "\n", encoding="utf-8")
        print(f"{mat}: split {len(parts['train'])}/{len(parts['val'])}/{len(parts['test'])}")


def make_lists_and_yaml():
    lists = OUT / "lists"
    lists.mkdir(parents=True, exist_ok=True)
    CONFIGS.mkdir(exist_ok=True)
    names_yaml = "\n".join(f"  {i}: {n}" for i, n in NAMES.items())
    avail = []
    for s in ("train", "val", "test"):
        joint = []
        for mat in MATERIALS:
            sf = SPLITS / f"{mat}_{s}.txt"
            if not sf.exists():
                continue
            paths = [str((OUT / "images" / mat / f"{st}.jpg").resolve()).replace("\\", "/")
                     for st in sf.read_text(encoding="utf-8").split()]
            (lists / f"{mat}_{s}.txt").write_text("\n".join(paths) + "\n", encoding="utf-8")
            joint += paths
            if s == "train":
                avail.append(mat)
        (lists / f"joint_{s}.txt").write_text("\n".join(joint) + "\n", encoding="utf-8")
    for name in avail + ["joint"]:
        y = (f"# 由 src/prepare_data.py 生成。单材料与 A 套训练时加 single_cls=True；B 套按材料分类\n"
             f"path: {OUT.resolve().as_posix()}\n"
             f"train: lists/{name}_train.txt\nval: lists/{name}_val.txt\ntest: lists/{name}_test.txt\n"
             f"names:\n{names_yaml}\n")
        (CONFIGS / f"{name}.yaml").write_text(y, encoding="utf-8")
    print("yaml written for:", avail + ["joint"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-side", type=int, default=2048)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--lists-only", action="store_true")
    ap.add_argument("--allow-partial", action="store_true", help="数据没下全也生成划分（仅调试用）")
    a = ap.parse_args()
    if not a.lists_only:
        OUT.mkdir(parents=True, exist_ok=True)
        convert(a.max_side, a.workers)
    make_splits(a.allow_partial)
    make_lists_and_yaml()

"""把 data/yolo 的图片按长边缩到 --long（默认 1280）另存一份，标签（归一化坐标）原样复制，列表改成新路径。

动机：原图长边中位数 4000（钢筋），每次训练都要解码 12MP JPEG；Windows 上 cache=ram 会把缓存复制进
每个 dataloader 子进程，6 GB 显存笔记本的提交内存会被撑爆。训练分辨率 640/1280 都不超过 1280，所以先缩一次。

python tools/resize_dataset.py            # -> data/yolo_r1280 + configs/r1280/*.yaml
python tools/resize_dataset.py --long 2048 --splits val test   # 实验四：只缩验证/测试集，供 1600/2048 推理
"""
import argparse
import shutil
from multiprocessing import Pool
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "yolo"


def work(job):
    src, dst, long = job
    dst = Path(dst)
    if dst.exists():
        return 0
    im = cv2.imread(src)  # 与 prepare_data 一致：imread 会按 EXIF 方向转正
    if im is None:
        return 1
    h, w = im.shape[:2]
    s = long / max(h, w)
    if s < 1:
        im = cv2.resize(im, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    dst.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(dst), im, [cv2.IMWRITE_JPEG_QUALITY, 95])
    lab_src = Path(src.replace("/images/", "/labels/")).with_suffix(".txt")
    lab_dst = Path(str(dst).replace("\\images\\", "\\labels\\").replace("/images/", "/labels/")).with_suffix(".txt")
    lab_dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(lab_src, lab_dst)
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--long", type=int, default=1280)
    ap.add_argument("--procs", type=int, default=6)
    ap.add_argument("--splits", nargs="+", help="只处理这些划分的列表（如 val test），默认全部")
    a = ap.parse_args()
    dst_root = ROOT / "data" / f"yolo_r{a.long}"
    old, new = SRC.as_posix(), dst_root.as_posix()

    jobs = []
    (dst_root / "lists").mkdir(parents=True, exist_ok=True)
    for lst in sorted((SRC / "lists").glob("*.txt")):
        if a.splits and lst.stem.rsplit("_", 1)[1] not in a.splits:
            continue
        lines = [l.strip() for l in lst.read_text(encoding="utf-8").splitlines() if l.strip()]
        (dst_root / "lists" / lst.name).write_text("\n".join(l.replace(old, new) for l in lines) + "\n", encoding="utf-8")
        jobs += [(l, l.replace(old, new), a.long) for l in lines]
    jobs = list(dict.fromkeys(jobs))  # joint 列表与单材料列表重复
    print(f"{len(jobs)} images -> {dst_root}", flush=True)
    with Pool(a.procs) as p:
        bad = sum(p.imap_unordered(work, jobs, chunksize=8))
    print("unreadable:", bad)

    cfg_dir = ROOT / "configs" / f"r{a.long}"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    for y in sorted((ROOT / "configs").glob("*.yaml")):
        txt = y.read_text(encoding="utf-8").replace(f"path: {old}", f"path: {new}")
        (cfg_dir / y.name).write_text(f"# 长边预缩到 {a.long} 的副本，由 tools/resize_dataset.py 生成\n" + txt, encoding="utf-8")
    print("configs ->", cfg_dir)


if __name__ == "__main__":
    main()

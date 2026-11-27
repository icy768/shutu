"""标注抽查 + 数据统计。

python src/inspect_data.py            # 每材料随机画 20 张框图 -> outputs/check/<mat>/，统计图 -> outputs/figs/
python src/inspect_data.py --n 40
"""
import argparse
import csv
import json
import random
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
YOLO = ROOT / "data" / "yolo"
MATS = ["rebar", "steel_pipe", "square_tube"]
LABEL = {"rebar": "钢筋 Rebar", "steel_pipe": "圆钢管 Steel pipe", "square_tube": "方钢管 Square tube"}
# 分类色板固定顺序（slot 1-3），颜色跟随材料，全项目一致
COLOR = {"rebar": "#257de0", "steel_pipe": "#f47230", "square_tube": "#00b894"}
TEXT2, GRID = "#6b6b6b", "#e6e6e6"

plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"], "axes.unicode_minus": False,
    "font.size": 9, "axes.edgecolor": "#bdbdbd", "axes.labelcolor": TEXT2, "xtick.color": TEXT2,
    "ytick.color": TEXT2, "axes.spines.top": False, "axes.spines.right": False,
})


def draw_checks(n, seed=0):
    rnd = random.Random(seed)
    for mat in MATS:
        imgs = sorted((YOLO / "images" / mat).glob("*.jpg"))
        if not imgs:
            continue
        out = ROOT / "outputs" / "check" / mat
        out.mkdir(parents=True, exist_ok=True)
        for p in rnd.sample(imgs, min(n, len(imgs))):
            im = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)
            h, w = im.shape[:2]
            lp = YOLO / "labels" / mat / f"{p.stem}.txt"
            rows = [l.split() for l in lp.read_text().splitlines() if l.strip()]
            t = max(1, round(max(h, w) / 800))
            for _, cx, cy, bw, bh in rows:
                cx, cy, bw, bh = float(cx) * w, float(cy) * h, float(bw) * w, float(bh) * h
                cv2.rectangle(im, (round(cx - bw / 2), round(cy - bh / 2)), (round(cx + bw / 2), round(cy + bh / 2)),
                              (0, 255, 255), t)
            txt = f"{p.stem}  GT={len(rows)}"
            cv2.putText(im, txt, (10, 40 * t), cv2.FONT_HERSHEY_SIMPLEX, 1.2 * t, (0, 0, 0), 5 * t)
            cv2.putText(im, txt, (10, 40 * t), cv2.FONT_HERSHEY_SIMPLEX, 1.2 * t, (255, 255, 255), 2 * t)
            cv2.imencode(".jpg", im)[1].tofile(str(out / f"{p.stem}.jpg"))
        print(f"{mat}: {min(n, len(imgs))} check images -> {out}")


def load_meta():
    rows = list(csv.DictReader(open(YOLO / "meta.csv", encoding="utf-8")))
    return [r for r in rows if r["status"] == "ok"]


def hist_panel(ax, vals, mat, bins, xlabel, vline=None, vlabel=None):
    ax.hist(vals, bins=bins, color=COLOR[mat], edgecolor="white", linewidth=1)
    ax.set_title(f"{LABEL[mat]}（{len(vals)} 张）", fontsize=10, loc="left")
    ax.set_xlabel(xlabel)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    if vline is not None:
        ax.axvline(vline, color=TEXT2, linewidth=1, linestyle="--")
        ax.text(vline, ax.get_ylim()[1] * 0.95, f" {vlabel}", color=TEXT2, fontsize=8, va="top")


def stats():
    rows = load_meta()
    figdir = ROOT / "outputs" / "figs"
    figdir.mkdir(parents=True, exist_ok=True)
    mats = [m for m in MATS if any(r["material"] == m for r in rows)]
    summary = {}
    for m in mats:
        rs = [r for r in rows if r["material"] == m]
        n = np.array([int(r["n_obj"]) for r in rs])
        side = np.array([float(r["box_min_side_med_at640"]) for r in rs])
        longs = np.array([max(int(r["orig_w"]), int(r["orig_h"])) for r in rs])
        summary[m] = {
            "images": len(rs), "objects": int(n.sum()), "obj_mean": round(float(n.mean()), 1),
            "obj_median": float(np.median(n)), "obj_max": int(n.max()), "obj_min": int(n.min()),
            "box_side_at640_median": round(float(np.median(side)), 1),
            "box_side_at640_p10": round(float(np.percentile(side, 10)), 1),
            "imgs_box_lt8px_at640": int((side < 8).sum()),
            "imgs_box_lt8px_at1024": int((side * 1024 / 640 < 8).sum()),
            "long_side_median": int(np.median(longs)), "long_side_min": int(longs.min()),
            "long_side_max": int(longs.max()),
            "frames": {f: sum(r["frame"] == f for r in rs) for f in sorted({r["frame"] for r in rs})},
            "dropped_boxes": int(sum(int(r["n_dropped"]) for r in rs)),
        }
    (figdir / "data_stats.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))

    fig, axes = plt.subplots(1, len(mats), figsize=(3.6 * len(mats), 2.8), squeeze=False)
    for ax, m in zip(axes[0], mats):
        n = [int(r["n_obj"]) for r in rows if r["material"] == m]
        hist_panel(ax, n, m, bins=30, xlabel="单图目标数", vline=300, vlabel="默认 max_det=300")
    axes[0][0].set_ylabel("图片数")
    fig.suptitle("单图目标数分布", x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(figdir / "count_hist.png", dpi=200)

    fig, axes = plt.subplots(1, len(mats), figsize=(3.6 * len(mats), 2.8), squeeze=False)
    for ax, m in zip(axes[0], mats):
        s = [float(r["box_min_side_med_at640"]) for r in rows if r["material"] == m]
        hist_panel(ax, s, m, bins=30, xlabel="框短边中位数（缩放到 640 后，像素）", vline=8, vlabel="8px")
    axes[0][0].set_ylabel("图片数")
    fig.suptitle("目标尺寸分布（决定 imgsz 与是否切块）", x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(figdir / "box_size_hist.png", dpi=200)
    print("figs ->", figdir)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--no-draw", action="store_true")
    a = ap.parse_args()
    if not a.no_draw:
        draw_checks(a.n)
    stats()

"""训练封装：统一默认参数（max_det 调大、单类开关、固定种子），训练后自动在 experiments.csv 记一行。

python src/train.py --data configs/rebar.yaml --model s --name rebar_s640 --single-cls
python src/train.py --data configs/joint.yaml --model s --name jointA_s640 --single-cls   # A 套：单类
python src/train.py --data configs/joint.yaml --model s --name jointB_s640                # B 套：按材料分类
"""
import argparse
import csv
import datetime
import subprocess
from pathlib import Path

import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
LOG = ROOT / "experiments.csv"
FIELDS = ["date", "name", "git_commit", "label_set", "data", "model", "optimizer", "imgsz", "batch", "epochs", "seed",
          "val_mAP50", "val_mAP50_95", "best_epoch", "train_hours", "peak_vram_GB", "test_MAE", "notes"]


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return "nogit"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", default="s", help="n / s，或某个 .pt / .yaml 路径")
    ap.add_argument("--name", required=True)
    ap.add_argument("--single-cls", action="store_true", help="单材料模型、A 套联合模型打开")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--patience", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=2, help="验证时 Ultralytics 用 2 倍")
    ap.add_argument("--max-det", type=int, default=3000, help="MACO 单图最多 1391 个目标；验证默认只有 300")
    # MACO 原文超参数。optimizer 必须显式给：auto 时 Ultralytics 会忽略 lr0/momentum
    ap.add_argument("--optimizer", default="Adam")
    ap.add_argument("--lr0", type=float, default=1e-4)
    ap.add_argument("--momentum", type=float, default=0.9)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--fraction", type=float, default=1.0, help="冒烟测试用，如 0.1")
    ap.add_argument("--cache", default="none", help="ram / disk / none；Windows 上 ram 会复制进每个 worker，撑爆提交内存")
    ap.add_argument("--notes", default="")
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()

    weights = ROOT / "weights" / f"yolo11{a.model}.pt" if a.model in ("n", "s", "m") else Path(a.model)
    run_dir = ROOT / "runs" / a.name
    if a.resume:
        model = YOLO(run_dir / "weights" / "last.pt")
        model.train(resume=True)
    else:
        model = YOLO(str(weights))
        torch.cuda.reset_peak_memory_stats()
        t0 = datetime.datetime.now()
        model.train(
            data=a.data, imgsz=a.imgsz, batch=a.batch, epochs=a.epochs, patience=a.patience, seed=a.seed,
            deterministic=True, workers=a.workers, single_cls=a.single_cls, max_det=a.max_det,
            cache=False if a.cache == "none" else a.cache, project=str(ROOT / "runs"), name=a.name,
            exist_ok=False, plots=True, amp=True, optimizer=a.optimizer, lr0=a.lr0, momentum=a.momentum,
            weight_decay=a.weight_decay, fraction=a.fraction,
        )
        hours = (datetime.datetime.now() - t0).total_seconds() / 3600

    # 从 results.csv 取验证集最好的一轮
    res = list(csv.DictReader(open(run_dir / "results.csv", encoding="utf-8")))
    res = [{k.strip(): v for k, v in r.items()} for r in res]
    best = max(res, key=lambda r: 0.1 * float(r["metrics/mAP50(B)"]) + 0.9 * float(r["metrics/mAP50-95(B)"]))
    row = {
        "date": datetime.date.today().isoformat(), "name": a.name, "git_commit": git_commit(),
        "label_set": "A(single_cls)" if a.single_cls else "B(per-material)",
        "data": Path(a.data).name, "model": Path(str(weights)).stem, "optimizer": f"{a.optimizer} lr0={a.lr0}", "imgsz": a.imgsz, "batch": a.batch,
        "epochs": len(res), "seed": a.seed, "val_mAP50": round(float(best["metrics/mAP50(B)"]), 4),
        "val_mAP50_95": round(float(best["metrics/mAP50-95(B)"]), 4), "best_epoch": best["epoch"],
        "train_hours": "" if a.resume else round(hours, 2),
        "peak_vram_GB": "" if a.resume else round(torch.cuda.max_memory_reserved() / 2**30, 2),
        "test_MAE": "", "notes": a.notes,
    }
    new = not LOG.exists()
    with open(LOG, "a", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)
    print("logged:", row)


if __name__ == "__main__":
    main()

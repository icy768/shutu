"""训练封装：统一默认参数（max_det 调大、单类开关、固定种子），训练后自动在 experiments.csv 记一行。

python src/train.py --data configs/rebar.yaml --model s --name rebar_s640 --single-cls
python src/train.py --data configs/joint.yaml --model s --name jointA_s640 --single-cls   # A 套：单类
python src/train.py --data configs/joint.yaml --model s --name jointB_s640                # B 套：按材料分类
python src/train.py --data configs/joint.yaml --model s --name e2_masked_s640 --samemat-mosaic --masked-cls  # E2
"""
import argparse
import csv
import datetime
import subprocess
from pathlib import Path

import torch
from ultralytics import RTDETR, YOLO

import custom_modules  # noqa: F401  注册 GatedECA 等自定义模块（parse_model 和读权重都要）

ROOT = Path(__file__).resolve().parents[1]
LOG = ROOT / "experiments.csv"
FIELDS = ["date", "name", "git_commit", "label_set", "data", "model", "optimizer", "imgsz", "batch", "epochs", "seed",
          "val_mAP50", "val_mAP50_95", "best_epoch", "train_hours", "peak_vram_GB", "test_MAE", "notes"]


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:  # 服务器上是 git archive 解出来的，没有 .git；版本号记在 PACKED_FROM.txt
        f = ROOT / "PACKED_FROM.txt"
        return f.read_text().split()[-1] + "(pack)" if f.exists() else "nogit"


def pretrained_source(pt, remap):
    """读预训练权重；remap 如 "23:26" 时把层号平移（门控 ECA 插在 Detect 前，Detect 从第 23 层变成第 26 层）。"""
    from ultralytics.nn.tasks import load_checkpoint
    w, _ = load_checkpoint(pt)
    if remap:
        a, b = (int(x) for x in remap.split(":"))
        w = custom_modules.RenamedHead(w, {a: b})
    return w


def transferable(model, src):
    """yaml 搭的模型能从预训练权重里按名字和形状直接迁移多少项（不含 Ultralytics 按源宽度重建分类分支后多迁移的项）。"""
    from ultralytics.utils.torch_utils import intersect_dicts
    sd = model.model.state_dict()
    return len(intersect_dicts(src.float().state_dict(), sd)), len(sd)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", default="s", help="n / s / m（weights/yolo11?.pt），或某个 .pt / .yaml 路径（如 weights/yolo26s.pt）")
    ap.add_argument("--pretrained", default=None,
                    help="--model 是 .yaml 时必须给：用哪个 .pt 初始化（如 weights/yolo11s.pt），或写 none 表示从头训")
    ap.add_argument("--remap-head", default=None, help="预训练权重层号平移，如 23:26（门控 ECA 模型）")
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
    ap.add_argument("--samemat-mosaic", action="store_true", help="E2：mosaic 只拼同一材料的图（见 src/masked_cls.py）")
    ap.add_argument("--masked-cls", action="store_true", help="E2：类别屏蔽损失，每张图只在本材料通道算分类损失")
    ap.add_argument("--masked-cls-v2", action="store_true",
                    help="E3：修正版类别屏蔽损失，只在背景锚点屏蔽别类通道（见 src/masked_cls.py）")
    ap.add_argument("--wiou-v3", action="store_true", help="R2：回归损失的 IoU 项改用 WIoU v3（src/wiou.py）")
    ap.add_argument("--tal-topk", type=int, default=0, help="R8：TaskAlignedAssigner 的 topk（Ultralytics 默认 10；0 = 不改）")
    ap.add_argument("--save-period", type=int, default=-1, help="每隔几轮另存 epochN.pt（N 从 0 开始），-1 不存")
    ap.add_argument("--notes", default="")
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()
    if (a.masked_cls or a.masked_cls_v2) and not a.samemat_mosaic:
        raise SystemExit("屏蔽损失必须配 --samemat-mosaic：mosaic 拼图的 im_file 只记第一张，混材料时掩码会错")
    if a.masked_cls and a.masked_cls_v2:
        raise SystemExit("--masked-cls 和 --masked-cls-v2 只能选一个")
    if a.samemat_mosaic:
        from masked_cls import enable_masked_cls, enable_masked_cls_v2, enable_samemat_mosaic
        enable_samemat_mosaic()
        if a.masked_cls:
            enable_masked_cls()
        if a.masked_cls_v2:
            enable_masked_cls_v2()
        tag = "同材料mosaic" + ("+类别屏蔽损失v1" if a.masked_cls else "") + ("+类别屏蔽损失v2（只屏蔽背景）" if a.masked_cls_v2 else "")
        a.notes = f"{a.notes}；{tag}".lstrip("；")
    if a.wiou_v3:
        from wiou import enable_wiou_v3
        enable_wiou_v3()
        a.notes = f"{a.notes}；WIoU v3".lstrip("；")
    if a.tal_topk:
        from ultralytics.utils.loss import v8DetectionLoss
        _init = v8DetectionLoss.__init__

        def _init_topk(self, model, tal_topk=10, tal_topk2=None):
            _init(self, model, tal_topk=a.tal_topk, tal_topk2=tal_topk2)
            print(f"[R8] TaskAlignedAssigner topk = {self.assigner.topk}", flush=True)

        v8DetectionLoss.__init__ = _init_topk
        a.notes = f"{a.notes}；TAL topk {a.tal_topk}".lstrip("；")
    if a.patience < a.epochs:
        a.notes = f"{a.notes}；早停 patience {a.patience}".lstrip("；")

    weights = ROOT / "weights" / f"yolo11{a.model}.pt" if a.model in ("n", "s", "m") else Path(a.model)
    run_dir = ROOT / "runs" / a.name
    if a.resume:
        model = YOLO(run_dir / "weights" / "last.pt")
        model.train(resume=True)
    else:
        # RT-DETR 要用 RTDETR 类（RTDETRTrainer：匈牙利匹配 + 去噪查询的损失）；YOLO() 只在给 .pt 时会自动切换
        model = (RTDETR if "rtdetr" in Path(str(weights)).name.lower() else YOLO)(str(weights))
        if str(weights).endswith(".yaml"):
            # 只给 yaml 时 Ultralytics 默认从头训，会同时改了"结构"和"有没有预训练"两样东西
            if a.pretrained is None:
                raise SystemExit("--model 是 .yaml，请用 --pretrained 指定初始化权重（或 --pretrained none）")
            if a.pretrained.lower() != "none":
                src = pretrained_source(a.pretrained, a.remap_head)
                n, total = transferable(model, src)
                if a.remap_head:
                    model.load({"model": src})  # 走 BaseModel.load，与直接给 .pt 路径同一套迁移逻辑
                else:
                    model.load(a.pretrained)
                tag = f"，层号平移 {a.remap_head}" if a.remap_head else ""
                a.notes = f"{a.notes}；{Path(a.pretrained).name} 初始化{tag}，迁移 {n}/{total} 项".lstrip("；")
                print(f"pretrained {a.pretrained}: {n}/{total} items transferable")
            else:
                a.notes = f"{a.notes}；从头训练".lstrip("；")
        torch.cuda.reset_peak_memory_stats()
        t0 = datetime.datetime.now()
        model.train(
            data=a.data, imgsz=a.imgsz, batch=a.batch, epochs=a.epochs, patience=a.patience, seed=a.seed,
            deterministic=True, workers=a.workers, single_cls=a.single_cls, max_det=a.max_det,
            cache=False if a.cache == "none" else a.cache, project=str(ROOT / "runs"), name=a.name,
            exist_ok=False, plots=True, amp=True, optimizer=a.optimizer, lr0=a.lr0, momentum=a.momentum,
            weight_decay=a.weight_decay, fraction=a.fraction, save_period=a.save_period,
        )
        hours = (datetime.datetime.now() - t0).total_seconds() / 3600
        # 第一轮显存不够时 Ultralytics 会自动把 batch 减半重试（日志 "Reducing to batch="），记实际值
        real = model.trainer.batch_size
        if real != a.batch:
            print(f"!! batch 被自动从 {a.batch} 降到 {real}")
            a.notes = f"{a.notes}；显存不足，batch 自动 {a.batch}->{real}".lstrip("；")
            a.batch = real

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

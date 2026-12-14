"""在验证集上按本类计数 MAE 选权重，选中的复制成 weights/selected.pt。

python tools/pick_ckpt.py --run runs/r200_jointB_s640 --data configs/server2048/joint.yaml --iou 0.5
单类模型（单材料、联合 A）加 --single-cls，此时按全部框计数。

候选：best.pt、last.pt，加上最后 20 轮里存下的 epochN.pt（N 从 0 开始；epochs 200 时为 epoch180/185/190/195）。
每个候选：640 推理（--imgsz）、在验证集上选阈值、记验证集 MAE。只跑验证集，测试集不碰。
结果写 <run>/pick_ckpt.json 和 .md，并打印候选之间的 MAE 极差（可当作“同一次训练里挑权重”的噪声量级）。
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from evaluate import (YAML, count_metrics, counts_at, gt_count, material_of, own_only,  # noqa: E402
                      read_list, run_predict, select_threshold)
from ultralytics import YOLO  # noqa: E402
import custom_modules  # noqa: E402,F401


def candidates(wdir, epochs, last_n=20):
    c = [wdir / "best.pt", wdir / "last.pt"]
    for p in sorted(wdir.glob("epoch*.pt"), key=lambda p: int(p.stem[5:])):
        if int(p.stem[5:]) >= epochs - last_n:
            c.append(p)
    return [p for p in c if p.exists()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--max-det", type=int, default=5000)
    ap.add_argument("--conf-floor", type=float, default=0.05)
    ap.add_argument("--single-cls", action="store_true")
    ap.add_argument("--nms-free", action="store_true", help="YOLO26：用免 NMS 头选权重（与正式评测同口径）")
    ap.add_argument("--last-n", type=int, default=20, help="只评最后多少轮里存下的 epochN.pt")
    ap.add_argument("--only", nargs="*", help="只评这些文件名（如 best.pt last.pt），用于不同 run 之间同口径比较")
    a = ap.parse_args()

    run = Path(a.run)
    args_yaml = YAML.load(run / "args.yaml")
    epochs = int(args_yaml["epochs"])
    cands = candidates(run / "weights", epochs, a.last_n)
    if a.only:
        cands = [p for p in cands if p.name in a.only]
    if not cands:
        raise SystemExit(f"{run}/weights 下没有候选权重")

    cfg = YAML.load(a.data)
    base = Path(cfg.get("path", ROOT))
    imgs = read_list(base / cfg["val"])
    gt = np.array([gt_count(i) for i in imgs])
    mats = [material_of(i) for i in imgs]
    names = cfg["names"]
    name2idx = {v: int(k) for k, v in (names.items() if isinstance(names, dict) else enumerate(names))}
    grid = np.round(np.arange(a.conf_floor, 0.951, 0.01), 3)
    pa = argparse.Namespace(slice=0, soft_nms=0, own_channel=False, imgsz=a.imgsz, conf_floor=a.conf_floor,
                            iou=a.iou, max_det=a.max_det, nms_free=a.nms_free)

    rows = []
    for p in cands:
        ck = torch.load(p, map_location="cpu", weights_only=False)
        ep = int(ck.get("epoch", -1)) if isinstance(ck, dict) else -1
        del ck
        model = YOLO(str(p))
        model.predict(imgs[0], imgsz=a.imgsz, verbose=False, **({"nms": False} if a.nms_free else {}))  # 免 NMS 要在第一次就给
        confs, _, preds = run_predict(model, imgs, pa)
        single = a.single_cls or len(model.names) == 1
        if not single:
            confs = own_only(confs, [q[2] for q in preds], [name2idx[m] for m in mats])
        t, _ = select_threshold(confs, gt, grid)
        m = count_metrics(counts_at(confs, t), gt)
        rows.append({"file": p.name, "epoch_index": ep, "conf": t, "val_MAE": m["MAE"], "val_RMSE": m["RMSE"]})
        print(f"{p.name:>12}  epoch {ep:>4}  conf {t:.2f}  val MAE {m['MAE']:.3f}  RMSE {m['RMSE']:.2f}", flush=True)
        del model
        torch.cuda.empty_cache()

    best = min(rows, key=lambda r: (r["val_MAE"], r["file"] != "last.pt"))  # 并列时优先 last.pt
    maes = [r["val_MAE"] for r in rows]
    out = {"run": str(run), "data": a.data, "imgsz": a.imgsz, "iou": a.iou, "nms_free": a.nms_free, "count_mode": "all" if a.single_cls else "own",
           "epochs": epochs, "rows": rows, "selected": best["file"], "selected_val_MAE": best["val_MAE"],
           "spread": max(maes) - min(maes)}
    tag = "" if not a.only else "_" + "_".join(Path(x).stem for x in a.only)
    if not a.only:
        sel = run / "weights" / "selected.pt"
        shutil.copy2(run / "weights" / best["file"], sel)
        from ultralytics.utils.torch_utils import strip_optimizer
        strip_optimizer(sel)  # 去掉优化器状态（epochN.pt 里有），只留 fp16 权重，便于传回
    (run / f"pick_ckpt{tag}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    md = [f"# 选权重：{run.name}（验证集 {'全部框' if a.single_cls else '本类'}计数，{a.imgsz} 推理，NMS IoU {a.iou}）", "",
          "| 文件 | 轮（从 0 计） | 阈值 | 验证 MAE | 验证 RMSE |", "| --- | --- | --- | --- | --- |"]
    md += [f"| {r['file']}{' ✔' if r is best else ''} | {r['epoch_index']} | {r['conf']:.2f} | {r['val_MAE']:.3f} | {r['val_RMSE']:.2f} |"
           for r in rows]
    md += ["", f"选中 {best['file']}；候选间 MAE 极差 {out['spread']:.3f}。"]
    (run / f"pick_ckpt{tag}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()

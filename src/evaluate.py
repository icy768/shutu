"""计数评测：mAP50 + 计数指标（MAE / RMSE / 相对误差 / ±2% 以内占比）+ FPS。

做法：
  1. 在 val 和 test 上各跑一次推理，置信度取很低（--conf-floor），保存每张图所有框的置信度；
  2. 在 val 上扫描置信度阈值，选计数 MAE 最小的阈值；
  3. 用这个阈值在 test 上报告计数指标（测试集不参与选阈值）。
  4. mAP50 用 ultralytics 自带 val（max_det 已调大）。

用法：
  python src/evaluate.py --weights runs/rebar_s640/weights/best.pt --data configs/rebar.yaml --name rebar_s640
  # SAHI 式切片推理（见 src/sahi_slice.py）：mAP 改用自算（与 Ultralytics 同一匹配和 AP 函数）
  python src/evaluate.py ... --slice 640 --slice-long 2048 --full-imgsz 640
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.engine.validator import _match_iou
from ultralytics.utils.metrics import ap_per_class, box_iou

from sahi_slice import plain_predict, sliced_predict
from ultralytics.utils import YAML

ROOT = Path(__file__).resolve().parents[1]


def read_list(p):
    return [l.strip() for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]


def label_path(img):
    p = Path(img)
    parts = list(p.parts)
    i = len(parts) - 1 - parts[::-1].index("images")
    parts[i] = "labels"
    return Path(*parts).with_suffix(".txt")


def gt_count(img):
    lp = label_path(img)
    if not lp.exists():
        return 0
    return sum(1 for l in lp.read_text().splitlines() if l.strip())


def material_of(img):
    parts = Path(img).parts
    return parts[len(parts) - 1 - parts[::-1].index("images") + 1]


def run_predict(model, imgs, args):
    """返回每张图的置信度数组列表、每张图耗时(ms)、每张图的框 (xyxy, conf, cls, (h, w))。"""
    confs, times, preds = [], [], []
    for k, img in enumerate(imgs):
        t0 = time.perf_counter()
        if args.slice:
            b, s, c, hw, nt = sliced_predict(model, img, args.slice, args.slice_long, args.overlap, args.full_imgsz,
                                            args.conf_floor, args.iou, args.max_det, args.merge_ios)
        else:
            b, s, c, hw = plain_predict(model, img, args.imgsz, args.conf_floor, args.iou, args.max_det)
            nt = 1
        times.append((time.perf_counter() - t0) * 1000)
        # 按置信度降序存下来，就能离线模拟任意 conf 阈值和 max_det 截断
        confs.append(s)
        preds.append((b, s, c, hw, nt))
        if (k + 1) % 50 == 0:
            print(f"  {k + 1}/{len(imgs)}")
    return confs, np.array(times), preds


def own_map(preds, imgs, names):
    """自算 mAP：与 Ultralytics DetectionValidator 同一套 IoU 匹配（_match_iou）和 ap_per_class。
    注意预测只收集到 conf-floor（默认 0.05），Ultralytics val 用 0.001，所以数值会略低，只用于同口径比较。"""
    iouv = np.linspace(0.5, 0.95, 10)
    TP, CF, PC, TC = [], [], [], []
    for (b, s, c, (h, w), _), img in zip(preds, imgs):
        lp = label_path(img)
        g = np.array([l.split() for l in lp.read_text().splitlines() if l.strip()], float).reshape(-1, 5) \
            if lp.exists() else np.zeros((0, 5))
        gc = g[:, 0].astype(int)
        gb = np.stack([(g[:, 1] - g[:, 3] / 2) * w, (g[:, 2] - g[:, 4] / 2) * h,
                       (g[:, 1] + g[:, 3] / 2) * w, (g[:, 2] + g[:, 4] / 2) * h], 1)
        if len(gb) and len(b):
            iou = box_iou(torch.as_tensor(gb, dtype=torch.float32), torch.as_tensor(b, dtype=torch.float32)).numpy()
            tp = _match_iou(iou * (gc[:, None] == c[None, :]), iouv)
        else:
            tp = np.zeros((len(b), len(iouv)), bool)
        TP.append(tp), CF.append(s), PC.append(c), TC.append(gc)
    r = ap_per_class(np.concatenate(TP), np.concatenate(CF), np.concatenate(PC), np.concatenate(TC))
    ap, uc = r[5], r[6]
    return {"mAP50": float(ap[:, 0].mean()), "mAP50_95": float(ap.mean()),
            "AP50_by_class": {names[int(k)]: float(a) for k, a in zip(uc, ap[:, 0])}}


def count_metrics(pred, gt):
    pred, gt = np.asarray(pred, float), np.asarray(gt, float)
    err = pred - gt
    rel = np.abs(err) / np.maximum(gt, 1)
    return {
        "n": int(len(gt)),
        "MAE": float(np.mean(np.abs(err))),
        "RMSE": float(np.sqrt(np.mean(err ** 2))),
        "rel_err": float(np.mean(rel)),
        "within_2pct": float(np.mean(rel <= 0.02)),
        "exact": float(np.mean(err == 0)),
        "bias": float(np.mean(err)),
    }


def counts_at(confs, t, cap=None):
    """置信度 >= t 的框数；cap 模拟 max_det 截断（NMS 后按置信度取前 cap 个）。"""
    n = np.array([(c >= t).sum() for c in confs])
    return np.minimum(n, cap) if cap else n


BINS = [(1, 100), (101, 300), (301, 10**6)]


def by_bins(pred, gt):
    out = {}
    for lo, hi in BINS:
        m = (gt >= lo) & (gt <= hi)
        key = f"{lo}-{hi}" if hi < 10**6 else f">{lo - 1}"
        out[key] = {"n": int(m.sum()), "MAE": float(np.mean(np.abs(pred[m] - gt[m]))) if m.any() else None}
    return out


def write_md(out, path):
    L = [f"# 计数评测：{out['name']}", "", f"- 权重：`{out['weights']}`", f"- 数据：`{out['data']}`，imgsz {out['imgsz']}，"
         f"NMS IoU {out['iou']}，收集 max_det {out['max_det']}"]
    if out.get("slice"):
        sl = out["slice"]
        L.append(f"- 切片推理：块 {sl['size']}，先缩放到长边 {sl['long'] or '原图'}，重叠 {sl['overlap']}，"
                 f"整图预测 {sl['full_imgsz'] or '不加'}，GREEDYNMM IOS {sl['merge_ios']}；平均每图 {out.get('tiles_per_img', 0):.1f} 块")
    L.append("")
    if "own_val_mAP50" in out:
        L += ["## 检测指标（自算，conf ≥ " + str(out["conf_floor"]) + "）", "", "| 划分 | mAP50 | mAP50-95 |", "| --- | --- | --- |"]
        for sp in ("val", "test"):
            L.append(f"| {sp} | {out['own_' + sp + '_mAP50']:.3f} | {out['own_' + sp + '_mAP50_95']:.3f} |")
        L += ["", "测试集各类 AP50（自算）：" + "，".join(f"{k} {v:.3f}" for k, v in out["own_test_AP50_by_class"].items()), ""]
    if "val_mAP50" in out:
        L += ["## 检测指标", "", "| 划分 | mAP50 | mAP50-95 |", "| --- | --- | --- |"]
        for sp in ("val", "test"):
            L.append(f"| {sp} | {out[sp + '_mAP50']:.3f} | {out[sp + '_mAP50_95']:.3f} |")
        if out.get("test_AP50_by_class"):
            L += ["", "测试集各类 AP50：" + "，".join(f"{k} {v:.3f}" for k, v in out["test_AP50_by_class"].items())]
        L.append("")
    L += ["## 推理设置逐项消融（测试集计数）", "", "每行只比上一行多改一项。阈值只在验证集上选。", "",
          "| 设置 | conf | max_det | MAE | RMSE | 相对误差 | ±2% 内占比 | " +
          " | ".join(f"MAE(GT {k})" for k in out["ablation"][0]["bins"]) + " |",
          "| --- " * (7 + len(out["ablation"][0]["bins"])) + "|"]
    for r in out["ablation"]:
        m = r["metrics"]
        L.append(f"| {r['setting']} | {r['conf']} | {r['max_det']} | {m['MAE']:.2f} | {m['RMSE']:.2f} | "
                 f"{m['rel_err'] * 100:.1f}% | {m['within_2pct'] * 100:.1f}% | " +
                 " | ".join("-" if b["MAE"] is None else f"{b['MAE']:.2f} (n={b['n']})" for b in r["bins"].values()) + " |")
    L += ["", "† MACO 原文没写 max_det，300 是假设（Ultralytics 8.4.220 验证默认 300、预测默认 1000）。"
          "各行计数由同一次推理（收集 max_det " + str(out["max_det"]) + "）的按置信度排序结果离线截断得到，"
          "与直接设该 max_det 推理等价（NMS 输出按置信度降序取前 max_det 个）。"]
    o = out.get("outlier")
    if o:
        L += ["", "## 离群图对 RMSE 的影响", "",
              f"最差一张（按最终设置的绝对误差）：`{o['img']}`，材料 {o['material']}，真值 {o['gt']}，"
              f"最终设置预测 {o['pred']}（误差 {o['pred'] - o['gt']:+d}）。去掉它后各行指标（n={o['n_without']}）：", "",
              "| 设置 | 该图预测 | MAE 保留 | MAE 去掉 | RMSE 保留 | RMSE 去掉 |", "| --- | --- | --- | --- | --- | --- |"]
        for r in o["rows"]:
            L.append(f"| {r['setting']} | {r['pred']} | {r['MAE_all']:.2f} | {r['MAE_without']:.2f} | "
                     f"{r['RMSE_all']:.2f} | {r['RMSE_without']:.2f} |")
        m = o["material_final"]
        L += ["", f"最终设置下 {o['material']}：MAE {m['MAE_all']:.2f} → {m['MAE_without']:.2f}，"
              f"RMSE {m['RMSE_all']:.2f} → {m['RMSE_without']:.2f}。", "",
              "最终设置下误差最大的 8 张：", "", "| 图 | 真值 | 预测 | 误差 |", "| --- | --- | --- | --- |"]
        for r in o["worst"]:
            L.append(f"| {r['img']} | {r['gt']} | {r['pred']} | {r['pred'] - r['gt']:+d} |")
    L += ["", "## 分材料（最终设置）", "", "| 材料 | 图数 | MAE | RMSE | 相对误差 | ±2% 内占比 |", "| --- | --- | --- | --- | --- | --- |"]
    for k, m in out["test_count_by_material"].items():
        L.append(f"| {k} | {m['n']} | {m['MAE']:.2f} | {m['RMSE']:.2f} | {m['rel_err'] * 100:.1f}% | {m['within_2pct'] * 100:.1f}% |")
    L += ["", f"端到端速度（batch 1，含读图）：{out['fps_end2end']:.1f} FPS"]
    if "peak_mem_GB" in out:
        L.append(f"推理显存峰值（torch 分配器，预测阶段）：{out['peak_mem_GB']:.2f} GB")
    if "GFLOPs" in out:
        L.append(f"计算量：{out['params_M']:.2f} M 参数，{out['GFLOPs']:.1f} GFLOPs（输入 {out['imgsz']}）")
    if "max_raw_boxes" in out:
        L.append(f"单图最多收集 {out['max_raw_boxes']} 个框（conf ≥ {out.get('conf_floor', 0.05)}，max_det {out['max_det']}）")
    L.append("")
    Path(path).write_text(chr(10).join(L), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", required=True, help="数据集 yaml（含 val/test 列表）")
    ap.add_argument("--name", required=True, help="结果保存到 outputs/eval/<name>.json")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--iou", type=float, default=0.7, help="NMS IoU 阈值")
    ap.add_argument("--max-det", type=int, default=5000, help="收集用，必须大于单图最大目标数 1391")
    ap.add_argument("--conf-floor", type=float, default=0.05)
    ap.add_argument("--single-cls", action="store_true", help="模型按单类训练时打开")
    ap.add_argument("--skip-map", action="store_true")
    ap.add_argument("--slice", type=int, default=0, help="切片边长，0 = 不切片（整图推理）")
    ap.add_argument("--slice-long", type=int, default=0, help="切片前把长边缩放到这个值，0 = 不缩放")
    ap.add_argument("--overlap", type=float, default=0.2)
    ap.add_argument("--full-imgsz", type=int, default=0, help="切片时再加一次整图推理的分辨率，0 = 不加")
    ap.add_argument("--merge-ios", type=float, default=0.5, help="跨块合并的 IOS 阈值")
    ap.add_argument("--own-map", action="store_true", help="整图推理时也自算 mAP（切片时总是自算）")
    ap.add_argument("--reuse", action="store_true",
                    help="复用 outputs/eval/<name>_confs.npz 的置信度和旧 json 的 mAP，不再推理，只重算表格")
    args = ap.parse_args()

    cfg = YAML.load(args.data)
    base = Path(cfg.get("path", ROOT))
    val_imgs = read_list(base / cfg["val"])
    test_imgs = read_list(base / cfg["test"])

    dst = ROOT / "outputs" / "eval" / f"{args.name}.json"
    cache = dst.with_name(f"{args.name}_confs.npz")
    reuse = args.reuse and cache.exists()
    model = None if reuse else YOLO(args.weights)
    out = {"name": args.name, "weights": args.weights, "data": args.data, "imgsz": args.imgsz, "iou": args.iou,
           "max_det": args.max_det, "conf_floor": args.conf_floor}
    if args.slice:
        out["slice"] = {"size": args.slice, "long": args.slice_long, "overlap": args.overlap,
                        "full_imgsz": args.full_imgsz, "merge_ios": args.merge_ios}
        args.skip_map = True  # Ultralytics val 不支持切片，mAP 改为自算

    # 计算量：GFLOPs 按评测分辨率算（Ultralytics 按步长输入测再按面积放大）；--reuse 时也只是加载权重，很快
    from ultralytics.utils.torch_utils import get_flops
    fm = (model or YOLO(args.weights)).model
    out["params_M"] = sum(x.numel() for x in fm.parameters()) / 1e6
    out["GFLOPs"] = float(get_flops(fm, args.slice or args.imgsz))  # 切片时为单块的 GFLOPs
    if reuse and dst.exists():
        old = json.loads(dst.read_text(encoding="utf-8"))
        out.update({k: v for k, v in old.items() if "mAP" in k or "AP50_by_class" in k})
    elif not args.skip_map:
        for split in ("val", "test"):
            m = model.val(data=args.data, split=split, imgsz=args.imgsz, max_det=args.max_det,
                          single_cls=args.single_cls, batch=4, workers=0, plots=False, verbose=False,  # workers>0 在本机会撑爆提交内存
                          project=str(ROOT / "runs" / "val"), name=f"{args.name}_{split}", exist_ok=True)
            out[f"{split}_mAP50"] = float(m.box.map50)
            out[f"{split}_mAP50_95"] = float(m.box.map)
            if not args.single_cls:
                out[f"{split}_AP50_by_class"] = {m.names[c]: float(a) for c, a in zip(m.box.ap_class_index, m.box.ap50)}

    if reuse:
        z = np.load(cache, allow_pickle=True)
        assert list(z["val_imgs"]) == val_imgs and list(z["test_imgs"]) == test_imgs, "缓存与当前列表不一致"
        vconf, tconf, ttimes = list(z["vconf"]), list(z["tconf"]), z["ttimes"]
        print("reused", cache)
    else:
        model.predict(val_imgs[0], imgsz=args.slice or args.imgsz, verbose=False)  # 预热
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        print("predict val ...")
        vconf, _, vpred = run_predict(model, val_imgs, args)
        print("predict test ...")
        tconf, ttimes, tpred_boxes = run_predict(model, test_imgs, args)
        if torch.cuda.is_available():
            out["peak_mem_GB"] = torch.cuda.max_memory_allocated() / 2**30
        if args.slice:
            out["tiles_per_img"] = float(np.mean([p[4] for p in vpred + tpred_boxes]))
        if args.slice or args.own_map:
            for sp, pr, im in (("val", vpred, val_imgs), ("test", tpred_boxes, test_imgs)):
                m = own_map(pr, im, model.names)
                out[f"own_{sp}_mAP50"], out[f"own_{sp}_mAP50_95"] = m["mAP50"], m["mAP50_95"]
                out[f"own_{sp}_AP50_by_class"] = m["AP50_by_class"]
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, vconf=np.array(vconf, dtype=object), tconf=np.array(tconf, dtype=object),
                            ttimes=ttimes, val_imgs=np.array(val_imgs), test_imgs=np.array(test_imgs))
    vgt = np.array([gt_count(i) for i in val_imgs])
    tgt = np.array([gt_count(i) for i in test_imgs])

    grid = np.round(np.arange(args.conf_floor, 0.951, 0.01), 3)
    maes = [np.mean(np.abs(counts_at(vconf, t) - vgt)) for t in grid]
    best_t = float(grid[int(np.argmin(maes))])
    out["conf_selected_on_val"] = best_t
    out["val_count"] = count_metrics(counts_at(vconf, best_t), vgt)
    tpred = counts_at(tconf, best_t)
    out["test_count"] = count_metrics(tpred, tgt)
    out["test_count_at_0.25"] = count_metrics(counts_at(tconf, 0.25), tgt)
    out["fps_end2end"] = float(1000 / np.median(ttimes))
    out["test_max_gt"] = int(tgt.max())
    out["test_max_pred"] = int(tpred.max())
    out["max_raw_boxes"] = int(max(len(c) for c in vconf + tconf))  # conf-floor 下收集到的最多框数
    # 推理设置逐项消融：MACO 原设置 -> 调大 max_det -> 验证集选阈值
    rows = [("MACO 设置（max_det 300†）", 0.25, 300), ("max_det 1000（预测默认）", 0.25, 1000),
            ("调大 max_det", 0.25, args.max_det), ("验证集选阈值", best_t, args.max_det)]
    out["ablation"] = []
    for name, t, cap in rows:
        p = counts_at(tconf, t, cap)
        out["ablation"].append({"setting": name, "conf": t, "max_det": cap, "metrics": count_metrics(p, tgt),
                                "bins": by_bins(p, tgt)})

    # 离群图：按最终设置的绝对误差取最差一张，看它对每一行 MAE/RMSE 的影响
    mats = np.array([material_of(i) for i in test_imgs])
    w = int(np.argmax(np.abs(tpred - tgt)))
    keep = np.arange(len(tgt)) != w
    rmse = lambda e: float(np.sqrt(np.mean(np.asarray(e, float) ** 2)))
    orows = []
    for name, t, cap in rows:
        e = counts_at(tconf, t, cap) - tgt
        orows.append({"setting": name, "pred": int(e[w] + tgt[w]), "MAE_all": float(np.mean(np.abs(e))),
                      "MAE_without": float(np.mean(np.abs(e[keep]))), "RMSE_all": rmse(e), "RMSE_without": rmse(e[keep])})
    em = (tpred - tgt)[mats == mats[w]]
    emk = (tpred - tgt)[(mats == mats[w]) & keep]
    order = np.argsort(-np.abs(tpred - tgt))[:8]
    out["outlier"] = {"img": Path(test_imgs[w]).name, "material": str(mats[w]), "gt": int(tgt[w]), "pred": int(tpred[w]),
                      "n_without": int(keep.sum()), "rows": orows,
                      "material_final": {"MAE_all": float(np.mean(np.abs(em))), "MAE_without": float(np.mean(np.abs(emk))),
                                         "RMSE_all": rmse(em), "RMSE_without": rmse(emk)},
                      "worst": [{"img": Path(test_imgs[k]).name, "gt": int(tgt[k]), "pred": int(tpred[k])} for k in order]}

    # 分材料
    out["test_count_by_material"] = {m: count_metrics(tpred[mats == m], tgt[mats == m])
                                     for m in sorted(set(mats))}
    # 逐图结果，便于画散点图、找失败案例
    out["per_image"] = [{"img": i, "gt": int(g), "pred": int(p)}
                        for i, g, p in zip(test_imgs, tgt, tpred)]
    out["val_threshold_curve"] = {"conf": grid.tolist(), "MAE": [float(x) for x in maes]}

    if best_t <= grid[0] or best_t >= grid[-1]:
        print(f"!! 警告：选出的阈值 {best_t} 落在扫描范围边界，可能需要调 --conf-floor")
    if out["max_raw_boxes"] >= args.max_det:
        print(f"!! 警告：有图在 conf {args.conf_floor} 下框数达到 max_det={args.max_det}，低阈值的计数被截断，请调大 --max-det")
    print(f"单图最多收集 {out['max_raw_boxes']} 个框（max_det {args.max_det}）")

    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    write_md(out, dst.with_suffix(".md"))
    summary = {k: v for k, v in out.items() if k not in ("per_image", "val_threshold_curve")}
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    print("saved ->", dst)


if __name__ == "__main__":
    main()

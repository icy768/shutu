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
  # E0：计数口径。own = 只数该图材料那一类的框（主指标，材料由路径 images/<mat>/ 确定）；all = 全部框（诊断）。
  # 两种口径都算、各自在验证集上选阈值；--count-mode 决定哪一个写进 test_count（主指标）。单类模型只能 all。
  python src/evaluate.py ... --iou 0.6 --count-mode own
  # Gaussian Soft-NMS：推理时 NMS IoU 设 0.95 拿到几乎未抑制的框，再按类别做 Soft-NMS
  python src/evaluate.py ... --soft-nms 0.5
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from ultralytics import YOLO

import custom_modules  # noqa: F401  注册自定义模块，读 ECA 等权重时需要
from ultralytics.engine.validator import _match_iou
from ultralytics.utils.metrics import ap_per_class, box_iou

from sahi_slice import plain_predict, sliced_predict, soft_nms_gaussian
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


OWN_CH = {"k": None}  # --own-channel：当前图的材料类别编号


def add_own_channel_hook(model):
    """推理时把检测头输出里别的材料的类别分数置 0，只留本材料通道（材料由路径确定，与本类计数同一先验）。
    诊断用：看类别屏蔽损失模型的定位是否还在，问题是否只出在类别判别上。"""
    head = model.model.model[-1]

    def hook(mod, inp, out):
        k = OWN_CH["k"]
        if k is None or mod.training:
            return out
        y = out[0] if isinstance(out, tuple) else out
        keep = torch.zeros(y.shape[1] - 4, dtype=y.dtype, device=y.device)
        keep[k] = 1
        y[:, 4:] *= keep.view(1, -1, 1)
        return out

    head.register_forward_hook(hook)


def run_predict(model, imgs, args):
    """返回每张图的置信度数组列表、每张图耗时(ms)、每张图的框 (xyxy, conf, cls, (h, w))。"""
    confs, times, preds = [], [], []
    inv = {v: k for k, v in model.names.items()}
    for k, img in enumerate(imgs):
        if args.own_channel:
            OWN_CH["k"] = inv[material_of(img)]
        t0 = time.perf_counter()
        if args.slice:
            b, s, c, hw, nt = sliced_predict(model, img, args.slice, args.slice_long, args.overlap, args.full_imgsz,
                                            args.conf_floor, args.iou, args.max_det, args.merge_ios)
        elif args.soft_nms:
            b, s, c, hw = plain_predict(model, img, args.imgsz, args.conf_floor, 0.95, args.soft_max_det)
            b, s, c = soft_nms_gaussian(b, s, c, args.soft_nms, args.conf_floor)
            b, s, c = b[:args.max_det], s[:args.max_det], c[:args.max_det]
            nt = 1
        else:
            kw = {"nms": False} if getattr(args, "nms_free", False) else {}
            b, s, c, hw = plain_predict(model, img, args.imgsz, args.conf_floor, args.iou, args.max_det, **kw)
            nt = 1
        times.append((time.perf_counter() - t0) * 1000)
        # 按置信度降序存下来，就能离线模拟任意 conf 阈值和 max_det 截断
        confs.append(s)
        preds.append((b, s, c, hw, nt))
        if (k + 1) % 50 == 0:
            print(f"  {k + 1}/{len(imgs)}")
    return confs, np.array(times), preds


def own_map(preds, imgs, names, single_cls=False):
    """自算 mAP：与 Ultralytics DetectionValidator 同一套 IoU 匹配（_match_iou）和 ap_per_class。
    注意预测只收集到 conf-floor（默认 0.05），Ultralytics val 用 0.001，所以数值会略低，只用于同口径比较。"""
    iouv = np.linspace(0.5, 0.95, 10)
    TP, CF, PC, TC = [], [], [], []
    for (b, s, c, (h, w), _), img in zip(preds, imgs):
        lp = label_path(img)
        g = np.array([l.split() for l in lp.read_text().splitlines() if l.strip()], float).reshape(-1, 5) \
            if lp.exists() else np.zeros((0, 5))
        gc = np.zeros(len(g), int) if single_cls else g[:, 0].astype(int)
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


def gt_xyxy(img, h, w):
    lp = label_path(img)
    g = np.array([l.split() for l in lp.read_text().splitlines() if l.strip()], float).reshape(-1, 5)         if lp.exists() else np.zeros((0, 5))
    return np.stack([(g[:, 1] - g[:, 3] / 2) * w, (g[:, 2] - g[:, 4] / 2) * h,
                     (g[:, 1] + g[:, 3] / 2) * w, (g[:, 2] + g[:, 4] / 2) * h], 1)


def wrong_class(preds, imgs, own, t, iou_thr=0.5):
    """错类率：置信度 >= t 的预测框（不分类别）按置信度从高到低与真值框一对一贪心匹配（IoU >= 0.5），
    匹配上的框里类别不是该图材料的比例。真值只标了本材料，所以画面里没标的别类材料不会被算进来。"""
    per, M, W = [], 0, 0
    for (b, s, c, (h, w), _), img, o in zip(preds, imgs, own):
        k = s >= t
        b, c = b[k], c[k]  # 已按置信度降序
        gb = gt_xyxy(img, h, w)
        m = wn = 0
        if len(b) and len(gb):
            iou = box_iou(torch.as_tensor(b, dtype=torch.float32), torch.as_tensor(gb, dtype=torch.float32)).numpy()
            for i in range(len(b)):
                j = int(iou[i].argmax())
                if iou[i, j] >= iou_thr:
                    iou[:, j] = -1  # 这个真值框已被更高置信度的框占用
                    m += 1
                    wn += int(c[i] != o)
        per.append((m, wn))
        M, W = M + m, W + wn
    return {"matched": M, "wrong": W, "rate": W / max(M, 1)}, per


def gt_region_counts(preds, imgs, t, own=None, margin=1.0):
    """只数中心落在“真值框外接矩形（四边各外扩 margin 倍真值框中位边长）”里的预测框。
    用于 RebarDSC：多捆钢筋时只标了最靠近画面中心的那一捆，别的捆模型会数、真值不算。"""
    out = []
    for i, ((b, s, c, (h, w), _), img) in enumerate(zip(preds, imgs)):
        gb = gt_xyxy(img, h, w)
        k = s >= t
        if own is not None:
            k &= c == own[i]
        if not len(gb):
            out.append(int(k.sum()))
            continue
        d = margin * float(np.median(np.r_[gb[:, 2] - gb[:, 0], gb[:, 3] - gb[:, 1]]))
        x0, y0, x1, y1 = gb[:, 0].min() - d, gb[:, 1].min() - d, gb[:, 2].max() + d, gb[:, 3].max() + d
        cx, cy = (b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2
        out.append(int((k & (cx >= x0) & (cx <= x1) & (cy >= y0) & (cy <= y1)).sum()))
    return np.array(out)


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


def own_only(confs, clss, own):
    """本类计数：每张图只留类别等于该图材料编号的框。"""
    return [c[k == o] for c, k, o in zip(confs, clss, own)]


def select_threshold(confs, gt, grid):
    maes = [np.mean(np.abs(counts_at(confs, t) - gt)) for t in grid]
    return float(grid[int(np.argmin(maes))]), maes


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
         f"NMS IoU {out['iou']}，收集 max_det {out['max_det']}" +
         (f"，再做 Gaussian Soft-NMS σ={out['soft_nms_sigma']}" if out.get("soft_nms_sigma") else ""),
         f"- 主指标口径：{'本类计数（只数该图材料类别的框）' if out.get('count_mode') == 'own' else '全部框计数'}"]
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
    cm = out.get("count_modes", {})
    if cm:
        bk = list(next(iter(cm.values()))["bins"])
        L += ["## 计数口径（测试集）", "", "阈值都只在验证集上选。分材料阈值 = 每种材料在自己的验证图上单独选阈值。", "",
              "| 口径 | conf | MAE | RMSE | 相对误差 | ±2% 内占比 | " + " | ".join(f"MAE(GT {k})" for k in bk) + " |",
              "| --- " * (6 + len(bk)) + "|"]
        lab = {"own": "本类计数", "all": "全部框计数"}
        for md in ("own", "all"):
            if md not in cm:
                continue
            c = cm[md]
            for tag, t, m, b in ((lab[md], f"{c['conf']:.2f}", c["test_count"], c["bins"]),
                                 (lab[md] + "，分材料阈值", "/".join(f"{v:.2f}" for v in c["per_material_conf"].values()),
                                  c["test_count_per_material_conf"], c["bins_per_material_conf"])):
                L.append(f"| {tag} | {t} | {m['MAE']:.2f} | {m['RMSE']:.2f} | {m['rel_err'] * 100:.1f}% | "
                         f"{m['within_2pct'] * 100:.1f}% | " +
                         " | ".join("-" if x["MAE"] is None else f"{x['MAE']:.2f} (n={x['n']})" for x in b.values()) + " |")
        mats_ = list(next(iter(cm.values()))["by_material"])
        L += ["", "分材料 MAE / RMSE（分材料阈值的顺序：" + "、".join(mats_) + "）：", "",
              "| 口径 | " + " | ".join(mats_) + " |", "| --- " * (1 + len(mats_)) + "|"]
        for md in ("own", "all"):
            if md not in cm:
                continue
            c = cm[md]
            for tag, d in ((lab[md], c["by_material"]), (lab[md] + "，分材料阈值", c["by_material_per_material_conf"])):
                L.append(f"| {tag} | " + " | ".join(f"{d[m]['MAE']:.2f} / {d[m]['RMSE']:.2f}" for m in mats_) + " |")
        L.append("")
    oc = out.get("off_class")
    if oc:
        L += ["## 别类框（本类口径阈值 " + f"{oc['conf']:.2f}" + " 下，类别不是该图材料的框）", "",
              f"- 测试集 {oc['test_n']} 张：有别类框的 {oc['test_ge1']} 张，别类框 ≥ 20 个的 {oc['test_ge20']} 张",
              f"- 验证集 + 测试集 {oc['valtest_n']} 张：有别类框的 {oc['valtest_ge1']} 张，≥ 20 个的 {oc['valtest_ge20']} 张", "",
              "| 图 | 真值 | 本类预测 | 别类框数 | 别类明细 |", "| --- | --- | --- | --- | --- |"]
        for r in oc["top"]:
            L.append(f"| {r['img']} | {r['gt']} | {r['own_pred']} | {r['off']} | " +
                     "，".join(f"{k} {v}" for k, v in r["by_class"].items()) + " |")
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
    L += ["", "## 分材料（主口径，全局阈值）", "", "| 材料 | 图数 | MAE | RMSE | 相对误差 | ±2% 内占比 |", "| --- | --- | --- | --- | --- | --- |"]
    for k, m in out["test_count_by_material"].items():
        L.append(f"| {k} | {m['n']} | {m['MAE']:.2f} | {m['RMSE']:.2f} | {m['rel_err'] * 100:.1f}% | {m['within_2pct'] * 100:.1f}% |")
    if "wrong_class" in out:
        wc = out["wrong_class"]
        L += ["", f"## 错类率（本类阈值 {wc['conf']:.2f}；与真值框 IoU ≥ 0.5 一对一匹配上的框里，类别不是该图材料的比例）", "",
              "| 划分 | 匹配框 | 错类框 | 错类率 |", "| --- | --- | --- | --- |"]
        for sp in ("val", "test"):
            L.append(f"| {sp} | {wc[sp]['matched']} | {wc[sp]['wrong']} | {wc[sp]['rate'] * 100:.2f}% |")
        if wc.get("test_top"):
            L += ["", "测试集错类框最多的图：", "", "| 图 | 真值 | 匹配框 | 错类框 |", "| --- | --- | --- | --- |"]
            L += [f"| {r['img']} | {r['gt']} | {r['matched']} | {r['wrong']} |" for r in wc["test_top"]]
    if "gt_region" in out:
        g = out["gt_region"]
        m = g["test_count"]
        L += ["", f"## 只数真值区域内的框（真值框外接矩形外扩 1 个中位框边长；阈值 {g['conf']:.2f}）", "",
              f"MAE {m['MAE']:.2f}，RMSE {m['RMSE']:.2f}，相对误差 {m['rel_err'] * 100:.1f}%，±2% 内 {m['within_2pct'] * 100:.1f}%，"
              f"偏差 {m['bias']:+.2f}；平均每图去掉 {g['removed_boxes_mean']:.1f} 个区域外的框。"]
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
    ap.add_argument("--count-mode", choices=["own", "all"], default="own",
                    help="主指标口径：own 只数本材料类别的框，all 数全部框；单类模型强制 all")
    ap.add_argument("--soft-nms", type=float, default=0.0, help="Gaussian Soft-NMS 的 σ，0 = 用普通 NMS")
    ap.add_argument("--soft-max-det", type=int, default=30000, help="Soft-NMS 前 NMS(IoU 0.95) 保留的最多框数")
    ap.add_argument("--own-channel", action="store_true",
                    help="诊断：推理时只保留本材料的类别通道（其余通道分数置 0）再做 NMS")
    ap.add_argument("--nms-free", action="store_true",
                    help="YOLO26 等带一对一头的模型：用免 NMS 头（predict nms=False），按置信度取前 max_det 个；NMS IoU 不起作用")
    ap.add_argument("--gt-region", action="store_true",
                    help="诊断：另报只数真值框外接矩形内预测框的计数（RebarDSC 只标了画面中心那一捆）")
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
    if args.own_channel and model is not None:
        add_own_channel_hook(model)
    out = {"name": args.name, "weights": args.weights, "data": args.data, "imgsz": args.imgsz, "iou": args.iou,
           "max_det": args.max_det, "conf_floor": args.conf_floor}
    if args.soft_nms:
        out["soft_nms_sigma"] = args.soft_nms
        out["iou"] = 0.95  # Soft-NMS 前的普通 NMS
    if args.own_channel:
        out["own_channel"] = True
    if args.nms_free:
        if args.slice or args.soft_nms:
            raise SystemExit("--nms-free 不能和切片、Soft-NMS 一起用")
        out["nms_free"] = True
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
        if "vcls" not in z.files:
            raise SystemExit("旧缓存没有存类别，不能算本类计数：去掉 --reuse 重新推理")
        vcls, tcls = list(z["vcls"]), list(z["tcls"])
        print("reused", cache)
    else:
        # 预热。nms=False 必须在第一次 predict 就给：Ultralytics 只在建 predictor 时决定用不用免 NMS 头
        model.predict(val_imgs[0], imgsz=args.slice or args.imgsz, verbose=False, **({"nms": False} if args.nms_free else {}))
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        print("predict val ...")
        vconf, _, vpred = run_predict(model, val_imgs, args)
        print("predict test ...")
        tconf, ttimes, tpred_boxes = run_predict(model, test_imgs, args)
        vcls, tcls = [p[2] for p in vpred], [p[2] for p in tpred_boxes]
        if torch.cuda.is_available():
            out["peak_mem_GB"] = torch.cuda.max_memory_allocated() / 2**30
        if args.slice:
            out["tiles_per_img"] = float(np.mean([p[4] for p in vpred + tpred_boxes]))
        if args.slice or args.own_map:
            for sp, pr, im in (("val", vpred, val_imgs), ("test", tpred_boxes, test_imgs)):
                m = own_map(pr, im, model.names, args.single_cls)
                out[f"own_{sp}_mAP50"], out[f"own_{sp}_mAP50_95"] = m["mAP50"], m["mAP50_95"]
                out[f"own_{sp}_AP50_by_class"] = m["AP50_by_class"]
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, vconf=np.array(vconf, dtype=object), tconf=np.array(tconf, dtype=object),
                            vcls=np.array(vcls, dtype=object), tcls=np.array(tcls, dtype=object), ttimes=ttimes, val_imgs=np.array(val_imgs), test_imgs=np.array(test_imgs))
    vgt = np.array([gt_count(i) for i in val_imgs])
    tgt = np.array([gt_count(i) for i in test_imgs])

    grid = np.round(np.arange(args.conf_floor, 0.951, 0.01), 3)
    vmats = np.array([material_of(i) for i in val_imgs])
    mats = np.array([material_of(i) for i in test_imgs])
    names = cfg["names"]
    name2idx = {v: int(k) for k, v in (names.items() if isinstance(names, dict) else enumerate(names))}
    own_ok = not args.single_cls and (model is None or len(model.names) > 1)
    mode = args.count_mode if own_ok else "all"
    if args.count_mode == "own" and not own_ok:
        print("!! 单类模型没有材料类别，本类计数无意义，改用全部框计数（all）")
    out["count_mode"] = mode
    src = {"all": (vconf, tconf)}
    if own_ok:
        vown = [name2idx[m] for m in vmats]
        town = [name2idx[m] for m in mats]
        src["own"] = (own_only(vconf, vcls, vown), own_only(tconf, tcls, town))

    # 两种口径各自在验证集上选阈值；另外每种材料单独选一个阈值（和单材料模型公平比较）
    out["count_modes"] = {}
    for md, (vc, tc) in src.items():
        t, maes_md = select_threshold(vc, vgt, grid)
        p = counts_at(tc, t)
        pm_pred, pm_t = np.zeros_like(tgt), {}
        for m in sorted(set(vmats)):
            vi, ti = np.where(vmats == m)[0], np.where(mats == m)[0]
            pm_t[m] = select_threshold([vc[i] for i in vi], vgt[vi], grid)[0]
            pm_pred[ti] = counts_at([tc[i] for i in ti], pm_t[m])
        out["count_modes"][md] = {
            "conf": t, "val_count": count_metrics(counts_at(vc, t), vgt), "test_count": count_metrics(p, tgt),
            "bins": by_bins(p, tgt),
            "by_material": {m: count_metrics(p[mats == m], tgt[mats == m]) for m in sorted(set(mats))},
            "per_material_conf": pm_t, "test_count_per_material_conf": count_metrics(pm_pred, tgt),
            "bins_per_material_conf": by_bins(pm_pred, tgt),
            "by_material_per_material_conf": {m: count_metrics(pm_pred[mats == m], tgt[mats == m]) for m in sorted(set(mats))},
        }
        if md == mode:
            best_t, maes, vsel, tsel = t, maes_md, vc, tc
    tpred = counts_at(tsel, best_t)
    out["conf_selected_on_val"] = best_t
    out["val_count"] = count_metrics(counts_at(vsel, best_t), vgt)
    out["test_count"] = count_metrics(tpred, tgt)
    out["test_count_at_0.25"] = count_metrics(counts_at(tsel, 0.25), tgt)
    out["fps_end2end"] = float(1000 / np.median(ttimes))
    out["test_max_gt"] = int(tgt.max())
    out["test_max_pred"] = int(tpred.max())
    out["max_raw_boxes"] = int(max(len(c) for c in vconf + tconf))  # conf-floor 下收集到的最多框数
    # 推理设置逐项消融（全部框）：MACO 原设置 -> 调大 max_det -> 验证集选阈值；最后一行换成本类计数
    t_all = out["count_modes"]["all"]["conf"]
    rows = [("MACO 设置（max_det 300†）", 0.25, 300, tconf), ("max_det 1000（预测默认）", 0.25, 1000, tconf),
            ("调大 max_det", 0.25, args.max_det, tconf), ("验证集选阈值（全部框）", t_all, args.max_det, tconf)]
    if own_ok:
        rows.append(("本类计数（验证集选阈值）", out["count_modes"]["own"]["conf"], args.max_det, src["own"][1]))
    out["ablation"] = []
    for name, t, cap, tc in rows:
        p = counts_at(tc, t, cap)
        out["ablation"].append({"setting": name, "conf": t, "max_det": cap, "metrics": count_metrics(p, tgt),
                                "bins": by_bins(p, tgt)})

    # 别类框：所选（本类口径）阈值下，每张图里类别不是该图材料的框数
    if own_ok:
        t_own = out["count_modes"]["own"]["conf"]
        inv = {v: k for k, v in name2idx.items()}

        def off_counts(confs, clss, own):
            return [{inv[int(k)]: int(((c >= t_own) & (kk == k)).sum()) for k in np.unique(kk) if k != o and ((c >= t_own) & (kk == k)).any()}
                    for c, kk, o in zip(confs, clss, own)]
        toff = off_counts(tconf, tcls, town)
        voff = off_counts(vconf, vcls, vown)
        tn = np.array([sum(d.values()) for d in toff])
        vn = np.array([sum(d.values()) for d in voff])
        own_pred = counts_at(src["own"][1], t_own)
        order = np.argsort(-tn, kind="stable")[:20]
        out["off_class"] = {
            "conf": t_own, "test_n": len(tn), "test_ge1": int((tn >= 1).sum()), "test_ge20": int((tn >= 20).sum()),
            "valtest_n": len(tn) + len(vn), "valtest_ge1": int((tn >= 1).sum() + (vn >= 1).sum()),
            "valtest_ge20": int((tn >= 20).sum() + (vn >= 20).sum()),
            "top": [{"img": Path(test_imgs[k]).name, "gt": int(tgt[k]), "own_pred": int(own_pred[k]), "off": int(tn[k]),
                     "by_class": toff[k]} for k in order if tn[k] > 0],
        }

    # 错类率与真值区域计数（要逐框结果，--reuse 时没有）
    if not reuse and own_ok:
        t_own = out["count_modes"]["own"]["conf"]
        wc = {}
        for sp, pr, im, ow in (("val", vpred, val_imgs, vown), ("test", tpred_boxes, test_imgs, town)):
            wc[sp], per = wrong_class(pr, im, ow, t_own)
            if sp == "test":
                order = np.argsort([-x[1] for x in per], kind="stable")[:10]
                wc["test_top"] = [{"img": Path(im[k]).name, "gt": int(tgt[k]), "matched": per[k][0], "wrong": per[k][1]}
                                  for k in order if per[k][1] > 0]
        wc["conf"] = t_own
        out["wrong_class"] = wc
    if not reuse and args.gt_region:
        own_t = town if own_ok else None
        gr = gt_region_counts(tpred_boxes, test_imgs, best_t, own_t)
        out["gt_region"] = {"conf": best_t, "test_count": count_metrics(gr, tgt), "bins": by_bins(gr, tgt),
                            "removed_boxes_mean": float(np.mean(tpred - gr))}

    # 离群图：按最终设置的绝对误差取最差一张，看它对每一行 MAE/RMSE 的影响
    w = int(np.argmax(np.abs(tpred - tgt)))
    keep = np.arange(len(tgt)) != w
    rmse = lambda e: float(np.sqrt(np.mean(np.asarray(e, float) ** 2)))
    orows = []
    for name, t, cap, tc in rows:
        e = counts_at(tc, t, cap) - tgt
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

    # 分材料（主口径、全局阈值）
    out["test_count_by_material"] = out["count_modes"][mode]["by_material"]
    # 逐图结果，便于画散点图、找失败案例
    pall = counts_at(tconf, t_all)
    out["per_image"] = [{"img": i, "gt": int(g), "pred": int(p), "pred_all": int(q)}
                        for i, g, p, q in zip(test_imgs, tgt, tpred, pall)]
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

"""汇总 E0 / E1 / E2 的评测 json，输出 markdown 表。

python tools/e012_table.py --dir outputs/eval > results/e012/e012_tables.md
缺的实验自动跳过（只有 E0 时也能用）。
"""
import argparse
import json
from pathlib import Path

MATS = ["rebar", "steel_pipe", "square_tube"]
ZH = {"rebar": "钢筋", "steel_pipe": "圆钢管", "square_tube": "方钢管"}


def load(d, name):
    p = Path(d) / f"{name}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def f(x, n=2):
    return "-" if x is None else f"{x:.{n}f}"


def iou_table(d):
    L = ["## NMS IoU 扫描（验证集选值，本类计数）", "",
         "每个点都在验证集上重选置信度阈值。选 IoU 只看验证集 MAE，测试集列仅供参考。", "",
         "| 权重@推理 | 后处理 | 验证 MAE | 验证 RMSE | 阈值 | 测试 MAE | 测试 RMSE | 测试 >300 组 | 全部框测试 MAE |",
         "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for w in ("s640_i640", "s1280_i1280"):
        for tag in ["iou0.3", "iou0.4", "iou0.5", "iou0.6", "iou0.7", "iou0.8", "soft0.3", "soft0.5", "soft0.7"]:
            o = load(d, f"e0_{w}_{tag}")
            if not o:
                continue
            post = f"NMS IoU {tag[3:]}" if tag.startswith("iou") else f"Soft-NMS σ {tag[4:]}"
            a = o["count_modes"]["all"]["test_count"]["MAE"]
            L.append(f"| {w.replace('_i', '@')} | {post} | {f(o['val_count']['MAE'])} | {f(o['val_count']['RMSE'])} | "
                     f"{o['conf_selected_on_val']:.2f} | {f(o['test_count']['MAE'])} | {f(o['test_count']['RMSE'])} | "
                     f"{f(o['ablation'][-1]['bins']['>300']['MAE'])} | {f(a)} |")
    return L + [""]


def base_row(name, o):
    cm = o["count_modes"]
    own = cm.get("own")
    oc = o.get("off_class", {})
    mp = (f"{o['own_test_mAP50']:.3f} / {o['own_test_mAP50_95']:.3f}" if "own_test_mAP50" in o else "-")
    bins = (own or cm["all"])["bins"][">300"]["MAE"]
    return (f"| {name} | {f(own and own['test_count']['MAE'])} | {f(own and own['test_count']['RMSE'])} | {f(bins)} | "
            f"{f(own and own['test_count_per_material_conf']['MAE'])} | {f(cm['all']['test_count']['MAE'])} | "
            f"{oc.get('test_ge1', '-')} / {oc.get('test_ge20', '-')} | {f(o['conf_selected_on_val'])} | {mp} | "
            f"{o['GFLOPs']:.1f} | {f(o['fps_end2end'], 1)} |")


def base_table(d):
    rows = [("s640@640（基线 B）", "e0_s640_i640"), ("s640@960", "e0_s640_i960"), ("s1280@1280", "e0_s1280_i1280"),
            ("s640@640 Soft-NMS", "e0_s640_i640_soft"), ("s1280@1280 Soft-NMS", "e0_s1280_i1280_soft"),
            ("E2 同材料 mosaic @640", "e2_samemat_s640"), ("E2 屏蔽损失 @640", "e2_masked_s640"),
            ("E2 屏蔽损失 @960", "e2_masked_s640_i960"),
            ("基线 B 种子 1 @640", "exp1_s640_seed1"), ("E2 屏蔽损失 种子 1 @640", "e2_masked_s640_seed1")]
    L = ["## 新口径基准表（测试集 519 张，2048 版原图，按本类计数）", "",
         "| 模型@推理 | 本类 MAE | 本类 RMSE | >300 组 MAE | 本类 MAE（分材料阈值） | 全部框 MAE | 别类框图数 ≥1 / ≥20 | 阈值 | mAP50 / 50-95（自算） | GFLOPs | FPS |",
         "| --- " * 11 + "|"]
    for lab, n in rows:
        o = load(d, n)
        if o:
            L.append(base_row(lab, o))
    return L + ["", "mAP 为自算（conf ≥ 0.05，与 Ultralytics 同一匹配和 AP 函数），画面里没标的别类材料会算成误检。", ""]


def e1_table(d):
    cols = [("单材料", "e1_{m}_s640"), ("联合 A（单类）", "e1m_jointA_{m}"), ("联合 B（3 类）", "e1m_jointB_{m}"),
            ("B + 同材料 mosaic", "e1m_samemat_{m}"), ("B + 屏蔽损失", "e1m_masked_{m}")]
    have = [(c, t) for c, t in cols if any(load(d, t.format(m=m)) for m in MATS)]
    if not have:
        return []
    L = ["## E1 / E2：联合模型 vs 单材料模型（每种材料只在自己的验证/测试图上评测、选阈值）", "",
         "每格：MAE / RMSE，括号里 AP50（自算）。单材料与联合 A 只能按全部框计数；联合 B 系列按本类计数。", "",
         "| 材料 | " + " | ".join(c for c, _ in have) + " |", "| --- " * (1 + len(have)) + "|"]
    tot = {c: [] for c, _ in have}
    for m in MATS:
        cells = []
        for c, t in have:
            o = load(d, t.format(m=m))
            if not o:
                cells.append("-")
                continue
            tc = o["test_count"]
            ap = o.get("own_test_AP50_by_class", {})
            ap = ap.get(m, next(iter(ap.values()), None)) if ap else None
            cells.append(f"{tc['MAE']:.2f} / {tc['RMSE']:.2f} ({f(ap, 3)})")
            tot[c].append((tc["n"], tc["MAE"], o["params_M"], o["GFLOPs"]))
        L.append(f"| {ZH[m]} | " + " | ".join(cells) + " |")
    cells, cost = [], []
    for c, t in have:
        v = tot[c]
        if len(v) == 3:
            n = sum(x[0] for x in v)
            cells.append(f"{sum(x[0] * x[1] for x in v) / n:.2f}")
            k = 3 if c == "单材料" else 1  # 单材料要三个模型
            cost.append(f"{v[0][2] * k:.1f} M / {v[0][3] * k:.1f}")
        else:
            cells.append("-"), cost.append("-")
    L += ["| 三种材料合计 MAE | " + " | ".join(cells) + " |", "| 合计参数量 / GFLOPs | " + " | ".join(cost) + " |", ""]
    return L


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="outputs/eval")
    a = ap.parse_args()
    print("\n".join(["# E0–E2 结果汇总", ""] + iou_table(a.dir) + base_table(a.dir) + e1_table(a.dir)))


if __name__ == "__main__":
    main()

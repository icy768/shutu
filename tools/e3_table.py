"""第三轮（E3）汇总表：python tools/e3_table.py --dir upload/server_results7 > results/e3/e3_tables.md"""
import argparse
import json
from pathlib import Path

MATS = ["rebar", "steel_pipe", "square_tube"]
ZH = {"rebar": "钢筋", "steel_pipe": "圆钢管", "square_tube": "方钢管"}


def f(x, n=2):
    return "-" if x is None else f"{x:.{n}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="upload/server_results7")
    a = ap.parse_args()
    d = Path(a.dir)
    ev = lambda n: json.loads((d / "outputs/eval" / f"{n}.json").read_text(encoding="utf-8")) \
        if (d / "outputs/eval" / f"{n}.json").exists() else None
    pk = lambda r: json.loads((d / "runs" / r / "pick_ckpt.json").read_text(encoding="utf-8")) \
        if (d / "runs" / r / "pick_ckpt.json").exists() else None

    L = ["# 第三轮实验汇总（RTX 3090，PyTorch 2.4，Ultralytics 8.4.220）", "",
         "统一规则：关早停，每 5 轮存权重，候选 = best、last、最后 20 轮的 epochN，在验证集上按本类计数 MAE（640 推理）选权重。",
         "评测：2048 版原图，NMS IoU 0.5，max_det 5000，阈值在验证集上选，按本类计数。所有模型 seed 0 单次训练。", "",
         "## 选权重", "", "| run | 轮数 | 选中 | 验证 MAE | 候选间极差 |", "| --- | --- | --- | --- | --- |"]
    runs = ["r100_jointB_s640", "r200_jointB_s640", "e3_samemat_e100", "e3_maskedv2_e100", "r200_p2_s640"] + \
           [f"r100_single_{m}_s640" for m in MATS]
    for r in runs:
        p = pk(r)
        if p:
            L.append(f"| {r} | {p['epochs']} | {p['selected']} | {p['selected_val_MAE']:.3f} | {p['spread']:.3f} |")

    L += ["", "## 联合模型（测试集 519 张，本类计数）", "",
          "| 模型 | 推理 | 验证 MAE | 测试 MAE | 测试 RMSE | 分材料阈值 MAE | >300 组 MAE | 错类率（测试） | 有别类框的测试图 | mAP50 / 50-95（自算） | GFLOPs | FPS |",
          "| --- " * 12 + "|"]
    rows = [("联合 B，100 轮", "r100_jointB_s640"), ("联合 B，200 轮", "r200_jointB_s640"),
            ("+ 同材料 mosaic，100 轮", "e3_samemat_e100"), ("+ 同材料 mosaic + 屏蔽损失 v2，100 轮", "e3_maskedv2_e100"),
            ("P2，200 轮", "r200_p2_s640")]
    for lab, r in rows:
        for s in (640, 960):
            o = ev(f"{r}_i{s}")
            if not o:
                continue
            cm = o["count_modes"]["own"]
            wc = o.get("wrong_class", {}).get("test", {})
            L.append(f"| {lab} | {s} | {f(o['val_count']['MAE'])} | {f(o['test_count']['MAE'])} | {f(o['test_count']['RMSE'])} | "
                     f"{f(cm['test_count_per_material_conf']['MAE'])} | {f(cm['bins']['>300']['MAE'])} | "
                     f"{f(wc.get('rate', 0) * 100, 3)}% | {o['off_class']['test_ge1']} | "
                     f"{f(o.get('own_test_mAP50'), 3)} / {f(o.get('own_test_mAP50_95'), 3)} | {o['GFLOPs']:.1f} | {o['fps_end2end']:.1f} |")

    for s in (640, 960):
        L += ["", f"## 联合 vs 单材料（{s} 推理；每种材料只在自己的验证/测试图上选阈值、评测）", "",
              "每格：测试 MAE / RMSE（自算 AP50）。单材料模型按全部框计数，联合模型按本类计数。", "",
              "| 材料 | 单材料（100 轮） | 联合 B（100 轮） | + 同材料 mosaic | + 屏蔽损失 v2 |", "| --- | --- | --- | --- | --- |"]
        cols = [("r100_single_{m}_i%d" % s), ("r100_jointB_s640_m_{m}_i%d" % s), ("e3_samemat_e100_m_{m}_i%d" % s),
                ("e3_maskedv2_e100_m_{m}_i%d" % s)]
        tot = [[] for _ in cols]
        for m in MATS:
            cells = []
            for k, c in enumerate(cols):
                o = ev(c.format(m=m))
                if not o:
                    cells.append("-")
                    continue
                ap50 = o.get("own_test_AP50_by_class", {})
                ap50 = ap50.get(m, next(iter(ap50.values()), None)) if ap50 else None
                tc = o["test_count"]
                cells.append(f"{tc['MAE']:.2f} / {tc['RMSE']:.2f}（{f(ap50, 3)}）")
                tot[k].append((tc["n"], tc["MAE"], o["params_M"], o["GFLOPs"]))
            L.append(f"| {ZH[m]} | " + " | ".join(cells) + " |")
        cells, cost = [], []
        for k, v in enumerate(tot):
            if len(v) == 3:
                n = sum(x[0] for x in v)
                cells.append(f"{sum(x[0] * x[1] for x in v) / n:.2f}")
                mul = 3 if k == 0 else 1
                cost.append(f"{v[0][2] * mul:.1f} M / {v[0][3] * mul:.1f}")
            else:
                cells.append("-"), cost.append("-")
        L += ["| 三种材料合计 MAE | " + " | ".join(cells) + " |", "| 参数量 / GFLOPs 合计 | " + " | ".join(cost) + " |"]
    print("\n".join(L) + "\n")


if __name__ == "__main__":
    main()

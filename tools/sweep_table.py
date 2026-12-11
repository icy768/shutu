"""把一组评测 json（实验四推理分辨率扫描、实验五 SAHI 切片）汇总成一张表。

python tools/sweep_table.py outputs/eval/exp4_*.json > outputs/eval/exp4_sweep.md
python tools/sweep_table.py outputs/eval/exp5_*.json > outputs/eval/exp5_sahi.md

有自算 mAP（own_*，conf ≥ 0.05）时优先用自算，保证整图与切片同口径；表头会注明。
"""
import json
import sys
from pathlib import Path


def setting(o):
    s = o.get("slice")
    if not s:
        return f"整图 {o['imgsz']}"
    return f"切片 {s['size']}，长边 {s['long'] or '原图'}" + (f" + 整图 {s['full_imgsz']}" if s["full_imgsz"] else "")


def main():
    objs = [json.loads(Path(f).read_text(encoding="utf-8")) for f in sys.argv[1:]]
    objs = [o for o in objs if "ablation" in o]
    own = all("own_test_mAP50" in o for o in objs)
    p = "own_" if own else ""
    head = ("| 权重 | 推理方式 | test mAP50 | mAP50-95 | steel_pipe AP50 | 阈值 | MAE | RMSE | >300 组 MAE | "
            "MAE@0.25 | RMSE@0.25 | 最差图 真值/预测 | 单次 GFLOPs | 块数/图 | 显存峰值 GB | FPS |")
    rows = []
    for o in objs:
        w = Path(o["weights"]).parts[-3] if "runs" in o["weights"] else Path(o["weights"]).stem
        big = o["ablation"][-1]["bins"].get(">300", {}).get("MAE")
        c25 = o["test_count_at_0.25"]
        ap = o.get(p + "test_AP50_by_class", {}).get("steel_pipe")
        ol = o["outlier"]
        key = (w, 1 if o.get("slice") else 0, o.get("slice", {}).get("long", 0), o["imgsz"],
               o.get("slice", {}).get("full_imgsz", 0))
        rows.append((key, "| {} | {} | {:.3f} | {:.3f} | {} | {:.2f} | {:.2f} | {:.2f} | {} | {:.2f} | {:.2f} | "
                     "{} {}/{} | {:.1f} | {} | {} | {:.1f} |".format(
                         w, setting(o), o[p + "test_mAP50"], o[p + "test_mAP50_95"], "-" if ap is None else f"{ap:.3f}",
                         o["conf_selected_on_val"], o["test_count"]["MAE"], o["test_count"]["RMSE"],
                         "-" if big is None else f"{big:.2f}", c25["MAE"], c25["RMSE"],
                         ol["img"].rsplit(".", 1)[0], ol["gt"], ol["pred"], o["GFLOPs"],
                         f"{o['tiles_per_img']:.1f}" if "tiles_per_img" in o else "-",
                         f"{o['peak_mem_GB']:.2f}" if "peak_mem_GB" in o else "-", o["fps_end2end"])))
    rows.sort(key=lambda r: r[0])
    print("# 推理设置对比（测试集 519 张，验证集选阈值，max_det 5000）\n")
    print(head)
    print("|" + " --- |" * (head.count("|") - 1))
    for r in rows:
        print(r[1])
    print("\n" + ("mAP 为自算（Ultralytics 同一匹配与 AP 函数，预测收集到 conf ≥ 0.05，略低于官方 val）。" if own else
                  "mAP 为 Ultralytics 官方 val。") +
          "MAE@0.25 / RMSE@0.25：固定 conf 0.25（max_det 5000）。单次 GFLOPs：切片时为单块（不含整图那一次）。"
          "显存峰值：预测阶段 torch 分配器峰值。FPS 为 batch 1 端到端（含读 2048 图、切片与合并），同一台 3090。")


if __name__ == "__main__":
    main()

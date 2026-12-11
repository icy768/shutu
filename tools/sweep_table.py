"""把实验四（推理分辨率扫描）各评测 json 汇总成一张表。

python tools/sweep_table.py outputs/eval/exp4_*.json > outputs/eval/exp4_sweep.md
"""
import json
import sys
from pathlib import Path

HEAD = ("| 权重 | 推理 imgsz | test mAP50 | mAP50-95 | steel_pipe AP50 | 阈值 | MAE | RMSE | >300 组 MAE | "
        "MAE@0.25 | RMSE@0.25 | 最差图 真值/预测 | GFLOPs | FPS |")


def main():
    rows = []
    for f in sys.argv[1:]:
        o = json.loads(Path(f).read_text(encoding="utf-8"))
        if "ablation" not in o:
            continue
        w = Path(o["weights"]).parts[-3] if "runs" in o["weights"] else Path(o["weights"]).stem
        final = o["ablation"][-1]
        big = final["bins"].get(">300", {}).get("MAE")
        c25 = o["test_count_at_0.25"]
        ap = o.get("test_AP50_by_class", {}).get("steel_pipe")
        ol = o["outlier"]
        rows.append((w, o["imgsz"], "| {} | {} | {:.3f} | {:.3f} | {} | {:.2f} | {:.2f} | {:.2f} | {} | {:.2f} | {:.2f} | "
                     "{} {}/{} | {:.1f} | {:.1f} |".format(
                         w, o["imgsz"], o["test_mAP50"], o["test_mAP50_95"], "-" if ap is None else f"{ap:.3f}",
                         o["conf_selected_on_val"], o["test_count"]["MAE"], o["test_count"]["RMSE"],
                         "-" if big is None else f"{big:.2f}", c25["MAE"], c25["RMSE"],
                         ol["img"].rsplit(".", 1)[0], ol["gt"], ol["pred"], o["GFLOPs"], o["fps_end2end"])))
    rows.sort()
    print("# 实验四：推理分辨率扫描（测试集 519 张，验证集选阈值，max_det 5000）\n")
    print(HEAD)
    print("|" + " --- |" * (HEAD.count("|") - 1))
    for r in rows:
        print(r[2])
    print("\nMAE@0.25 / RMSE@0.25：固定 conf 0.25（max_det 5000），用来看阈值悖论是否随分辨率缓解。"
          "FPS 为 batch 1 端到端（含读 2048 图），同一台 3090。")


if __name__ == "__main__":
    main()

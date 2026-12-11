#!/bin/bash
# 实验五：SAHI 式切片推理（只评测，不训练）。数据、机器与实验四相同（data/yolo_r2048，同一台 3090）。
#   nohup bash tools/server_sahi.sh > logs/sahi.log 2>&1 &
# 中途崩了重新运行即可：已有 outputs/eval/<name>.json 的跳过。
cd "$(dirname "$0")/.."
mkdir -p logs
CFG=configs/server2048/joint.yaml
[ -f "$CFG" ] || python tools/relocate_data.py --data data/yolo_r2048 --src-configs configs/r2048 \
  --out-configs configs/server2048 || exit 1
S640=runs/exp1_s640/weights/best.pt
S1280=runs/exp2_s1280/weights/best.pt

# 名字|权重|参数。整图基线重跑一遍，为了和切片同口径的自算 mAP 与显存峰值
RUNS=(
  "exp5_s640_i640|$S640|--imgsz 640 --own-map"
  "exp5_s640_i960|$S640|--imgsz 960 --own-map"
  "exp5_s640_i1280|$S640|--imgsz 1280 --own-map"
  "exp5_s1280_i1280|$S1280|--imgsz 1280 --own-map"
  "exp5_s1280_i2048|$S1280|--imgsz 2048 --own-map"
  "exp5_s640_t640_L1280|$S640|--slice 640 --slice-long 1280"
  "exp5_s640_t640_L1280_f640|$S640|--slice 640 --slice-long 1280 --full-imgsz 640"
  "exp5_s640_t640_L2048|$S640|--slice 640 --slice-long 2048"
  "exp5_s640_t640_L2048_f640|$S640|--slice 640 --slice-long 2048 --full-imgsz 640"
  "exp5_s1280_t1280_L2048|$S1280|--slice 1280 --slice-long 2048"
  "exp5_s1280_t1280_L2048_f1280|$S1280|--slice 1280 --slice-long 2048 --full-imgsz 1280"
)

nvidia-smi --query-gpu=name --format=csv,noheader
for r in "${RUNS[@]}"; do
  IFS='|' read -r NAME W ARGS <<< "$r"
  if [ -f "outputs/eval/${NAME}.json" ]; then echo "== skip $NAME (done)"; continue; fi
  echo "== $NAME  $(date)"
  python src/evaluate.py --weights $W --data $CFG --name $NAME $ARGS >> logs/eval_$NAME.log 2>&1 \
    || { echo "!! $NAME 评测失败，看 logs/eval_$NAME.log"; exit 1; }
  sed -n '/## 推理设置/,/^†/p' outputs/eval/${NAME}.md
  grep -E "FPS|GFLOPs|显存|单图最多|切片推理" outputs/eval/${NAME}.md
done

python tools/sweep_table.py outputs/eval/exp5_*.json > outputs/eval/exp5_sahi.md && cat outputs/eval/exp5_sahi.md
tar -cf results_sahi_$(date +%m%d_%H%M).tar outputs/eval/exp5_* logs/sahi.log logs/eval_exp5_*
echo "== ALL DONE $(date)"; ls -lh results_sahi_*.tar

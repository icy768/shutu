#!/bin/bash
# 实验四：推理分辨率扫描（只评测，不训练）。数据用 data/yolo_r2048（val/test 长边预缩 2048 的副本），
# 所有分辨率在同一台 3090、同一份数据上测，保证 MAE–FPS 曲线同口径。
#   bash tools/server_setup.sh   # 新实例先装环境（它会顺带改写 r1280 路径；包里没有 r1280 时报错可忽略）
#   nohup bash tools/server_sweep.sh > logs/sweep.log 2>&1 &
# 中途崩了重新运行即可：已有 outputs/eval/<name>.json 的跳过。
cd "$(dirname "$0")/.."
mkdir -p logs
CFG=configs/server2048/joint.yaml
[ -f "$CFG" ] || python tools/relocate_data.py --data data/yolo_r2048 --src-configs configs/r2048 \
  --out-configs configs/server2048 || exit 1

# 名字 权重 推理分辨率。s640@640、s1280@1280 是锚点（与旧结果对照，验证换数据源不改结论）
RUNS=(
  "exp4_s640_i640   runs/exp1_s640/weights/best.pt  640"
  "exp4_s640_i960   runs/exp1_s640/weights/best.pt  960"
  "exp4_s640_i1280  runs/exp1_s640/weights/best.pt  1280"
  "exp4_s1280_i1280 runs/exp2_s1280/weights/best.pt 1280"
  "exp4_s1280_i1600 runs/exp2_s1280/weights/best.pt 1600"
  "exp4_s1280_i2048 runs/exp2_s1280/weights/best.pt 2048"
)

nvidia-smi --query-gpu=name --format=csv,noheader
for r in "${RUNS[@]}"; do
  read -r NAME W IMGSZ <<< "$r"
  if [ -f "outputs/eval/${NAME}.json" ]; then echo "== skip $NAME (done)"; continue; fi
  echo "== $NAME  $(date)"
  python src/evaluate.py --weights $W --data $CFG --imgsz $IMGSZ --name $NAME >> logs/eval_$NAME.log 2>&1 \
    || { echo "!! $NAME 评测失败，看 logs/eval_$NAME.log"; exit 1; }
  sed -n '/## 推理设置/,/^†/p' outputs/eval/${NAME}.md
  grep -E "FPS|GFLOPs|单图最多" outputs/eval/${NAME}.md
done

python tools/sweep_table.py outputs/eval/exp4_*.json > outputs/eval/exp4_sweep.md && cat outputs/eval/exp4_sweep.md
tar -cf results_sweep_$(date +%m%d_%H%M).tar outputs/eval/exp4_* logs/sweep.log logs/eval_exp4_*
echo "== ALL DONE $(date)"; ls -lh results_sweep_*.tar

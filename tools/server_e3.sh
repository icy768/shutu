#!/bin/bash
# 第三轮实验（一台 RTX 3090）：训练轮数试探 + 修正版屏蔽损失 + P2 复测。
#   nohup bash tools/server_e3.sh > logs/e3.log 2>&1 &
# 统一规则：关早停（patience = epochs），--save-period 5，tools/pick_ckpt.py 在验证集上按本类计数 MAE 选权重 -> selected.pt。
#
# 阶段 1（两条并行）：
#   A：r200_jointB_s640（200 轮）
#   B：r100_jointB_s640（100 轮，同规则重训的基线，与 200 轮同样的候选数，比较才公平）-> 单材料 ×3（100 轮）
#   轮数决定（事先写死，脚本自动判）：r200 选中权重的验证集本类 MAE 比 r100 低 ≥ 0.3 -> E=200，否则 E=100
# 阶段 2：e3_samemat_e$E ‖ e3_maskedv2_e$E；E=200 时再训单材料 ×3（200 轮）
# 阶段 3：r200_p2_s640（显存约 23 GB，单独跑；和 r200_jointB 同为 200 轮，算力预算相同）
# 阶段 4：所有选中权重串行评测（FPS 不受干扰）
# 中途崩了重新运行即可：训练完的跳过（experiments.csv 有记录），没训完的从 last.pt 续训；选权重/评测有结果的跳过。
cd "$(dirname "$0")/.."
mkdir -p logs
IOU=0.5

[ -f configs/server/joint.yaml ] || python tools/relocate_data.py || exit 1
# 2048 版验证/测试图可能还在上传：训练不需要它，选权重和评测前再等（wait2048）。
# 上传完的包在 /hy-tmp/r2048_only.tar，期望 md5 写在 logs/R2048_MD5
wait2048() {
  [ -f configs/server2048/joint.yaml ] && return 0
  echo "== 等 2048 数据 $(date +%T)"
  while true; do
    if [ -s logs/R2048_MD5 ] && [ -f /hy-tmp/r2048_only.tar ] && \
       [ "$(md5sum /hy-tmp/r2048_only.tar | cut -c1-32)" = "$(cat logs/R2048_MD5)" ]; then break; fi
    sleep 60
  done
  ( flock 9; [ -f configs/server2048/joint.yaml ] && exit 0
    tar -xf /hy-tmp/r2048_only.tar && python tools/relocate_data.py --data data/yolo_r2048 \
      --src-configs configs/r2048 --out-configs configs/server2048 ) 9> logs/.r2048.lock || return 1
  echo "== 2048 数据就绪 $(date +%T)"
}

avail=$(awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo)
CACHE=none; [ "$avail" -ge 80 ] && CACHE=ram
echo "MemAvailable ${avail} GB, nproc $(nproc) -> cache=$CACHE"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python -c "import torch, ultralytics; print('torch', torch.__version__, 'ultralytics', ultralytics.__version__)"

J=configs/server/joint.yaml
J2=configs/server2048/joint.yaml
MATS="rebar steel_pipe square_tube"

# train 名字 轮数 数据yaml 其余参数...（其余超参数都是 train.py 默认 = MACO：Adam lr0 1e-4、batch 8、seed 0）
train() {
  local NAME=$1 EP=$2 DATA=$3; shift 3
  if grep -q ",$NAME," experiments.csv 2>/dev/null; then echo "== skip train $NAME"; return 0; fi
  local R=""; [ -f "runs/$NAME/weights/last.pt" ] && R="--resume"
  echo "== train $NAME ($EP 轮) $(date +%T)"
  python src/train.py --data $DATA --model s --name $NAME --imgsz 640 --batch 8 --workers 8 --cache $CACHE \
    --epochs $EP --patience $EP --save-period 5 $R "$@" >> logs/$NAME.log 2>&1 \
    || { echo "!! $NAME 训练失败，看 logs/$NAME.log"; return 1; }
  echo "== trained $NAME $(date +%T)"
}
# pick 名字 数据yaml 其余参数...
pick() {
  local NAME=$1 DATA=$2; shift 2
  wait2048 || return 1
  [ -f runs/$NAME/weights/selected.pt ] && [ -f runs/$NAME/pick_ckpt.json ] && { echo "== skip pick $NAME"; return 0; }
  echo "== pick $NAME $(date +%T)"
  python tools/pick_ckpt.py --run runs/$NAME --data $DATA --iou $IOU "$@" >> logs/pick_$NAME.log 2>&1 \
    || { echo "!! $NAME 选权重失败，看 logs/pick_$NAME.log"; return 1; }
  tail -1 runs/$NAME/pick_ckpt.md
}
# ev 名字 权重 数据yaml 其余参数...
ev() {
  local NAME=$1 W=$2 DATA=$3; shift 3
  [ -f "outputs/eval/$NAME.json" ] && { echo "== skip eval $NAME"; return 0; }
  echo "== eval $NAME $(date +%T)"
  python src/evaluate.py --weights $W --data $DATA --name $NAME --iou $IOU --skip-map "$@" \
    >> logs/eval_$NAME.log 2>&1 || { echo "!! $NAME 评测失败，看 logs/eval_$NAME.log"; return 1; }
  sed -n '/## 计数口径/,/^分材料 MAE/p' outputs/eval/$NAME.md | head -6
}
singles() {  # singles 轮数：先训完三个，再选权重（选权重要等 2048 数据）
  for M in $MATS; do
    train r$1_single_${M}_s640 $1 configs/server/$M.yaml --single-cls --notes "单材料 $M，$1 轮" || return 1
  done
  for M in $MATS; do
    pick r$1_single_${M}_s640 configs/server2048/$M.yaml --single-cls || return 1
  done
}
pack() {
  T=results_e3_$1_$(date +%m%d_%H%M).tar
  tar -cf $T experiments.csv outputs/eval logs runs/*/weights/selected.pt runs/*/results.csv runs/*/args.yaml \
    runs/*/pick_ckpt*.json runs/*/pick_ckpt*.md 2>/dev/null
  echo "== packed $T"; ls -lh $T
}

# ---------- 阶段 1 ----------
laneA1() { train r200_jointB_s640 200 $J --notes "200 轮试探" && pick r200_jointB_s640 $J2; }
laneB1() { train r100_jointB_s640 100 $J --notes "100 轮基线（关早停、统一选权重规则）" && singles 100 && pick r100_jointB_s640 $J2; }
laneA1 & PA=$!; sleep 120; laneB1 & PB=$!
wait $PA; RA=$?; wait $PB; RB=$?
[ $RA -eq 0 ] && [ $RB -eq 0 ] || { echo "!! 阶段 1 有失败"; exit 1; }

if [ -n "$E_FORCE" ]; then E=$E_FORCE; echo "== 轮数由人工指定：E=$E"; else
E=$(python - <<'EOF'
import json
a = json.load(open("runs/r100_jointB_s640/pick_ckpt.json"))["selected_val_MAE"]
b = json.load(open("runs/r200_jointB_s640/pick_ckpt.json"))["selected_val_MAE"]
print(200 if a - b >= 0.3 else 100)
EOF
)
echo "== 轮数决定：E=$E（验证集本类 MAE：$(python -c "import json;print('r100', round(json.load(open('runs/r100_jointB_s640/pick_ckpt.json'))['selected_val_MAE'],3), 'r200', round(json.load(open('runs/r200_jointB_s640/pick_ckpt.json'))['selected_val_MAE'],3))")）"
fi
echo "$E" > logs/EPOCHS

# ---------- 阶段 2 ----------
laneA2() { train e3_samemat_e$E $E $J --samemat-mosaic --notes "对照：同材料 mosaic" && pick e3_samemat_e$E $J2; }
laneB2() { train e3_maskedv2_e$E $E $J --samemat-mosaic --masked-cls-v2 --notes "修正版屏蔽损失" && pick e3_maskedv2_e$E $J2; }
laneA2 & PA=$!; sleep 120; laneB2 & PB=$!
wait $PA; RA=$?; wait $PB; RB=$?
[ $RA -eq 0 ] && [ $RB -eq 0 ] || { echo "!! 阶段 2 有失败"; exit 1; }
if [ "$E" = "200" ]; then
  train r200_single_rebar_s640 200 configs/server/rebar.yaml --single-cls --notes "单材料 rebar，200 轮" & PA=$!; sleep 120
  ( train r200_single_steel_pipe_s640 200 configs/server/steel_pipe.yaml --single-cls --notes "单材料 steel_pipe，200 轮" && \
    train r200_single_square_tube_s640 200 configs/server/square_tube.yaml --single-cls --notes "单材料 square_tube，200 轮" ) & PB=$!
  wait $PA || exit 1; wait $PB || exit 1
  for M in $MATS; do pick r200_single_${M}_s640 configs/server2048/$M.yaml --single-cls || exit 1; done
fi

# ---------- 阶段 3：P2（单独占卡）----------
if ! grep -q ",r200_p2_s640," experiments.csv 2>/dev/null; then
  R=""; [ -f runs/r200_p2_s640/weights/last.pt ] && R="--resume"
  echo "== train r200_p2_s640 $(date +%T)"
  python src/train.py --data $J --model configs/models/yolo11s-p2.yaml --pretrained weights/yolo11s.pt \
    --name r200_p2_s640 --imgsz 640 --batch 8 --workers 8 --cache $CACHE --epochs 200 --patience 200 --save-period 5 \
    $R --notes "P2 复测 200 轮" >> logs/r200_p2_s640.log 2>&1 || { echo "!! P2 训练失败"; exit 1; }
fi
pick r200_p2_s640 $J2 || exit 1
pack train

# ---------- 阶段 4：评测（串行）----------
for S in 640 960; do
  for R in r100_jointB_s640 r200_jointB_s640 e3_samemat_e$E e3_maskedv2_e$E r200_p2_s640; do
    ev ${R}_i$S runs/$R/weights/selected.pt $J2 --imgsz $S --own-map || exit 1
  done
  # 联合 vs 单材料：每种材料只在自己的验证/测试图上选阈值、评测
  for M in $MATS; do
    ev r${E}_single_${M}_i${S} runs/r${E}_single_${M}_s640/weights/selected.pt configs/server2048/$M.yaml \
      --imgsz $S --single-cls --count-mode all --own-map || exit 1
    for R in r${E}_jointB_s640 e3_samemat_e$E e3_maskedv2_e$E; do
      ev ${R}_m_${M}_i$S runs/$R/weights/selected.pt configs/server2048/$M.yaml --imgsz $S --own-map || exit 1
    done
  done
done
pack main
echo "== MAIN DONE $(date)"
echo "== ALL DONE $(date)"

#!/bin/bash
# E0 基准重算 + E1 单材料 / 单类联合模型 + E2 同材料 mosaic / 类别屏蔽损失（一台 RTX 3090）。
#   IOU=0.7 nohup bash tools/server_e012.sh > logs/e012.log 2>&1 &
# 可选环境变量：
#   IOU     NMS IoU（E0 在验证集上定的值）。不给就先训练，评测前等 logs/IOU 文件出现（echo 0.7 > logs/IOU）
#   SOFT    Soft-NMS σ，给了就再跑两组 Soft-NMS 基准（只为同机 FPS）；也可写在 logs/SOFT
#   LANES   同时训练几个模型（默认 2；s640 batch 8 只占约 10 GB 显存）
#   SEEDS   =1 时最后再用 seed 1 重训基线 B 和 E2 主实验，看差距是否稳定
# 中途崩了重新运行即可：训练完的跳过（experiments.csv 有记录），没训完的从 last.pt 续训；评测有 json 的跳过。
cd "$(dirname "$0")/.."
mkdir -p logs
LANES=${LANES:-2}

[ -f configs/server/joint.yaml ] || python tools/relocate_data.py || exit 1
[ -f configs/server2048/joint.yaml ] || python tools/relocate_data.py --data data/yolo_r2048 \
  --src-configs configs/r2048 --out-configs configs/server2048 || exit 1

avail=$(awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo)
CACHE=none; [ "$avail" -ge 80 ] && CACHE=ram   # 与 exp1_s640 基线相同（内存够就 ram）
echo "MemAvailable ${avail} GB, nproc $(nproc) -> cache=$CACHE, lanes=$LANES, IOU=${IOU:-待定}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

# train 名字 数据yaml 其余参数...（MACO 超参数都是 train.py 默认值：Adam lr0 1e-4、batch 8、100 轮、seed 0）
train() {
  local NAME=$1 DATA=$2; shift 2
  if grep -q ",$NAME," experiments.csv 2>/dev/null; then echo "== skip train $NAME"; return 0; fi
  local R=""; [ -f "runs/$NAME/weights/last.pt" ] && R="--resume"
  echo "== train $NAME $(date +%T)"
  python src/train.py --data $DATA --model s --name $NAME --imgsz 640 --batch 8 --workers 8 --cache $CACHE \
    $R "$@" >> logs/$NAME.log 2>&1 || { echo "!! $NAME 训练失败，看 logs/$NAME.log"; return 1; }
  echo "== trained $NAME $(date +%T)"
}
# ev 名字 权重 数据yaml 其余参数...
ev() {
  local NAME=$1 W=$2 DATA=$3; shift 3
  [ -f "outputs/eval/$NAME.json" ] && { echo "== skip eval $NAME"; return 0; }
  echo "== eval $NAME $(date +%T)"
  python src/evaluate.py --weights $W --data $DATA --name $NAME --iou $IOU --skip-map --own-map "$@" \
    >> logs/eval_$NAME.log 2>&1 || { echo "!! $NAME 评测失败，看 logs/eval_$NAME.log"; return 1; }
  sed -n '/## 计数口径/,/^分材料 MAE/p' outputs/eval/$NAME.md | head -8
}
pack() {
  T=results_e012_$1_$(date +%m%d_%H%M).tar
  # runs/e* 也会匹配 exp1_*/exp2_*（含换种子的 exp1_s640_seed1）
  tar -cf $T experiments.csv outputs/eval logs runs/e*/weights/best.pt runs/e*/results.csv runs/e*/args.yaml
  echo "== packed $T"; ls -lh $T
}

J=configs/server/joint.yaml
J2=configs/server2048/joint.yaml
laneA() {  # E1：单材料 ×3 + 单类联合
  train e1_jointA_s640 $J --single-cls --notes "E1 A套：三类合并、单类" || return 1
  for M in rebar steel_pipe square_tube; do
    train e1_${M}_s640 configs/server/$M.yaml --single-cls --notes "E1 单材料：$M" || return 1
  done
}
laneB() {  # E2：先只改 mosaic（消融），再加屏蔽损失
  train e2_samemat_s640 $J --samemat-mosaic --notes "E2 消融：只加同材料 mosaic" || return 1
  train e2_masked_s640 $J --samemat-mosaic --masked-cls --notes "E2 主实验" || return 1
}

# ---------- 训练（并行 LANES 条）----------
if [ "$LANES" -ge 2 ]; then
  laneA & PA=$!; sleep 120; laneB & PB=$!
  wait $PA; RA=$?; wait $PB; RB=$?
  [ $RA -eq 0 ] && [ $RB -eq 0 ] || { echo "!! 训练有失败"; exit 1; }
else
  laneA || exit 1; laneB || exit 1
fi

# ---------- 评测（训练全部结束后串行跑，FPS 不受干扰）----------
if [ -z "$IOU" ]; then
  echo "== 等 logs/IOU $(date +%T)"
  while [ ! -s logs/IOU ]; do sleep 30; done
  IOU=$(cat logs/IOU)
fi
[ -z "$SOFT" ] && [ -s logs/SOFT ] && SOFT=$(cat logs/SOFT)
echo "== IOU=$IOU SOFT=${SOFT:-none}"
S640=runs/exp1_s640/weights/best.pt
S1280=runs/exp2_s1280/weights/best.pt
ev e0_s640_i640   $S640  $J2 --imgsz 640  || exit 1
ev e0_s640_i960   $S640  $J2 --imgsz 960  || exit 1
ev e0_s1280_i1280 $S1280 $J2 --imgsz 1280 || exit 1
if [ -n "$SOFT" ]; then
  ev e0_s640_i640_soft   $S640  $J2 --imgsz 640  --soft-nms $SOFT || exit 1
  ev e0_s1280_i1280_soft $S1280 $J2 --imgsz 1280 --soft-nms $SOFT || exit 1
fi
for M in rebar steel_pipe square_tube; do
  ev e1_${M}_s640 runs/e1_${M}_s640/weights/best.pt configs/server2048/$M.yaml --imgsz 640 --single-cls || exit 1
done
ev e1_jointA_s640  runs/e1_jointA_s640/weights/best.pt  $J2 --imgsz 640 --single-cls || exit 1
ev e2_samemat_s640 runs/e2_samemat_s640/weights/best.pt $J2 --imgsz 640 || exit 1
ev e2_masked_s640  runs/e2_masked_s640/weights/best.pt  $J2 --imgsz 640 || exit 1
ev e2_masked_s640_i960 runs/e2_masked_s640/weights/best.pt $J2 --imgsz 960 || exit 1
# 联合模型在每种材料自己的验证/测试图上单独评测：AP50 与单材料模型同口径（不混入别的材料图里的误检）
for M in rebar steel_pipe square_tube; do
  ev e1m_jointB_$M  $S640 configs/server2048/$M.yaml --imgsz 640 || exit 1
  ev e1m_jointA_$M  runs/e1_jointA_s640/weights/best.pt configs/server2048/$M.yaml --imgsz 640 --single-cls || exit 1
  ev e1m_samemat_$M runs/e2_samemat_s640/weights/best.pt configs/server2048/$M.yaml --imgsz 640 || exit 1
  ev e1m_masked_$M  runs/e2_masked_s640/weights/best.pt configs/server2048/$M.yaml --imgsz 640 || exit 1
done
pack main
echo "== MAIN DONE $(date)"

# ---------- 可选：换种子重训基线 B 和 E2 主实验 ----------
if [ "$SEEDS" = "1" ]; then
  if [ "$LANES" -ge 2 ]; then
    train exp1_s640_seed1 $J --seed 1 --notes "基线 B 换种子" & PA=$!; sleep 120
    train e2_masked_s640_seed1 $J --seed 1 --samemat-mosaic --masked-cls --notes "E2 主实验换种子" & PB=$!
    wait $PA || exit 1; wait $PB || exit 1
  else
    train exp1_s640_seed1 $J --seed 1 --notes "基线 B 换种子" || exit 1
    train e2_masked_s640_seed1 $J --seed 1 --samemat-mosaic --masked-cls --notes "E2 主实验换种子" || exit 1
  fi
  ev exp1_s640_seed1      runs/exp1_s640_seed1/weights/best.pt      $J2 --imgsz 640 || exit 1
  ev e2_masked_s640_seed1 runs/e2_masked_s640_seed1/weights/best.pt $J2 --imgsz 640 || exit 1
  pack seeds
fi
echo "== ALL DONE $(date)"

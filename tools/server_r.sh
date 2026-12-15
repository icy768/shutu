#!/bin/bash
# 方法部件与对比实验（R1 门控 ECA、R2 WIoU v3、R4 YOLO11m、R5 YOLO26s、R6 RT-DETR-l、R8 topk 5/15），一台 RTX 3090。
#   nohup bash tools/server_r.sh > logs/r.log 2>&1 &
# 统一规则（与第三轮相同）：100 轮，关早停，每 5 轮存权重，tools/pick_ckpt.py 在验证集上按本类计数 MAE（640）选权重；
# 640 与 960 推理评测；2048 版原图；NMS IoU 0.5；max_det 5000。基线是第三轮的 r100_jointB_s640（不重训）。
# 阶段 1：两条并行（s 级模型约 10 GB）。阶段 1.5：RT-DETR 测速（1 轮、10% 数据，写 logs/rtdetr_timing.txt）。
# 阶段 2：RT-DETR 训满 100 轮（只在 RTDETR=1 时）。阶段 3：串行评测。
# 中途崩了重新运行即可：训练完的跳过，没训完的从 last.pt 续训；选权重/评测有结果的跳过。
cd "$(dirname "$0")/.."
mkdir -p logs
IOU=0.5
E=100
RTDETR=${RTDETR:-0}

[ -f configs/server/joint.yaml ] || python tools/relocate_data.py || exit 1
[ -f configs/server2048/joint.yaml ] || python tools/relocate_data.py --data data/yolo_r2048 \
  --src-configs configs/r2048 --out-configs configs/server2048 || exit 1
avail=$(awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo)
CACHE=none; [ "$avail" -ge 80 ] && CACHE=ram
echo "MemAvailable ${avail} GB -> cache=$CACHE; $(cat PACKED_FROM.txt 2>/dev/null)"
python -c "import torch, ultralytics; print('torch', torch.__version__, 'ultralytics', ultralytics.__version__)"
J=configs/server/joint.yaml
J2=configs/server2048/joint.yaml

# 预训练权重可能还在上传：/hy-tmp/weights_r.tar 的 md5 与 logs/WEIGHTS_MD5 一致后解压（含 yolo11m/yolo26s/rtdetr-l）
need_weights() {
  [ -f weights/yolo26s.pt ] && [ -f weights/yolo11m.pt ] && [ -f weights/rtdetr-l.pt ] && return 0
  echo "== 等预训练权重上传 $(date +%T)"
  while true; do
    if [ -s logs/WEIGHTS_MD5 ] && [ -f /hy-tmp/weights_r.tar ] &&        [ "$(md5sum /hy-tmp/weights_r.tar | cut -c1-32)" = "$(cat logs/WEIGHTS_MD5)" ]; then break; fi
    sleep 60
  done
  ( flock 9; [ -f weights/rtdetr-l.pt ] || tar -xf /hy-tmp/weights_r.tar -C /hy-tmp ) 9> logs/.weights.lock
  echo "== 预训练权重就绪 $(date +%T)"
}

# train 名字 其余参数...（全部 100 轮、640、batch 8、MACO 超参数）
train() {
  local NAME=$1; shift
  if grep -q ",$NAME," experiments.csv 2>/dev/null; then echo "== skip train $NAME"; return 0; fi
  local R=""; [ -f "runs/$NAME/weights/last.pt" ] && R="--resume"
  echo "== train $NAME $(date +%T)"
  python src/train.py --data $J --name $NAME --imgsz 640 --batch 8 --workers 8 --cache $CACHE \
    --epochs $E --patience $E --save-period 5 $R "$@" >> logs/$NAME.log 2>&1 \
    || { echo "!! $NAME 训练失败，看 logs/$NAME.log"; return 1; }
  echo "== trained $NAME $(date +%T)"
}
pick() {
  local NAME=$1; shift
  [ -f runs/$NAME/weights/selected.pt ] && [ -f runs/$NAME/pick_ckpt.json ] && { echo "== skip pick $NAME"; return 0; }
  echo "== pick $NAME $(date +%T)"
  python tools/pick_ckpt.py --run runs/$NAME --data $J2 --iou $IOU "$@" >> logs/pick_$NAME.log 2>&1 \
    || { echo "!! $NAME 选权重失败"; return 1; }
  tail -1 runs/$NAME/pick_ckpt.md
}
ev() {
  local NAME=$1 W=$2; shift 2
  [ -f "outputs/eval/$NAME.json" ] && { echo "== skip eval $NAME"; return 0; }
  echo "== eval $NAME $(date +%T)"
  python src/evaluate.py --weights $W --data $J2 --name $NAME --iou $IOU --skip-map --own-map "$@" \
    >> logs/eval_$NAME.log 2>&1 || { echo "!! $NAME 评测失败"; return 1; }
  sed -n '/## 计数口径/,/^分材料 MAE/p' outputs/eval/$NAME.md | head -6
}
pack() {
  T=results_r_$1_$(date +%m%d_%H%M).tar
  tar -cf $T experiments.csv outputs/eval logs runs/*/weights/selected.pt runs/*/results.csv runs/*/args.yaml \
    runs/*/pick_ckpt*.json runs/*/pick_ckpt*.md 2>/dev/null
  echo "== packed $T"; ls -lh $T
}

# ---------- 阶段 1：两条并行 ----------
lane1() {
  train r1_eca_s640 --model configs/models/yolo11s-eca.yaml --pretrained weights/yolo11s.pt --remap-head 23:26 \
    --notes "R1 门控 ECA" && pick r1_eca_s640 || return 1
  train r2_wiou_s640 --model s --wiou-v3 --notes "R2 WIoU v3" && pick r2_wiou_s640 || return 1
  train r8_topk5_s640 --model s --tal-topk 5 --notes "R8 topk 5" && pick r8_topk5_s640 || return 1
}
lane2() {  # 先跑只要 yolo11s.pt 的，给预训练权重上传留时间
  train r8_topk15_s640 --model s --tal-topk 15 --notes "R8 topk 15" && pick r8_topk15_s640 || return 1
  need_weights || return 1
  train r5_yolo26s --model weights/yolo26s.pt --notes "R5 YOLO26s（Adam）" && pick r5_yolo26s --nms-free || return 1
  train r4_yolo11m --model m --notes "R4 YOLO11m" && pick r4_yolo11m || return 1
}
lane1 & PA=$!; sleep 120; lane2 & PB=$!
wait $PA; RA=$?; wait $PB; RB=$?
[ $RA -eq 0 ] && [ $RB -eq 0 ] || { echo "!! 阶段 1 有失败"; exit 1; }
pack train1

# ---------- 阶段 1.5：RT-DETR 测速（单独占卡） ----------
need_weights
if [ ! -s logs/rtdetr_timing.txt ]; then
  echo "== RT-DETR 测速 $(date +%T)"
  rm -rf runs/_rtdetr_timing
  python src/train.py --data $J --model configs/models/rtdetr-l-q1500.yaml --pretrained weights/rtdetr-l.pt \
    --name _rtdetr_timing --imgsz 640 --batch 8 --workers 8 --cache $CACHE --epochs 1 --patience 1 --fraction 0.1 \
    >> logs/_rtdetr_timing.log 2>&1
  python - <<'EOF' | tee logs/rtdetr_timing.txt
import csv
r = list(csv.DictReader(open("runs/_rtdetr_timing/results.csv")))
t = float(r[-1]["time"])
row = [l for l in open("experiments.csv", encoding="utf-8-sig") if ",_rtdetr_timing," in l]
vram = row[-1].split(",")[15] if row else "?"
print(f"RT-DETR-l（1500 查询）batch 8：10% 数据 1 轮 {t:.0f} s（含验证），峰值显存 {vram} GB；"
      f"粗估 100 轮 ≈ {t * 10 * 100 / 3600:.1f} h（验证占比按同比例放大，偏保守）")
EOF
  rm -rf runs/_rtdetr_timing
  python - <<'EOF'
rows = [l for l in open("experiments.csv", encoding="utf-8-sig") if ",_rtdetr_timing," not in l]
open("experiments.csv", "w", encoding="utf-8-sig").write("".join(rows))
EOF
fi

# ---------- 阶段 2：RT-DETR（单独占卡）----------
if [ "$RTDETR" = "1" ]; then
  train r6_rtdetr_l --model configs/models/rtdetr-l-q1500.yaml --pretrained weights/rtdetr-l.pt \
    --notes "R6 RT-DETR-l，1500 查询" && pick r6_rtdetr_l || exit 1
fi

# ---------- 阶段 3：评测（串行）----------
for S in 640 960; do
  for R in r1_eca_s640 r2_wiou_s640 r8_topk5_s640 r8_topk15_s640 r4_yolo11m; do
    ev ${R}_i$S runs/$R/weights/selected.pt --imgsz $S || exit 1
  done
  ev r5_yolo26s_nmsfree_i$S runs/r5_yolo26s/weights/selected.pt --imgsz $S --nms-free || exit 1
  ev r5_yolo26s_nms_i$S runs/r5_yolo26s/weights/selected.pt --imgsz $S || exit 1   # 参考：同一权重走一对多头 + NMS
  [ "$RTDETR" = "1" ] && { ev r6_rtdetr_l_i$S runs/r6_rtdetr_l/weights/selected.pt --imgsz $S || exit 1; }
done
pack main
echo "== MAIN DONE $(date)"
echo "== ALL DONE $(date)"

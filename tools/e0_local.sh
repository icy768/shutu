#!/bin/bash
# E0 第一步：NMS IoU 扫描 + Soft-NMS（只看验证集选值；本机 4050 跑，精度与 3090 只差约 0.01 MAE）
cd "$(dirname "$0")/.."
PY=${PY:-python}
CFG=${CFG:-configs/r2048/joint.yaml}
W640=${W640:-runs/exp1_s640/weights/best.pt}
W1280=${W1280:-runs/exp2_s1280/weights/best.pt}
mkdir -p logs
run() { NAME=$1; shift; [ -f outputs/eval/$NAME.json ] && { echo "skip $NAME"; return; }
  echo "== $NAME $(date +%T)"; $PY src/evaluate.py --data $CFG --skip-map --name $NAME "$@" > logs/$NAME.log 2>&1 || echo "!! $NAME failed"; }
for IOU in 0.5 0.6 0.7 0.8; do
  run e0_s640_i640_iou$IOU   --weights $W640  --imgsz 640  --iou $IOU
  run e0_s1280_i1280_iou$IOU --weights $W1280 --imgsz 1280 --iou $IOU
done
for SIG in 0.3 0.5 0.7; do
  run e0_s640_i640_soft$SIG   --weights $W640  --imgsz 640  --soft-nms $SIG
  run e0_s1280_i1280_soft$SIG --weights $W1280 --imgsz 1280 --soft-nms $SIG
done
echo "== E0 local DONE $(date +%T)"

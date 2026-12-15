#!/bin/bash
# R4b：YOLOv8s 对比（MACO 原文的计数基线是 YOLOv8）。排在 tools/server_r6.sh（RT-DETR）之后跑。
#   nohup bash tools/server_v8.sh > logs/v8.log 2>&1 &
# 规则同第三轮：100 轮，关早停，每 5 轮存权重，验证集本类计数 MAE（640）选权重；640 与 960 推理评测。
cd "$(dirname "$0")/.."
IOU=0.5
E=100
N=r4b_yolov8s
J=configs/server/joint.yaml
J2=configs/server2048/joint.yaml

echo "== 等 server_r6.sh（RT-DETR）结束 $(date +%T)"
while pgrep -f "tools/server_r[6].sh" >/dev/null; do sleep 60; done
grep -q "ALL DONE" logs/r6.log || echo "!! 注意：server_r6.sh 没有正常结束（logs/r6.log 无 ALL DONE），仍继续跑 YOLOv8s"
[ -f weights/yolov8s.pt ] || { echo "!! 缺 weights/yolov8s.pt"; exit 1; }

avail=$(awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo)
CACHE=none; [ "$avail" -ge 80 ] && CACHE=ram
if ! grep -q ",$N," experiments.csv 2>/dev/null; then
  R=""; [ -f runs/$N/weights/last.pt ] && R="--resume"
  echo "== train $N $(date +%T)"
  python src/train.py --data $J --model weights/yolov8s.pt --name $N --imgsz 640 --batch 8 --workers 8 --cache $CACHE \
    --epochs $E --patience $E --save-period 5 $R --notes "R4b YOLOv8s（MACO 原文基线）" >> logs/$N.log 2>&1 \
    || { echo "!! $N 训练失败"; exit 1; }
  echo "== trained $N $(date +%T)"
fi
if [ ! -f runs/$N/weights/selected.pt ]; then
  echo "== pick $N $(date +%T)"
  python tools/pick_ckpt.py --run runs/$N --data $J2 --iou $IOU >> logs/pick_$N.log 2>&1 || { echo "!! 选权重失败"; exit 1; }
  tail -1 runs/$N/pick_ckpt.md
fi
for S in 640 960; do
  [ -f outputs/eval/${N}_i$S.json ] && continue
  echo "== eval ${N}_i$S $(date +%T)"
  python src/evaluate.py --weights runs/$N/weights/selected.pt --data $J2 --name ${N}_i$S --iou $IOU --skip-map --own-map \
    --imgsz $S >> logs/eval_${N}_i$S.log 2>&1 || { echo "!! 评测失败"; exit 1; }
done
T=results_v8_$(date +%m%d_%H%M).tar
tar -cf $T experiments.csv outputs/eval/${N}_* logs/v8.log logs/$N.log logs/pick_$N.log runs/$N/weights/selected.pt \
  runs/$N/results.csv runs/$N/args.yaml runs/$N/pick_ckpt.json runs/$N/pick_ckpt.md
oss cp $T oss://datasets/ < /dev/null > logs/oss_v8.log 2>&1 && echo "== uploaded $T"
echo "== packed $T"
echo "== ALL DONE $(date)"

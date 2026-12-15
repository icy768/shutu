#!/bin/bash
# R6：RT-DETR-l（1500 查询）单独在一台新实例上跑（其他 R 系列已在旧实例跑完、结果在本地 results/r/）。
#   nohup bash tools/server_r6.sh > logs/r6.log 2>&1 &
# 规则同第三轮：100 轮，关早停，每 5 轮存权重，验证集本类计数 MAE（640）选权重；640 与 960 推理评测。
# 2048 版评测图可能还在上传：训练不需要，选权重前等 /hy-tmp/r2048_only.tar 的 md5 与 logs/R2048_MD5 一致再解压。
cd "$(dirname "$0")/.."
mkdir -p logs
IOU=0.5
E=100
N=r6_rtdetr_l
J=configs/server/joint.yaml
J2=configs/server2048/joint.yaml

[ -f $J ] || python tools/relocate_data.py || exit 1
avail=$(awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo)
CACHE=none; [ "$avail" -ge 80 ] && CACHE=ram
echo "MemAvailable ${avail} GB -> cache=$CACHE; $(cat PACKED_FROM.txt 2>/dev/null)"
python -c "import torch, ultralytics; print('torch', torch.__version__, 'ultralytics', ultralytics.__version__)"
[ -f weights/rtdetr-l.pt ] || { echo "!! 缺 weights/rtdetr-l.pt"; exit 1; }

if ! grep -q ",$N," experiments.csv 2>/dev/null; then
  R=""; [ -f runs/$N/weights/last.pt ] && R="--resume"
  echo "== train $N $(date +%T)"
  python src/train.py --data $J --model configs/models/rtdetr-l-q1500.yaml --pretrained weights/rtdetr-l.pt \
    --name $N --imgsz 640 --batch 8 --workers 8 --cache $CACHE --epochs $E --patience $E --save-period 5 $R \
    --notes "R6 RT-DETR-l，1500 查询" >> logs/$N.log 2>&1 || { echo "!! $N 训练失败，看 logs/$N.log"; exit 1; }
  echo "== trained $N $(date +%T)"
fi

if [ ! -f $J2 ]; then
  echo "== 等 2048 数据 $(date +%T)"
  until [ -s logs/R2048_MD5 ] && [ -f /hy-tmp/r2048_only.tar ] && \
        [ "$(md5sum /hy-tmp/r2048_only.tar | cut -c1-32)" = "$(cat logs/R2048_MD5)" ]; do sleep 60; done
  tar -xf /hy-tmp/r2048_only.tar && python tools/relocate_data.py --data data/yolo_r2048 \
    --src-configs configs/r2048 --out-configs configs/server2048 || exit 1
  echo "== 2048 数据就绪 $(date +%T)"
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
T=results_r6_$(date +%m%d_%H%M).tar
tar -cf $T experiments.csv outputs/eval/${N}_* logs/r6.log logs/$N.log logs/pick_$N.log runs/$N/weights/selected.pt \
  runs/$N/results.csv runs/$N/args.yaml runs/$N/pick_ckpt.json runs/$N/pick_ckpt.md
oss cp $T oss://datasets/ < /dev/null > logs/oss_r6.log 2>&1 && echo "== uploaded $T to OSS"
echo "== packed $T"
echo "== ALL DONE $(date)"

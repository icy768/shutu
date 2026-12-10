#!/bin/bash
# 服务器上按顺序跑实验，每个训练完接着做计数评测。断线不影响（用 nohup 或 tmux 启动）：
#   nohup bash tools/server_queue.sh > logs/queue.log 2>&1 &
# 中途崩了重新运行本脚本即可：已完成的实验跳过，未完成的从 last.pt 续训。
cd "$(dirname "$0")/.."
mkdir -p logs
CFG=configs/server/joint.yaml

# 内存够就把训练图缓存进内存（Linux 下 worker 共享，不会像 Windows 那样复制）
avail=$(awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo)
CACHE=none; [ "$avail" -ge 40 ] && CACHE=ram
echo "MemAvailable ${avail} GB -> cache=$CACHE"

# 名字 模型 imgsz batch 备注 —— 每一行只比上一行多改一项
EXPS=(
  "exp1_s640  s 640  8 服务器复现：YOLO11s、batch 8（与 MACO 完全一致）"
  "exp2_s1280 s 1280 8 只改分辨率 640->1280"
  "exp3_s640p2 configs/models/yolo11s-p2.yaml 640 8 相对s640只加P2检测头"
)

for e in "${EXPS[@]}"; do
  read -r NAME M IMGSZ B NOTE <<< "$e"
  if [ -f "outputs/eval/${NAME}_base.json" ]; then echo "== skip $NAME (done)"; continue; fi
  echo "== $NAME  $(date)"
  if ! grep -q ",$NAME," experiments.csv 2>/dev/null; then  # train.py 训练完才写这一行
    R=""; [ -f "runs/$NAME/weights/last.pt" ] && R="--resume"
    P=""; [[ "$M" == *.yaml ]] && P="--pretrained weights/yolo11s.pt"  # yaml 默认从头训，必须显式加载预训练
    python src/train.py --data $CFG --model $M --name $NAME --imgsz $IMGSZ --batch $B --workers 8 \
      --cache $CACHE $R $P --notes "$NOTE" >> logs/$NAME.log 2>&1 || { echo "!! $NAME 训练失败，看 logs/$NAME.log"; exit 1; }
  fi
  python src/evaluate.py --weights runs/$NAME/weights/best.pt --data $CFG --imgsz $IMGSZ \
    --name ${NAME}_base >> logs/eval_$NAME.log 2>&1 || { echo "!! $NAME 评测失败，看 logs/eval_$NAME.log"; exit 1; }
  sed -n '/## 推理设置/,/^†/p' outputs/eval/${NAME}_base.md
done

# 打包结果（权重、曲线、评测表、实验记录），方便传回个人数据
tar -cf results_$(date +%m%d_%H%M).tar experiments.csv outputs/eval logs runs/*/weights/best.pt runs/*/results.csv runs/*/args.yaml
echo "== ALL DONE $(date)"; ls -lh results_*.tar

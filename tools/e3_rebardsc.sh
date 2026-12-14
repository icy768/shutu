#!/bin/bash
# 第三步：RebarDSC 跨数据集评测（只评测，本机跑）。前提：tools/prepare_rebardsc.py 已生成 data/rebardsc 和两个配置；
# 第三轮服务器结果已解到 $RES（含 runs/*/weights/selected.pt、logs/EPOCHS）。
#   PY=D:/Anaconda/envs/pytorch_env/python.exe RES=upload/server_results7 bash tools/e3_rebardsc.sh
# 每个模型两行：MACO 钢筋验证集选阈值（主结果，零样本）、RebarDSC 自身选阈值（参考上限，不是泛化结果）。
# 另有 conf 0.25 计数（json 里 test_count_at_0.25）、自算 mAP50、只数真值区域内框（--gt-region）。
cd "$(dirname "$0")/.."
PY=${PY:-python}
RES=${RES:-upload/server_results7}
E=$(cat $RES/logs/EPOCHS)
MASKED_OK=${MASKED_OK:-0}   # 第二步判定有效时设 1，才评 e3_maskedv2
D=configs/r2048/rebardsc.yaml
DS=configs/r2048/rebardsc_self.yaml
mkdir -p logs
run() { local NAME=$1; shift
  [ -f outputs/eval/$NAME.json ] && { echo "skip $NAME"; return; }
  echo "== $NAME $(date +%T)"
  $PY src/evaluate.py --name $NAME --iou 0.5 --skip-map --own-map --gt-region "$@" > logs/eval_$NAME.log 2>&1 || echo "!! $NAME failed"; }
J=$RES/runs/r${E}_jointB_s640/weights/selected.pt
S=$RES/runs/r${E}_single_rebar_s640/weights/selected.pt
for SZ in 640 960; do
  run x_rebardsc_jointB_i$SZ      --weights $J --data $D  --imgsz $SZ
  run x_rebardsc_jointB_i${SZ}_self --weights $J --data $DS --imgsz $SZ
done
run x_rebardsc_single_i960      --weights $S --data $D  --imgsz 960 --single-cls --count-mode all
run x_rebardsc_single_i960_self --weights $S --data $DS --imgsz 960 --single-cls --count-mode all
if [ "$MASKED_OK" = "1" ]; then
  M=$RES/runs/e3_maskedv2_e$E/weights/selected.pt
  run x_rebardsc_maskedv2_i960      --weights $M --data $D  --imgsz 960
  run x_rebardsc_maskedv2_i960_self --weights $M --data $DS --imgsz 960
fi
S1280=upload/server_results6/runs/exp2_s1280/weights/best.pt
run x_rebardsc_s1280_i1280      --weights $S1280 --data $D  --imgsz 1280
run x_rebardsc_s1280_i1280_self --weights $S1280 --data $DS --imgsz 1280
echo "== rebardsc DONE $(date +%T)"

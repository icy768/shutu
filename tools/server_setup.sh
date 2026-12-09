#!/bin/bash
# 云服务器（Linux，镜像自带 PyTorch）上的一次性准备。在解压后的 shutu 目录里运行：
#   bash tools/server_setup.sh
set -e
cd "$(dirname "$0")/.."
echo "== GPU / Python / PyTorch"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
python -c "import sys, torch; print(sys.version.split()[0], 'torch', torch.__version__, 'cuda', torch.version.cuda, 'available', torch.cuda.is_available())"

echo "== 安装 ultralytics（不动镜像里的 torch）"
pip install -q "ultralytics==8.4.220"
python -c "import torch; print('torch still', torch.__version__)"
# 无图形界面的机器缺 libGL 时 cv2 会导入失败，换成 headless 版
python -c "import cv2" 2>/dev/null || { pip uninstall -y -q opencv-python; pip install -q opencv-python-headless; }
python -c "import cv2, ultralytics; print('cv2', cv2.__version__, 'ultralytics', ultralytics.__version__)"

echo "== 改写数据路径"
python tools/relocate_data.py
echo "== 内存 / 磁盘"
free -g | head -2
df -h . | tail -1

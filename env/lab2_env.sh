#!/bin/bash
set -o pipefail

LOG=/tmp/lab2_env.log
exec > >(tee -a $LOG) 2>&1

echo "=== [$(date '+%H:%M:%S')] 1. 创建 lab2 ==="
mkdir -p /home/student/seekdb-labs/lab2
mkdir -p /home/student/seekdb-labs/models/clip-vit-b-32
chown -R student:student /home/student/seekdb-labs
cd /home/student/seekdb-labs/lab2
mkdir -p data output

if [ ! -d .venv ]; then
  python3 -m venv .venv
fi
source .venv/bin/activate
python --version
which python

echo "=== [$(date '+%H:%M:%S')] 2. 升级 pip ==="
python -m pip install --upgrade pip -i https://pypi.tuna.tsinghua.edu.cn/simple

echo "=== [$(date '+%H:%M:%S')] 3. 安装 CPU 版 torch ==="
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

echo "=== [$(date '+%H:%M:%S')] 4. 安装其他依赖 ==="
python -m pip install "pyseekdb==1.4.0.post1" "open_clip_torch==3.3.0" matplotlib pillow -i https://pypi.tuna.tsinghua.edu.cn/simple

echo "=== [$(date '+%H:%M:%S')] 5. 版本确认 ==="
python - <<'PY'
from importlib.metadata import version
for p in ["pyseekdb","open_clip_torch","torch","torchvision","matplotlib","pillow"]:
    try:
        print(f"{p}: {version(p)}")
    except Exception as e:
        print(f"{p}: 缺失 {e}")
import torch
print("CUDA:", torch.cuda.is_available())
PY

echo "ENV_DONE"

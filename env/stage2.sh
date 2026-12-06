#!/bin/bash
set -e

echo "=== 1. 创建实验目录 ==="
mkdir -p /home/student/seekdb-labs/lab0
chown -R student:student /home/student/seekdb-labs
cd /home/student/seekdb-labs/lab0
pwd

echo "=== 2. 创建虚拟环境 ==="
if [ ! -d .venv ]; then
  python3 -m venv .venv
fi
source .venv/bin/activate

echo "=== 3. 确认 python 来自 venv ==="
which python
python --version

echo "=== 4. 升级 pip 并配置镜像 ==="
python -m pip install --upgrade pip -i https://pypi.tuna.tsinghua.edu.cn/simple
python -m pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple

echo "=== 5. 安装 pyseekdb 1.4.0.post1 ==="
python -m pip install "pyseekdb==1.4.0.post1"

echo "=== 6. 检查安装结果 ==="
python -m pip show pyseekdb | head -5
python -c "import pyseekdb; print('pyseekdb import OK')"
python -c "import pylibseekdb; print('pylibseekdb import OK')"

echo "DONE_STAGE2"

#!/bin/bash
set -e

echo "=== 1. 创建用户 student ==="
if id student >/dev/null 2>&1; then
  echo "用户 student 已存在"
else
  useradd -m -s /bin/bash student
  echo "student:student" | chpasswd
  usermod -aG sudo student
  echo "用户 student 创建完成（密码 student）"
fi

echo "=== 2. 配置默认登录用户 ==="
cat > /etc/wsl.conf <<'EOF'
[boot]
systemd=false

[user]
default=student

[interop]
enabled=true
appendWindowsPath=true
EOF
cat /etc/wsl.conf

echo "=== 3. 备份并切换 apt 源为清华镜像 ==="
if [ ! -f /etc/apt/sources.list.bak ]; then
  cp /etc/apt/sources.list /etc/apt/sources.list.bak
fi
cat > /etc/apt/sources.list <<'EOF'
deb https://mirrors.tuna.tsinghua.edu.cn/ubuntu/ noble main restricted universe multiverse
deb https://mirrors.tuna.tsinghua.edu.cn/ubuntu/ noble-updates main restricted universe multiverse
deb https://mirrors.tuna.tsinghua.edu.cn/ubuntu/ noble-backports main restricted universe multiverse
deb https://mirrors.tuna.tsinghua.edu.cn/ubuntu/ noble-security main restricted universe multiverse
EOF
echo "源已切换"

echo "=== 4. apt update ==="
apt-get update -y

echo "=== 5. 安装 Python 工具 ==="
DEBIAN_FRONTEND=noninteractive apt-get install -y python3 python3-venv python3-pip ca-certificates curl

echo "=== 6. 版本确认 ==="
python3 --version
echo "DONE_STAGE1"

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""从引导书提取文本中还原各脚本源码"""
import re
import sys
from pathlib import Path

SRC = Path(sys.argv[1])
OUT = Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)

lines = SRC.read_text(encoding="utf-8").split("\n")
pat = re.compile(r"^完整代码：\s*(.*\.py)?\s*$")

blocks = {}
i = 0
while i < len(lines):
    m = pat.match(lines[i].strip())
    if m:
        name = (m.group(1) or "00_check_env.py").strip()
        i += 1
        # 跳过空行
        while i < len(lines) and lines[i].strip() == "":
            i += 1
        code = []
        while i < len(lines) and lines[i].strip() != "<<<ROWEND>>>":
            code.append(lines[i])
            i += 1
        blocks[name] = "\n".join(code)
        print(f"提取 {name}: {len(code)} 行")
    i += 1

for name, code in blocks.items():
    # 去掉行尾空格，保留缩进
    cleaned = "\n".join([ln.rstrip() for ln in code.split("\n")])
    # 空行中的全角空格清理
    cleaned = re.sub(r"\n[ \t]+\n", "\n\n", cleaned)
    if not cleaned.endswith("\n"):
        cleaned += "\n"
    (OUT / name).write_text(cleaned, encoding="utf-8")

print("共提取", len(blocks), "个脚本")

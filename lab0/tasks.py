#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成并运行实验任务的三个变体"""
import re
import subprocess
import sys
from pathlib import Path

LAB = Path("/home/student/seekdb-labs/lab0")
SRC = LAB / "01_seekdb_basics.py"
base = SRC.read_text(encoding="utf-8")

QV_OLD = """query_vector = [
    1.00,
    0.00,
    0.00
]"""

WHERE_OLD = """    where={
        "category": {
            "$eq": "fruit"
        }
    },"""

WHERE_NEW = """    where={
        "score": {
            "$gte": 95
        }
    },"""

tasks = [
    ("task1_db_first.py", "[0.00, 1.00, 0.00]", """query_vector = [
    0.00,
    1.00,
    0.00
]""", None),
    ("task2_banana_first.py", "[0.95, 0.05, 0.00]", """query_vector = [
    0.95,
    0.05,
    0.00
]""", None),
    ("task3_score_ge_95.py", "原始 [1.00, 0.00, 0.00]", QV_OLD, WHERE_NEW),
]

for fname, desc, qv_new, where_new in tasks:
    text = base
    if qv_new != QV_OLD:
        assert QV_OLD in text, "未找到 query_vector 块"
        text = text.replace(QV_OLD, qv_new)
    if where_new:
        assert WHERE_OLD in text, "未找到 where 块"
        text = text.replace(WHERE_OLD, where_new)
    p = LAB / fname
    p.write_text(text, encoding="utf-8")
    print("=" * 60)
    print(f"### {fname}   (query_vector = {desc})")
    print("=" * 60)
    r = subprocess.run([sys.executable, str(p)], cwd=str(LAB),
                       capture_output=True, text=True)
    out = r.stdout
    # 只打印第 ⑧ 节（如任务3）和第 ⑨ 节及之后关键部分
    lines = out.splitlines()
    keep = False
    for ln in lines:
        if ln.startswith("⑧") or ln.startswith("⑨"):
            keep = True
        elif ln.startswith("⑩"):
            keep = False
        if keep:
            print(ln)
    if r.returncode != 0:
        print("STDERR:", r.stderr[-500:])
    print()

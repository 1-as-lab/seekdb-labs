# SeekDB 图像相似搜索实验（实验0 + 实验2）

课程：数据库系统 / 数智系统综合应用实验
内容：SeekDB 环境配置与向量入门（实验0）、基于 CLIP + SeekDB 的图像检索（实验2）

## 目录

```
lab0/   实验0：环境检查、SeekDB 基础操作（建库/增删改查/向量检索）与三个实验任务变体
lab2/   实验2：CLIP 特征提取、图库入库、Top-K 检索、可视化与检索效果评估
  output/   运行结果（JSON 指标 + 检索结果可视化 PNG）
env/    环境搭建脚本（Ubuntu 24.04 + Python venv 依赖安装）
```

## 环境

| 项目 | 版本 |
|---|---|
| 系统 | Ubuntu 24.04 LTS（WSL1，机器不支持 WSL2 虚拟化） |
| Python | 3.12.3（venv 隔离） |
| pyseekdb | 1.4.0.post1 |
| 模型 | CLIP ViT-B/32（open_clip 3.3.0，CPU 推理） |
| 数据集 | Oxford-IIIT Pet（7390 张） |

## 运行顺序

```bash
# 实验0
cd lab0 && python -m venv .venv && source .venv/bin/activate
python 00_check_env.py
python 01_seekdb_basics.py

# 实验2
cd ../lab2 && python -m venv .venv && source .venv/bin/activate
python 01_prepare_clip_model.py    # 下载并转换 CLIP 权重
python 03_prepare_pet_dataset.py   # 下载并划分图库/查询集
python 04_build_image_seekdb.py    # 特征入库
python 05_image_search.py          # 单张图 Top-5 检索
python 06_visualize_results.py     # 结果可视化
python 07_evaluate_image_retrieval.py   # 检索指标评估
python 08_filtered_image_search.py      # 带条件过滤的检索
python 09_compare_filtered_retrieval.py # 过滤前后对比
```

## 主要结果

- 单张 Query（Abyssinian_2）Top-5 全为同品种，L2 距离 0.4975 ~ 0.5306
- 品种级 P@1 = 0.5838（108/185），P@5 = 0.5416（501/925），Hit@5 = 0.9027
- 物种级 P@5 = 0.9989（924/925）
- 加入品种/状态条件过滤后，单例 P@5 由 0.4 提升到 0.6，物种级 P@3 由 0.6667 提升到 1.0

## 说明

实验0 原始流程按指导书要求 WSL2，本机 Windows 预览版的「虚拟机平台」可选功能无法启用（DISM 启用后重启回滚），
改用 WSL1 部署同一套 Ubuntu 24.04，嵌入式 SeekDB 全部功能正常，输出与指导书标准结果一致。

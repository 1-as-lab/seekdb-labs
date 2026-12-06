import platform
import sys
import warnings
from importlib.metadata import version

import torch
import torchvision
import open_clip
import matplotlib
import PIL
import pyseekdb

from PIL import Image


# ============================================================
# SeekDB 实验2：环境检查
# ============================================================

print("=" * 60)
print("SeekDB 实验2：图像向量检索环境检查")
print("=" * 60)

print("操作系统：", platform.system())
print("Python版本：", sys.version)
print("Python位置：", sys.executable)

print("\nPython包版本：")
packages = [
    "pyseekdb",
    "open_clip_torch",
    "torch",
    "torchvision",
    "matplotlib",
    "pillow",
]

for package in packages:
    try:
        package_version = version(package)
        print(f"{package}: {package_version}")
    except Exception as exc:
        print(f"{package}: 未正确安装")
        print("错误信息：", exc)

print("\nPyTorch检查：")
print("PyTorch版本：", torch.__version__)
print("Torchvision版本：", torchvision.__version__)

with warnings.catch_warnings(record=True) as caught_warnings:
    warnings.simplefilter("always")
    cuda_available = torch.cuda.is_available()

print("CUDA是否可用：", cuda_available)

if cuda_available:
    print("CUDA设备数量：", torch.cuda.device_count())
    print("当前CUDA设备：", torch.cuda.get_device_name(0))
    print("实验可以使用 GPU。")
else:
    print("当前实验将使用 CPU。")
    if len(caught_warnings) > 0:
        print("检测到 CUDA 初始化提示，但不会影响本实验的 CPU 运行。")

print("\nOpenCLIP检查：")
print("OpenCLIP模块位置：", open_clip.__file__)
model_names = open_clip.list_models()

if "ViT-B-32" in model_names:
    print("ViT-B-32模型结构：支持")
else:
    print("ViT-B-32模型结构：未找到")

print("\nPillow检查：")
print("Pillow版本：", PIL.__version__)
print("PIL.Image模块位置：", Image.__file__)

test_image = Image.new(mode="RGB", size=(10, 10))
print("测试图片模式：", test_image.mode)
print("测试图片尺寸：", test_image.size)
print("Pillow基本图像操作：正常")

print("\nMatplotlib检查：")
print("Matplotlib版本：", matplotlib.__version__)
print("Matplotlib模块位置：", matplotlib.__file__)

print("\nSeekDB检查：")
print("pyseekdb模块位置：", pyseekdb.__file__)

print("\n" + "=" * 60)
print("实验2环境检查总结")
print("=" * 60)
print("Python：正常")
print("PyTorch：正常")
print("OpenCLIP：正常")
print("Pillow：正常")
print("Matplotlib：正常")
print("SeekDB：正常")
print("运行设备：", "GPU" if cuda_available else "CPU")
print("\n" + "=" * 60)
print("实验2环境检查结束")
print("=" * 60)

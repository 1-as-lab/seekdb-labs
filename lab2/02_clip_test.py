from pathlib import Path
import time

import open_clip
import torch
from PIL import Image
from PIL import ImageDraw

MODEL_NAME = "ViT-B-32-quickgelu"
MODEL_PATH = (
    Path.home()
    / "seekdb-labs"
    / "models"
    / "clip-vit-b-32"
    / "ViT-B-32-openclip-state-dict.pt"
)
IMAGE_DIR = Path("./data/clip_test")
DEVICE = torch.device("cpu")

print("=" * 60)
print("实验2：OpenCLIP 图像向量测试")
print("=" * 60)
print("模型结构：", MODEL_NAME)
print("模型权重：")
print(MODEL_PATH)
print("运行设备：", DEVICE)

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        "\n找不到转换后的 CLIP 权重：\n"
        f"{MODEL_PATH}\n\n"
        "请先运行：\n"
        "python 01_prepare_clip_model.py"
    )

print("\n① 模型权重检查成功")
IMAGE_DIR.mkdir(parents=True, exist_ok=True)

image_a = Image.new(
    mode="RGB",
    size=(256, 256),
    color=(220, 40, 40),
)
draw_a = ImageDraw.Draw(image_a)
draw_a.ellipse(
    (64, 64, 192, 192),
    fill=(255, 255, 255),
)
image_a_path = IMAGE_DIR / "image_a.png"
image_a.save(image_a_path)

image_b = image_a.copy()
image_b_path = IMAGE_DIR / "image_b.png"
image_b.save(image_b_path)

image_c = Image.new(
    mode="RGB",
    size=(256, 256),
    color=(40, 80, 210),
)
draw_c = ImageDraw.Draw(image_c)
draw_c.polygon(
    [
        (128, 45),
        (45, 205),
        (211, 205),
    ],
    fill=(255, 220, 40),
)
image_c_path = IMAGE_DIR / "image_c.png"
image_c.save(image_c_path)

print("\n② 测试图片创建成功")
print(image_a_path)
print(image_b_path)
print(image_c_path)

print("\n③ 正在从本地加载 OpenCLIP")
model_start = time.perf_counter()
model, _, preprocess = open_clip.create_model_and_transforms(
    model_name=MODEL_NAME,
    pretrained=str(MODEL_PATH),
    device=DEVICE,
)
model.eval()
model_end = time.perf_counter()
print("OpenCLIP 加载成功")
print("模型加载耗时：", f"{model_end - model_start:.2f}", "秒")

images = [image_a, image_b, image_c]
image_tensors = []
for image in images:
    tensor = preprocess(image)
    image_tensors.append(tensor)

image_batch = torch.stack(image_tensors).to(DEVICE)
print("\n④ 图片预处理完成")
print("图片 Batch 形状：", tuple(image_batch.shape))

print("\n⑤ 正在生成图像向量")
embedding_start = time.perf_counter()
with torch.no_grad():
    image_features = model.encode_image(image_batch)
embedding_end = time.perf_counter()

print("原始图像向量形状：", tuple(image_features.shape))

if image_features.shape[0] != 3:
    raise ValueError("图片数量与向量数量不一致")
if image_features.shape[1] != 512:
    raise ValueError(
        "CLIP向量维度错误。"
        f"预期=512，实际={image_features.shape[1]}"
    )

print("图像向量维度检查成功：512")
print("图像向量生成耗时：", f"{embedding_end - embedding_start:.4f}", "秒")

original_norms = image_features.norm(dim=-1)
print("\n⑥ L2归一化")
print("归一化前向量范数：")
print(original_norms)

image_features = (
    image_features
    / image_features.norm(dim=-1, keepdim=True)
)
normalized_norms = image_features.norm(dim=-1)
print("归一化后向量范数：")
print(normalized_norms)

print("\n⑦ 第一张图片向量前10维：")
print(image_features[0][:10])

similarity_matrix = image_features @ image_features.T
print("\n⑧ 图片余弦相似度矩阵")
print(similarity_matrix)

similarity_ab = similarity_matrix[0, 1].item()
similarity_ac = similarity_matrix[0, 2].item()
print("\nA 与 B 的相似度：", f"{similarity_ab:.6f}")
print("A 与 C 的相似度：", f"{similarity_ac:.6f}")

if similarity_ab < 0.999:
    raise ValueError(
        "相同图片的相似度异常，请检查模型或预处理过程"
    )

print("\n相同图片相似度检查成功")
print("\n" + "=" * 60)
print("结果解释")
print("=" * 60)
print("image_a 和 image_b 完全相同，因此余弦相似度应非常接近 1。")
print("image_c 与前两张图片不同，其相似度通常会低于 A-B。")
print("\n注意：")
print("这些人工图片只用于检查技术链路，不能用于评价 CLIP 对真实图片的检索能力。")
print("真正的图像检索效果将在 Oxford-IIIT Pet 数据集上评价。")
print("\n" + "=" * 60)
print("OpenCLIP 图像向量测试完成")
print("=" * 60)

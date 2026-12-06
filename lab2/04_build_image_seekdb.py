from pathlib import Path
import gc
import json
import shutil
import time

import numpy as np
import open_clip
import pyseekdb
import torch
from PIL import Image
from pyseekdb import HNSWConfiguration

MODEL_NAME = "ViT-B-32-quickgelu"
MODEL_PATH = (
    Path.home()
    / "seekdb-labs"
    / "models"
    / "clip-vit-b-32"
    / "ViT-B-32-openclip-state-dict.pt"
)
METADATA_PATH = Path("./data/pet_small/metadata.json")
DB_PATH = Path("./seekdb_lab2.db")
DATABASE_NAME = "lab2"
COLLECTION_NAME = "pet_gallery"
VECTOR_DIM = 512
EMBEDDING_BATCH_SIZE = 32
DATABASE_BATCH_SIZE = 100
DEVICE = torch.device("cpu")

print("=" * 60)
print("实验2：构建 SeekDB 图像向量数据库")
print("=" * 60)
print("模型结构：", MODEL_NAME)
print("本地模型：")
print(MODEL_PATH)
print("\nMetadata：")
print(METADATA_PATH)
print("\n数据库目录：")
print(DB_PATH)
print("\n运行设备：", DEVICE)

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"\n找不到 CLIP 本地权重：\n{MODEL_PATH}")
print("\n① CLIP 权重检查成功")

if not METADATA_PATH.exists():
    raise FileNotFoundError(
        "\n找不到 metadata.json：\n"
        f"{METADATA_PATH}\n\n"
        "请先运行：\n"
        "python 03_prepare_pet_dataset.py"
    )
print("② metadata.json 检查成功")

with open(METADATA_PATH, "r", encoding="utf-8") as f:
    metadata = json.load(f)
gallery = metadata["gallery"]
classes = metadata["classes"]
print("\n③ Gallery 数据读取成功")
print("Gallery图片数量：", len(gallery))
print("品种数量：", len(classes))

if len(gallery) != 740:
    raise ValueError(f"Gallery 图片数量异常。预期=740，实际={len(gallery)}")
print("Gallery数量检查成功：740")

gallery_ids = [item["id"] for item in gallery]
if len(gallery_ids) != len(set(gallery_ids)):
    raise ValueError("Gallery 中存在重复 ID")
print("Gallery ID 唯一性检查成功")

print("\n④ 正在检查 Gallery 图片")
gallery_paths = []
for item in gallery:
    image_path = Path(item["relative_path"])
    if not image_path.exists():
        raise FileNotFoundError(f"找不到 Gallery 图片：\n{image_path}")
    gallery_paths.append(image_path)
print("740 张 Gallery 图片文件检查成功")

print("\n⑤ 正在从本地加载 OpenCLIP")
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

print("\n⑥ 开始生成 Gallery 图像向量")
embedding_start = time.perf_counter()
embedding_batches = []
total_images = len(gallery_paths)

for start in range(0, total_images, EMBEDDING_BATCH_SIZE):
    end = min(start + EMBEDDING_BATCH_SIZE, total_images)
    batch_paths = gallery_paths[start:end]
    batch_tensors = []
    for image_path in batch_paths:
        with Image.open(image_path) as image:
            image = image.convert("RGB")
            tensor = preprocess(image)
            batch_tensors.append(tensor)
    image_batch = torch.stack(batch_tensors).to(DEVICE)
    with torch.no_grad():
        features = model.encode_image(image_batch)
        features = features / features.norm(dim=-1, keepdim=True)
    features = features.cpu().numpy().astype(np.float32)
    embedding_batches.append(features)
    print(f"已完成图像向量：{end}/{total_images}")

gallery_embeddings = np.concatenate(embedding_batches, axis=0)
embedding_end = time.perf_counter()
print("\nGallery 图像向量生成完成")
print("向量矩阵形状：", gallery_embeddings.shape)
print("向量生成耗时：", f"{embedding_end - embedding_start:.2f}", "秒")

if gallery_embeddings.shape[0] != len(gallery):
    raise ValueError("图片数量与向量数量不一致")
if gallery_embeddings.shape[1] != VECTOR_DIM:
    raise ValueError("CLIP向量维度异常")
print("图像向量数量检查成功")
print("图像向量维度检查成功：", VECTOR_DIM)

norms = np.linalg.norm(gallery_embeddings, axis=1)
print("\n⑦ L2归一化检查")
print("最小向量范数：", float(norms.min()))
print("最大向量范数：", float(norms.max()))
print("平均向量范数：", float(norms.mean()))
if not np.allclose(norms, 1.0, atol=1e-4):
    raise ValueError("部分图像向量没有正确归一化")
print("L2归一化检查成功")

print("\n第一张 Gallery 图片：")
print(gallery[0]["relative_path"])
print("第一条向量前10维：")
print(gallery_embeddings[0][:10])

print("\n⑧ 准备 SeekDB 数据库")
if DB_PATH.exists():
    print("发现旧数据库，正在删除")
    if DB_PATH.is_dir():
        shutil.rmtree(DB_PATH)
    else:
        DB_PATH.unlink()
print("旧数据库清理完成")

admin = pyseekdb.AdminClient(path=str(DB_PATH))
admin.create_database(DATABASE_NAME)
print(f"数据库 {DATABASE_NAME} 创建成功")

client = pyseekdb.Client(path=str(DB_PATH), database=DATABASE_NAME)
print("SeekDB Client 创建成功")

vector_config = HNSWConfiguration(
    dimension=VECTOR_DIM,
    distance="l2",
)
collection = client.create_collection(
    name=COLLECTION_NAME,
    configuration=vector_config,
    embedding_function=None,
)
print("Collection 创建成功")
print("Collection 名称：", COLLECTION_NAME)
print("Collection 向量维度：", collection.dimension)
print("Collection Embedding Function：", collection.embedding_function)

documents = [item["relative_path"] for item in gallery]
metadatas = []
for item in gallery:
    metadatas.append(
        {
            "class_id": item["class_id"],
            "breed": item["breed"],
            "species": item["species"],
            "species_id": item["species_id"],
            "image_path": item["relative_path"],
        }
    )

print("\n⑨ 开始分批写入 SeekDB")
write_start = time.perf_counter()
for start in range(0, total_images, DATABASE_BATCH_SIZE):
    end = min(start + DATABASE_BATCH_SIZE, total_images)
    collection.add(
        ids=gallery_ids[start:end],
        documents=documents[start:end],
        metadatas=metadatas[start:end],
        embeddings=gallery_embeddings[start:end].tolist(),
    )
    print(f"已写入：{end}/{total_images}")
write_end = time.perf_counter()
print("\n全部 Gallery 数据写入完成")
print("SeekDB写入耗时：", f"{write_end - write_start:.2f}", "秒")

print("\n⑩ 正在刷新向量索引")
index_start = time.perf_counter()
collection.refresh_index()
index_end = time.perf_counter()
print("向量索引刷新完成")
print("索引刷新耗时：", f"{index_end - index_start:.2f}", "秒")

database_count = collection.count()
print("\n⑪ 检查 SeekDB 记录数量")
print("Gallery图片数量：", total_images)
print("SeekDB记录数量：", database_count)
if database_count != total_images:
    raise ValueError("SeekDB记录数量异常")
print("数据库记录数量检查成功")

first_id = gallery_ids[0]
first_record = collection.get(
    ids=first_id,
    include=["documents", "metadatas"],
)
print("\n⑫ 读取第一条 SeekDB 图像记录")
print("ID：", first_record["ids"])
print("图片路径：", first_record["documents"])
print("metadata：", first_record["metadatas"])

print("\n" + "=" * 60)
print("SeekDB 图像向量知识库构建总结")
print("=" * 60)
print("Gallery图片数量：", total_images)
print("品种数量：", len(classes))
print("向量维度：", VECTOR_DIM)
print("Embedding模型：", MODEL_NAME)
print("距离类型：l2")
print("Database：", DATABASE_NAME)
print("Collection：", COLLECTION_NAME)
print("数据库目录：", DB_PATH)

del first_record
del collection
del client
del admin
gc.collect()

print("\n" + "=" * 60)
print("Oxford-IIIT Pet SeekDB 图像向量库构建完成")
print("=" * 60)

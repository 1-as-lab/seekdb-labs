from pathlib import Path
import gc
import json
import time

import open_clip
import pyseekdb
import torch
from PIL import Image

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
TOP_K = 5
DEVICE = torch.device("cpu")

print("=" * 60)
print("实验2：SeekDB 单张图片相似检索")
print("=" * 60)

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"\n找不到 CLIP 模型：\n{MODEL_PATH}")
if not METADATA_PATH.exists():
    raise FileNotFoundError(f"\n找不到 metadata.json：\n{METADATA_PATH}")
if not DB_PATH.exists():
    raise FileNotFoundError(
        "\n找不到 SeekDB 数据库：\n"
        f"{DB_PATH}\n\n请先运行：\npython 04_build_image_seekdb.py"
    )
print("① 文件检查成功")

with open(METADATA_PATH, "r", encoding="utf-8") as f:
    metadata = json.load(f)
query_items = metadata["query"]
gallery_items = metadata["gallery"]
print("\n② 数据读取成功")
print("Gallery 数量：", len(gallery_items))
print("Query 数量：", len(query_items))

query_item = query_items[0]
query_id = query_item["id"]
query_path = Path(query_item["relative_path"])
query_breed = query_item["breed"]
query_species = query_item["species"]
query_class_id = query_item["class_id"]

if not query_path.exists():
    raise FileNotFoundError(f"找不到 Query 图片：\n{query_path}")

print("\n③ 选择 Query 图片")
print("Query ID：", query_id)
print("图片路径：", query_path)
print("真实品种：", query_breed)
print("物种：", query_species)
print("class_id：", query_class_id)

gallery_ids = {item["id"] for item in gallery_items}
query_in_gallery = query_id in gallery_ids
print("\n④ Query / Gallery 独立性检查")
print("Query是否存在于Gallery：", query_in_gallery)
if query_in_gallery:
    raise ValueError("Query 图片同时存在于 Gallery，无法进行公平检索评价")
print("Query 与 Gallery 独立")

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
print("模型加载耗时：", f"{model_end - model_start:.4f}", "秒")

with Image.open(query_path) as image:
    query_image = image.convert("RGB")
    query_tensor = preprocess(query_image)
query_tensor = query_tensor.unsqueeze(0).to(DEVICE)
print("\n⑥ Query 图片预处理完成")
print("Query Tensor形状：", tuple(query_tensor.shape))

print("\n⑦ 正在生成 Query 图像向量")
embedding_start = time.perf_counter()
with torch.no_grad():
    query_embedding = model.encode_image(query_tensor)
    query_embedding = (
        query_embedding
        / query_embedding.norm(dim=-1, keepdim=True)
    )
embedding_end = time.perf_counter()
print("Query向量形状：", tuple(query_embedding.shape))

if query_embedding.shape[1] != VECTOR_DIM:
    raise ValueError("Query向量维度异常")
query_norm = query_embedding.norm(dim=-1)[0].item()
print("Query向量L2范数：", query_norm)
print("Query向量生成耗时：", f"{embedding_end - embedding_start:.6f}", "秒")
query_embedding_list = query_embedding[0].cpu().tolist()

print("\n⑧ 正在打开 SeekDB")
client = pyseekdb.Client(path=str(DB_PATH), database=DATABASE_NAME)
collection = client.get_collection(
    name=COLLECTION_NAME,
    embedding_function=None,
)
print("SeekDB 打开成功")
print("Collection记录数量：", collection.count())
print("Collection向量维度：", collection.dimension)

print(f"\n⑨ 执行 SeekDB Top-{TOP_K} 图像检索")
search_start = time.perf_counter()
results = collection.query(
    query_embeddings=query_embedding_list,
    n_results=TOP_K,
    include=["documents", "metadatas", "distances"],
)
search_end = time.perf_counter()
print("图像检索完成")
print("SeekDB检索耗时：", f"{search_end - search_start:.6f}", "秒")

returned_ids = results["ids"][0]
returned_documents = results["documents"][0]
returned_metadatas = results["metadatas"][0]
returned_distances = results["distances"][0]

print("\n" + "=" * 60)
print(f"Top-{TOP_K} 图像检索结果")
print("=" * 60)

breed_matches = []
species_matches = []
for i in range(len(returned_ids)):
    rank = i + 1
    result_breed = returned_metadatas[i]["breed"]
    result_species = returned_metadatas[i]["species"]
    breed_match = result_breed == query_breed
    species_match = result_species == query_species
    breed_matches.append(breed_match)
    species_matches.append(species_match)
    distance = returned_distances[i]
    approximate_cosine = 1.0 - (distance * distance) / 2.0
    print("\n" + "-" * 60)
    print(f"第 {rank} 名")
    print("ID：", returned_ids[i])
    print("图片：", returned_documents[i])
    print("品种：", result_breed)
    print("物种：", result_species)
    print("与Query同品种：", breed_match)
    print("与Query同物种：", species_match)
    print("L2距离：", distance)
    print("近似Cosine相似度：", approximate_cosine)


def precision_at_k(matches, k):
    return sum(matches[:k]) / k


def hit_at_k(matches, k):
    return any(matches[:k])

breed_precision_1 = precision_at_k(breed_matches, 1)
breed_precision_3 = precision_at_k(breed_matches, 3)
breed_precision_5 = precision_at_k(breed_matches, 5)
breed_hit_1 = hit_at_k(breed_matches, 1)
breed_hit_3 = hit_at_k(breed_matches, 3)
breed_hit_5 = hit_at_k(breed_matches, 5)
species_precision_1 = precision_at_k(species_matches, 1)
species_precision_3 = precision_at_k(species_matches, 3)
species_precision_5 = precision_at_k(species_matches, 5)

print("\n" + "=" * 60)
print("单张 Query 检索评价")
print("=" * 60)
print("Query ID：", query_id)
print("Query 品种：", query_breed)
print("Query 物种：", query_species)
print("\n【品种级评价】")
print("Precision@1：", f"{breed_precision_1:.4f}")
print("Precision@3：", f"{breed_precision_3:.4f}")
print("Precision@5：", f"{breed_precision_5:.4f}")
print("Hit@1：", breed_hit_1)
print("Hit@3：", breed_hit_3)
print("Hit@5：", breed_hit_5)
print("\n【猫/狗物种级评价】")
print("Species Precision@1：", f"{species_precision_1:.4f}")
print("Species Precision@3：", f"{species_precision_3:.4f}")
print("Species Precision@5：", f"{species_precision_5:.4f}")

OUTPUT_PATH = Path("./output/image_search_result.json")
OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
output_data = {
    "query": {
        "id": query_id,
        "image_path": str(query_path),
        "breed": query_breed,
        "species": query_species,
        "class_id": query_class_id,
    },
    "top_k": TOP_K,
    "results": [],
    "metrics": {
        "breed_precision_at_1": breed_precision_1,
        "breed_precision_at_3": breed_precision_3,
        "breed_precision_at_5": breed_precision_5,
        "breed_hit_at_1": breed_hit_1,
        "breed_hit_at_3": breed_hit_3,
        "breed_hit_at_5": breed_hit_5,
        "species_precision_at_1": species_precision_1,
        "species_precision_at_3": species_precision_3,
        "species_precision_at_5": species_precision_5,
    },
}

for i in range(len(returned_ids)):
    output_data["results"].append(
        {
            "rank": i + 1,
            "id": returned_ids[i],
            "image_path": returned_documents[i],
            "breed": returned_metadatas[i]["breed"],
            "species": returned_metadatas[i]["species"],
            "distance": returned_distances[i],
            "breed_match": breed_matches[i],
            "species_match": species_matches[i],
        }
    )

with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
    json.dump(output_data, f, ensure_ascii=False, indent=2)
print("\n检索结果已保存到：")
print(OUTPUT_PATH)

del results
del collection
del client
gc.collect()

print("\n" + "=" * 60)
print("SeekDB 单张图片相似检索完成")
print("=" * 60)

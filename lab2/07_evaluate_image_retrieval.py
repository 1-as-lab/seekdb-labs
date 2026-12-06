from pathlib import Path
from collections import defaultdict
import gc
import json
import time

import numpy as np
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
OUTPUT_PATH = Path("./output/image_retrieval_evaluation.json")
DATABASE_NAME = "lab2"
COLLECTION_NAME = "pet_gallery"
VECTOR_DIM = 512
MAX_K = 5
K_VALUES = [1, 3, 5]
EMBEDDING_BATCH_SIZE = 32
DEVICE = torch.device("cpu")


def precision_at_k(matches, k):
    return sum(matches[:k]) / k


def hit_at_k(matches, k):
    return any(matches[:k])


print("=" * 70)
print("实验2：Oxford-IIIT Pet 图像检索批量评价")
print("=" * 70)

for path in [MODEL_PATH, METADATA_PATH, DB_PATH]:
    if not path.exists():
        raise FileNotFoundError(f"\n缺少必要文件：\n{path}")
print("① 必要文件检查成功")

with open(METADATA_PATH, "r", encoding="utf-8") as f:
    metadata = json.load(f)
gallery_items = metadata["gallery"]
query_items = metadata["query"]
classes = metadata["classes"]
print("\n② 数据读取成功")
print("Gallery数量：", len(gallery_items))
print("Query数量：", len(query_items))
print("品种数量：", len(classes))

if len(gallery_items) != 740:
    raise ValueError("Gallery数量不是740")
if len(query_items) != 185:
    raise ValueError("Query数量不是185")
if len(classes) != 37:
    raise ValueError("类别数量不是37")
print("数据数量检查成功")

gallery_ids = {item["id"] for item in gallery_items}
query_ids = {item["id"] for item in query_items}
overlap = gallery_ids & query_ids
print("\n③ Gallery / Query 独立性检查")
print("重复图片数量：", len(overlap))
if len(overlap) != 0:
    raise ValueError("Gallery 与 Query 存在重复图片")
print("Gallery 与 Query 完全独立")

query_paths = []
for item in query_items:
    image_path = Path(item["relative_path"])
    if not image_path.exists():
        raise FileNotFoundError(f"找不到 Query 图片：\n{image_path}")
    query_paths.append(image_path)
print("185张 Query 图片文件检查成功")

print("\n④ 正在加载 OpenCLIP")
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

print("\n⑤ 开始批量生成 Query 图像向量")
embedding_start = time.perf_counter()
embedding_batches = []
total_queries = len(query_items)

for start in range(0, total_queries, EMBEDDING_BATCH_SIZE):
    end = min(start + EMBEDDING_BATCH_SIZE, total_queries)
    batch_paths = query_paths[start:end]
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
    print(f"已完成 Query 向量：{end}/{total_queries}")

query_embeddings = np.concatenate(embedding_batches, axis=0)
embedding_end = time.perf_counter()
print("\nQuery 向量生成完成")
print("Query向量矩阵形状：", query_embeddings.shape)
print("Query向量生成总耗时：", f"{embedding_end - embedding_start:.4f}", "秒")

if query_embeddings.shape != (total_queries, VECTOR_DIM):
    raise ValueError("Query向量矩阵形状异常")
print("Query向量形状检查成功")

query_norms = np.linalg.norm(query_embeddings, axis=1)
print("\n⑥ Query向量归一化检查")
print("最小范数：", float(query_norms.min()))
print("最大范数：", float(query_norms.max()))
print("平均范数：", float(query_norms.mean()))
if not np.allclose(query_norms, 1.0, atol=1e-4):
    raise ValueError("Query向量没有正确归一化")
print("Query向量L2归一化检查成功")

print("\n⑦ 正在打开 SeekDB")
client = pyseekdb.Client(path=str(DB_PATH), database=DATABASE_NAME)
collection = client.get_collection(
    name=COLLECTION_NAME,
    embedding_function=None,
)
database_count = collection.count()
print("SeekDB打开成功")
print("Collection记录数量：", database_count)
if database_count != 740:
    raise ValueError("SeekDB Gallery记录数量异常")

breed_match_count = {k: 0 for k in K_VALUES}
breed_hit_count = {k: 0 for k in K_VALUES}
species_match_count = {k: 0 for k in K_VALUES}
species_hit_count = {k: 0 for k in K_VALUES}

per_breed_stats = defaultdict(
    lambda: {
        "query_count": 0,
        "breed_match_count": {k: 0 for k in K_VALUES},
        "breed_hit_count": {k: 0 for k in K_VALUES},
    }
)
per_query_results = []
top1_misses = []

print("\n⑧ 开始执行 185 个 Query 的 SeekDB Top-5 检索")
search_start = time.perf_counter()

for query_index, query_item in enumerate(query_items):
    query_id = query_item["id"]
    query_breed = query_item["breed"]
    query_species = query_item["species"]
    query_vector = query_embeddings[query_index].tolist()

    result = collection.query(
        query_embeddings=query_vector,
        n_results=MAX_K,
        include=["documents", "metadatas", "distances"],
    )

    returned_ids = result["ids"][0]
    returned_documents = result["documents"][0]
    returned_metadatas = result["metadatas"][0]
    returned_distances = result["distances"][0]

    if len(returned_ids) != MAX_K:
        raise ValueError(f"Query {query_id} 没有返回 {MAX_K} 条结果")

    breed_matches = []
    species_matches = []
    for metadata_item in returned_metadatas:
        breed_matches.append(metadata_item["breed"] == query_breed)
        species_matches.append(metadata_item["species"] == query_species)

    for k in K_VALUES:
        breed_match_count[k] += sum(breed_matches[:k])
        breed_hit_count[k] += int(hit_at_k(breed_matches, k))
        species_match_count[k] += sum(species_matches[:k])
        species_hit_count[k] += int(hit_at_k(species_matches, k))

    breed_stats = per_breed_stats[query_breed]
    breed_stats["query_count"] += 1
    for k in K_VALUES:
        breed_stats["breed_match_count"][k] += sum(breed_matches[:k])
        breed_stats["breed_hit_count"][k] += int(hit_at_k(breed_matches, k))

    if not breed_matches[0]:
        top1_misses.append(
            {
                "query_id": query_id,
                "query_breed": query_breed,
                "query_species": query_species,
                "top1_id": returned_ids[0],
                "top1_breed": returned_metadatas[0]["breed"],
                "top1_species": returned_metadatas[0]["species"],
                "distance": float(returned_distances[0]),
            }
        )

    current_results = []
    for rank_index in range(MAX_K):
        current_results.append(
            {
                "rank": rank_index + 1,
                "id": returned_ids[rank_index],
                "image_path": returned_documents[rank_index],
                "breed": returned_metadatas[rank_index]["breed"],
                "species": returned_metadatas[rank_index]["species"],
                "distance": float(returned_distances[rank_index]),
                "breed_match": bool(breed_matches[rank_index]),
                "species_match": bool(species_matches[rank_index]),
            }
        )

    per_query_results.append(
        {
            "query_id": query_id,
            "image_path": query_item["relative_path"],
            "breed": query_breed,
            "species": query_species,
            "results": current_results,
        }
    )

    completed = query_index + 1
    if completed % 20 == 0 or completed == total_queries:
        print(f"已完成检索：{completed}/{total_queries}")
    del result

search_end = time.perf_counter()
total_search_time = search_end - search_start
average_search_time = total_search_time / total_queries
print("\n185个 Query 检索完成")
print("SeekDB检索总耗时：", f"{total_search_time:.4f}", "秒")
print("平均每个Query检索耗时：", f"{average_search_time:.6f}", "秒")

overall_metrics = {"breed": {}, "species": {}}
for k in K_VALUES:
    overall_metrics["breed"][f"precision_at_{k}"] = (
        breed_match_count[k] / (total_queries * k)
    )
    overall_metrics["breed"][f"hit_at_{k}"] = (
        breed_hit_count[k] / total_queries
    )
    overall_metrics["species"][f"precision_at_{k}"] = (
        species_match_count[k] / (total_queries * k)
    )
    overall_metrics["species"][f"hit_at_{k}"] = (
        species_hit_count[k] / total_queries
    )

print("\n" + "=" * 70)
print("Oxford-IIIT Pet 整体检索评价")
print("=" * 70)
print("\n【品种级 Breed】")
for k in K_VALUES:
    print(
        f"Precision@{k}：",
        f"{overall_metrics['breed'][f'precision_at_{k}']:.4f}",
        f"  ({breed_match_count[k]} / {total_queries * k})",
    )
    print(
        f"Hit@{k}：",
        f"{overall_metrics['breed'][f'hit_at_{k}']:.4f}",
        f"  ({breed_hit_count[k]} / {total_queries})",
    )

print("\n【物种级 Species：cat / dog】")
for k in K_VALUES:
    print(
        f"Precision@{k}：",
        f"{overall_metrics['species'][f'precision_at_{k}']:.4f}",
        f"  ({species_match_count[k]} / {total_queries * k})",
    )
    print(
        f"Hit@{k}：",
        f"{overall_metrics['species'][f'hit_at_{k}']:.4f}",
        f"  ({species_hit_count[k]} / {total_queries})",
    )

per_breed_metrics = []
for breed in sorted(per_breed_stats.keys()):
    stats = per_breed_stats[breed]
    query_count = stats["query_count"]
    breed_result = {
        "breed": breed,
        "query_count": query_count,
    }
    species = None
    for item in query_items:
        if item["breed"] == breed:
            species = item["species"]
            break
    breed_result["species"] = species
    for k in K_VALUES:
        breed_result[f"precision_at_{k}"] = (
            stats["breed_match_count"][k] / (query_count * k)
        )
        breed_result[f"hit_at_{k}"] = (
            stats["breed_hit_count"][k] / query_count
        )
    per_breed_metrics.append(breed_result)

print("\n" + "=" * 70)
print("各品种检索结果")
print("=" * 70)
print(f"{'Breed':30s} {'P@1':>7s} {'P@3':>7s} {'P@5':>7s} {'H@5':>7s}")
print("-" * 65)
for item in per_breed_metrics:
    print(
        f"{item['breed'][:30]:30s} "
        f"{item['precision_at_1']:7.4f} "
        f"{item['precision_at_3']:7.4f} "
        f"{item['precision_at_5']:7.4f} "
        f"{item['hit_at_5']:7.4f}"
    )

print("\n" + "=" * 70)
print("Top-1 品种错误分析")
print("=" * 70)
print("Top-1错误Query数量：", len(top1_misses))
print("Top-1正确Query数量：", total_queries - len(top1_misses))
print("\n前10个 Top-1 错误案例：")
for item in top1_misses[:10]:
    print("\nQuery：", item["query_id"])
    print("正确品种：", item["query_breed"])
    print("Top-1品种：", item["top1_breed"])
    print("Query物种：", item["query_species"])
    print("Top-1物种：", item["top1_species"])
    print("L2距离：", item["distance"])

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
output_data = {
    "experiment": {
        "dataset": "Oxford-IIIT Pet",
        "gallery_count": len(gallery_items),
        "query_count": total_queries,
        "class_count": len(classes),
        "model": MODEL_NAME,
        "vector_dimension": VECTOR_DIM,
        "distance": "l2",
        "top_k": MAX_K,
    },
    "timing": {
        "model_load_seconds": model_end - model_start,
        "query_embedding_seconds": embedding_end - embedding_start,
        "seekdb_search_total_seconds": total_search_time,
        "seekdb_search_average_seconds": average_search_time,
    },
    "overall_metrics": overall_metrics,
    "per_breed_metrics": per_breed_metrics,
    "top1_misses": top1_misses,
    "per_query_results": per_query_results,
}

with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
    json.dump(output_data, f, ensure_ascii=False, indent=2)

print("\n" + "=" * 70)
print("评价结果已保存")
print("=" * 70)
print(OUTPUT_PATH)

del collection
del client
del model
gc.collect()
print("\n" + "=" * 70)
print("Oxford-IIIT Pet 图像检索批量评价完成")
print("=" * 70)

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
BASELINE_PATH = Path("./output/image_retrieval_evaluation.json")
DB_PATH = Path("./seekdb_lab2.db")
OUTPUT_PATH = Path("./output/filtered_retrieval_evaluation.json")
DATABASE_NAME = "lab2"
COLLECTION_NAME = "pet_gallery"
VECTOR_DIM = 512
MAX_K = 5
K_VALUES = [1, 3, 5]
EMBEDDING_BATCH_SIZE = 32
DEVICE = torch.device("cpu")

print("=" * 72)
print("实验2：批量比较纯向量检索与 Metadata 过滤检索")
print("=" * 72)

required_paths = [MODEL_PATH, METADATA_PATH, BASELINE_PATH, DB_PATH]
for path in required_paths:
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
    raise ValueError("Gallery数量异常")
if len(query_items) != 185:
    raise ValueError("Query数量异常")
if len(classes) != 37:
    raise ValueError("品种数量异常")
print("数据数量检查成功")

with open(BASELINE_PATH, "r", encoding="utf-8") as f:
    baseline = json.load(f)
baseline_metrics = baseline["overall_metrics"]
baseline_timing = baseline["timing"]
print("\n③ 07未过滤基准结果读取成功")
print("未过滤 Breed Precision@1：", f"{baseline_metrics['breed']['precision_at_1']:.4f}")
print("未过滤 Breed Precision@3：", f"{baseline_metrics['breed']['precision_at_3']:.4f}")
print("未过滤 Breed Precision@5：", f"{baseline_metrics['breed']['precision_at_5']:.4f}")
print("未过滤 Species Precision@5：", f"{baseline_metrics['species']['precision_at_5']:.4f}")

gallery_species_counts = defaultdict(int)
for item in gallery_items:
    gallery_species_counts[item["species"]] += 1
print("\n④ Gallery物种统计")
print("cat：", gallery_species_counts["cat"])
print("dog：", gallery_species_counts["dog"])
if gallery_species_counts["cat"] != 240:
    raise ValueError("cat Gallery数量异常")
if gallery_species_counts["dog"] != 500:
    raise ValueError("dog Gallery数量异常")

query_paths = []
for item in query_items:
    image_path = Path(item["relative_path"])
    if not image_path.exists():
        raise FileNotFoundError(f"找不到 Query 图片：\n{image_path}")
    query_paths.append(image_path)
print("185张 Query 图片检查成功")

print("\n⑤ 正在加载 OpenCLIP")
model_start = time.perf_counter()
model, _, preprocess = open_clip.create_model_and_transforms(
    model_name=MODEL_NAME,
    pretrained=str(MODEL_PATH),
    device=DEVICE,
)
model.eval()
model_end = time.perf_counter()
print("OpenCLIP加载成功")
print("模型加载耗时：", f"{model_end - model_start:.4f}", "秒")

print("\n⑥ 开始批量生成 Query 向量")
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
print("\nQuery向量生成完成")
print("Query向量矩阵形状：", query_embeddings.shape)
print("Query向量生成耗时：", f"{embedding_end - embedding_start:.4f}", "秒")

expected_shape = (total_queries, VECTOR_DIM)
if query_embeddings.shape != expected_shape:
    raise ValueError("Query向量形状异常")

norms = np.linalg.norm(query_embeddings, axis=1)
print("\n⑦ Query向量归一化检查")
print("最小范数：", float(norms.min()))
print("最大范数：", float(norms.max()))
print("平均范数：", float(norms.mean()))
if not np.allclose(norms, 1.0, atol=1e-4):
    raise ValueError("Query向量归一化异常")
print("Query向量归一化检查成功")

print("\n⑧ 正在打开 SeekDB")
client = pyseekdb.Client(path=str(DB_PATH), database=DATABASE_NAME)
collection = client.get_collection(
    name=COLLECTION_NAME,
    embedding_function=None,
)
print("SeekDB打开成功")
print("Collection记录数量：", collection.count())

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

print("\n⑨ 开始执行185个 species过滤 Top-5 查询")
search_start = time.perf_counter()
for query_index, query_item in enumerate(query_items):
    query_id = query_item["id"]
    query_breed = query_item["breed"]
    query_species = query_item["species"]
    query_vector = query_embeddings[query_index].tolist()
    where_filter = {
        "species": {
            "$eq": query_species
        }
    }
    result = collection.query(
        query_embeddings=query_vector,
        where=where_filter,
        n_results=MAX_K,
        include=["documents", "metadatas", "distances"],
    )

    returned_ids = result["ids"][0]
    returned_documents = result["documents"][0]
    returned_metadatas = result["metadatas"][0]
    returned_distances = result["distances"][0]
    if len(returned_ids) != MAX_K:
        raise ValueError(f"{query_id} 没有返回5条结果")

    breed_matches = []
    species_matches = []
    for metadata_item in returned_metadatas:
        result_breed = metadata_item["breed"]
        result_species = metadata_item["species"]
        breed_matches.append(result_breed == query_breed)
        species_matches.append(result_species == query_species)

    if not all(species_matches):
        raise ValueError(f"species Metadata过滤未正确生效。Query={query_id}")

    for k in K_VALUES:
        breed_match_count[k] += sum(breed_matches[:k])
        breed_hit_count[k] += int(any(breed_matches[:k]))
        species_match_count[k] += sum(species_matches[:k])
        species_hit_count[k] += int(any(species_matches[:k]))

    stats = per_breed_stats[query_breed]
    stats["query_count"] += 1
    for k in K_VALUES:
        stats["breed_match_count"][k] += sum(breed_matches[:k])
        stats["breed_hit_count"][k] += int(any(breed_matches[:k]))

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
            "breed": query_breed,
            "species": query_species,
            "where_filter": where_filter,
            "results": current_results,
        }
    )

    completed = query_index + 1
    if completed % 20 == 0 or completed == total_queries:
        print(f"已完成过滤检索：{completed}/{total_queries}")
    del result

search_end = time.perf_counter()
filtered_search_seconds = search_end - search_start
filtered_average_seconds = filtered_search_seconds / total_queries
print("\n185个过滤 Query 检索完成")
print("过滤检索总耗时：", f"{filtered_search_seconds:.4f}", "秒")
print("平均每个过滤Query耗时：", f"{filtered_average_seconds:.6f}", "秒")

filtered_metrics = {"breed": {}, "species": {}}
for k in K_VALUES:
    filtered_metrics["breed"][f"precision_at_{k}"] = (
        breed_match_count[k] / (total_queries * k)
    )
    filtered_metrics["breed"][f"hit_at_{k}"] = (
        breed_hit_count[k] / total_queries
    )
    filtered_metrics["species"][f"precision_at_{k}"] = (
        species_match_count[k] / (total_queries * k)
    )
    filtered_metrics["species"][f"hit_at_{k}"] = (
        species_hit_count[k] / total_queries
    )

print("\n" + "=" * 72)
print("species过滤后的整体检索评价")
print("=" * 72)
print("\n【Breed】")
for k in K_VALUES:
    print(
        f"Precision@{k}：",
        f"{filtered_metrics['breed'][f'precision_at_{k}']:.4f}",
        f"  ({breed_match_count[k]} / {total_queries * k})",
    )
    print(
        f"Hit@{k}：",
        f"{filtered_metrics['breed'][f'hit_at_{k}']:.4f}",
        f"  ({breed_hit_count[k]} / {total_queries})",
    )

print("\n【Species】")
for k in K_VALUES:
    print(f"Precision@{k}：", f"{filtered_metrics['species'][f'precision_at_{k}']:.4f}")
    print(f"Hit@{k}：", f"{filtered_metrics['species'][f'hit_at_{k}']:.4f}")

print("\n" + "=" * 72)
print("未过滤 VS species过滤")
print("=" * 72)
print("\n【Breed Precision】")
print(f"{'指标':15s}{'未过滤':>12s}{'过滤后':>12s}{'变化':>12s}")
print("-" * 51)
for k in K_VALUES:
    baseline_value = baseline_metrics["breed"][f"precision_at_{k}"]
    filtered_value = filtered_metrics["breed"][f"precision_at_{k}"]
    difference = filtered_value - baseline_value
    print(f"{f'P@{k}':15s}{baseline_value:12.4f}{filtered_value:12.4f}{difference:+12.4f}")

print("\n【Breed Hit】")
print(f"{'指标':15s}{'未过滤':>12s}{'过滤后':>12s}{'变化':>12s}")
print("-" * 51)
for k in K_VALUES:
    baseline_value = baseline_metrics["breed"][f"hit_at_{k}"]
    filtered_value = filtered_metrics["breed"][f"hit_at_{k}"]
    difference = filtered_value - baseline_value
    print(f"{f'H@{k}':15s}{baseline_value:12.4f}{filtered_value:12.4f}{difference:+12.4f}")

print("\n【Species Precision】")
print(f"{'指标':15s}{'未过滤':>12s}{'过滤后':>12s}{'变化':>12s}")
print("-" * 51)
for k in K_VALUES:
    baseline_value = baseline_metrics["species"][f"precision_at_{k}"]
    filtered_value = filtered_metrics["species"][f"precision_at_{k}"]
    difference = filtered_value - baseline_value
    print(f"{f'P@{k}':15s}{baseline_value:12.4f}{filtered_value:12.4f}{difference:+12.4f}")

per_breed_metrics = []
for breed in sorted(per_breed_stats.keys()):
    stats = per_breed_stats[breed]
    query_count = stats["query_count"]
    breed_result = {
        "breed": breed,
        "query_count": query_count,
    }
    for k in K_VALUES:
        breed_result[f"precision_at_{k}"] = (
            stats["breed_match_count"][k] / (query_count * k)
        )
        breed_result[f"hit_at_{k}"] = (
            stats["breed_hit_count"][k] / query_count
        )
    per_breed_metrics.append(breed_result)

print("\n" + "=" * 72)
print("查询耗时记录")
print("=" * 72)
print("07未过滤检索总耗时：", f"{baseline_timing['seekdb_search_total_seconds']:.4f}", "秒")
print("本次过滤检索总耗时：", f"{filtered_search_seconds:.4f}", "秒")
print("\n注意：")
print("两项数据来自两次独立程序运行，受缓存、系统调度、运行顺序等因素影响。")
print("本实验不把它们作为严格性能结论。")

print("\n" + "=" * 72)
print("结果解释注意事项")
print("=" * 72)
print("species过滤后的 Species Precision=1，并不能说明 CLIP 的猫狗识别能力变成100%。")
print("原因是查询条件已经强制要求：")
print("返回结果必须满足 species = Query species。")
print("\n过滤器是在约束候选结果，不是重新训练或增强 CLIP 模型。")

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
output_data = {
    "experiment": {
        "dataset": "Oxford-IIIT Pet",
        "gallery_count": len(gallery_items),
        "query_count": total_queries,
        "model": MODEL_NAME,
        "filter": "species == query species",
    },
    "candidate_counts": {
        "all": len(gallery_items),
        "cat": gallery_species_counts["cat"],
        "dog": gallery_species_counts["dog"],
    },
    "baseline_metrics": baseline_metrics,
    "filtered_metrics": filtered_metrics,
    "timing": {
        "baseline_search_seconds": baseline_timing["seekdb_search_total_seconds"],
        "filtered_search_seconds": filtered_search_seconds,
        "filtered_average_seconds": filtered_average_seconds,
    },
    "per_breed_metrics": per_breed_metrics,
    "top1_misses": top1_misses,
    "per_query_results": per_query_results,
}

with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
    json.dump(output_data, f, ensure_ascii=False, indent=2)
print("\n评价结果已保存：")
print(OUTPUT_PATH)

del collection
del client
del model
gc.collect()

print("\n" + "=" * 72)
print("批量 Metadata过滤对比实验完成")
print("=" * 72)

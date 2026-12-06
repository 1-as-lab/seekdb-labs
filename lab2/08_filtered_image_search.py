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
EVALUATION_PATH = Path("./output/image_retrieval_evaluation.json")
DB_PATH = Path("./seekdb_lab2.db")
OUTPUT_PATH = Path("./output/filtered_image_search_result.json")
DATABASE_NAME = "lab2"
COLLECTION_NAME = "pet_gallery"
TOP_K = 5
VECTOR_DIM = 512
DEVICE = torch.device("cpu")


def precision_at_k(matches, k):
    return sum(matches[:k]) / k


def print_results(title, query_breed, query_species, result):
    returned_ids = result["ids"][0]
    returned_documents = result["documents"][0]
    returned_metadatas = result["metadatas"][0]
    returned_distances = result["distances"][0]
    breed_matches = []
    species_matches = []

    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)

    for i in range(len(returned_ids)):
        rank = i + 1
        result_breed = returned_metadatas[i]["breed"]
        result_species = returned_metadatas[i]["species"]
        breed_match = result_breed == query_breed
        species_match = result_species == query_species
        breed_matches.append(breed_match)
        species_matches.append(species_match)
        distance = returned_distances[i]
        cosine = 1.0 - (distance * distance) / 2.0

        print(f"\n第 {rank} 名")
        print("ID：", returned_ids[i])
        print("图片：", returned_documents[i])
        print("品种：", result_breed)
        print("物种：", result_species)
        print("同品种：", breed_match)
        print("同物种：", species_match)
        print("L2距离：", distance)
        print("近似Cosine：", cosine)

    metrics = {
        "breed_precision_at_1": precision_at_k(breed_matches, 1),
        "breed_precision_at_3": precision_at_k(breed_matches, 3),
        "breed_precision_at_5": precision_at_k(breed_matches, 5),
        "species_precision_at_1": precision_at_k(species_matches, 1),
        "species_precision_at_3": precision_at_k(species_matches, 3),
        "species_precision_at_5": precision_at_k(species_matches, 5),
    }

    simplified_results = []
    for i in range(len(returned_ids)):
        simplified_results.append(
            {
                "rank": i + 1,
                "id": returned_ids[i],
                "image_path": returned_documents[i],
                "breed": returned_metadatas[i]["breed"],
                "species": returned_metadatas[i]["species"],
                "distance": float(returned_distances[i]),
                "breed_match": bool(breed_matches[i]),
                "species_match": bool(species_matches[i]),
            }
        )
    return metrics, simplified_results


print("=" * 70)
print("实验2：SeekDB 图像向量检索 + Metadata 标量过滤")
print("=" * 70)

required_paths = [MODEL_PATH, METADATA_PATH, EVALUATION_PATH, DB_PATH]
for path in required_paths:
    if not path.exists():
        raise FileNotFoundError(f"\n缺少必要文件：\n{path}")
print("① 必要文件检查成功")

with open(METADATA_PATH, "r", encoding="utf-8") as f:
    metadata = json.load(f)
gallery_items = metadata["gallery"]
query_items = metadata["query"]

with open(EVALUATION_PATH, "r", encoding="utf-8") as f:
    evaluation = json.load(f)
per_query_results = evaluation["per_query_results"]
print("\n② 07批量评价结果读取成功")
print("评价Query数量：", len(per_query_results))

selected_query_id = None
for item in per_query_results:
    has_cross_species_result = any(
        not result["species_match"]
        for result in item["results"]
    )
    if has_cross_species_result:
        selected_query_id = item["query_id"]
        break

if selected_query_id is None:
    print("\n没有发现 Top-5 跨物种案例。")
    print("将使用第一张 Query 进行过滤演示。")
    selected_query_id = query_items[0]["id"]
else:
    print("\n③ 找到跨物种检索案例")
    print("Query ID：", selected_query_id)

query_item = None
for item in query_items:
    if item["id"] == selected_query_id:
        query_item = item
        break
if query_item is None:
    raise ValueError(f"无法在 metadata 中找到 Query：{selected_query_id}")

query_id = query_item["id"]
query_breed = query_item["breed"]
query_species = query_item["species"]
query_path = Path(query_item["relative_path"])
print("\n④ 本次过滤实验 Query")
print("Query ID：", query_id)
print("Query图片：", query_path)
print("Query品种：", query_breed)
print("Query物种：", query_species)

unfiltered_candidate_count = len(gallery_items)
filtered_gallery_items = [
    item
    for item in gallery_items
    if item["species"] == query_species
]
filtered_candidate_count = len(filtered_gallery_items)
print("\n⑤ Metadata 条件对应的数据集合")
print("未加过滤的 Gallery 数量：", unfiltered_candidate_count)
print(f"species = {query_species} 的数据数量：", filtered_candidate_count)
print("注意：")
print("这里表示逻辑上的过滤集合大小，不能仅凭这个数字判断 SeekDB 内核使用的是 pre-filter 还是 post-filter。")

print("\n⑥ 正在加载 OpenCLIP")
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

with Image.open(query_path) as image:
    image = image.convert("RGB")
    query_tensor = preprocess(image)
query_tensor = query_tensor.unsqueeze(0).to(DEVICE)

embedding_start = time.perf_counter()
with torch.no_grad():
    query_embedding = model.encode_image(query_tensor)
    query_embedding = (
        query_embedding
        / query_embedding.norm(dim=-1, keepdim=True)
    )
embedding_end = time.perf_counter()

if query_embedding.shape != (1, VECTOR_DIM):
    raise ValueError(f"Query向量形状异常：{query_embedding.shape}")
print("\n⑦ Query向量生成成功")
print("Query向量形状：", tuple(query_embedding.shape))
print("Query向量L2范数：", query_embedding.norm(dim=-1)[0].item())
print("Embedding耗时：", f"{embedding_end - embedding_start:.6f}", "秒")
query_vector = query_embedding[0].cpu().tolist()

print("\n⑧ 正在打开 SeekDB")
client = pyseekdb.Client(path=str(DB_PATH), database=DATABASE_NAME)
collection = client.get_collection(
    name=COLLECTION_NAME,
    embedding_function=None,
)
print("SeekDB打开成功")
print("Collection记录数量：", collection.count())

print("\n⑨ 实验A：纯向量检索")
unfiltered_start = time.perf_counter()
unfiltered_result = collection.query(
    query_embeddings=query_vector,
    n_results=TOP_K,
    include=["documents", "metadatas", "distances"],
)
unfiltered_end = time.perf_counter()
print("纯向量检索耗时：", f"{unfiltered_end - unfiltered_start:.6f}", "秒")

unfiltered_metrics, unfiltered_results = print_results(
    title="实验A：纯向量 Top-5",
    query_breed=query_breed,
    query_species=query_species,
    result=unfiltered_result,
)

print("\n⑩ 实验B：species过滤 + 向量检索")
where_filter = {
    "species": {
        "$eq": query_species
    }
}
print("过滤条件：", where_filter)
filtered_start = time.perf_counter()
filtered_result = collection.query(
    query_embeddings=query_vector,
    where=where_filter,
    n_results=TOP_K,
    include=["documents", "metadatas", "distances"],
)
filtered_end = time.perf_counter()
print("过滤向量检索耗时：", f"{filtered_end - filtered_start:.6f}", "秒")

filtered_metrics, filtered_results = print_results(
    title="实验B：species过滤后的 Top-5",
    query_breed=query_breed,
    query_species=query_species,
    result=filtered_result,
)

for item in filtered_results:
    if item["species"] != query_species:
        raise ValueError(f"Metadata过滤未生效：{item}")
print("\n⑪ Metadata过滤正确性检查成功")
print("过滤后的 Top-5 全部满足：")
print(f"species = {query_species}")

print("\n" + "=" * 70)
print("过滤前后对比")
print("=" * 70)
print("\nQuery：", query_id)
print("品种：", query_breed)
print("物种：", query_species)
print("\n【Breed Precision】")
print("                 未过滤        species过滤")
print("Precision@1：", f"{unfiltered_metrics['breed_precision_at_1']:.4f}", "        ", f"{filtered_metrics['breed_precision_at_1']:.4f}")
print("Precision@3：", f"{unfiltered_metrics['breed_precision_at_3']:.4f}", "        ", f"{filtered_metrics['breed_precision_at_3']:.4f}")
print("Precision@5：", f"{unfiltered_metrics['breed_precision_at_5']:.4f}", "        ", f"{filtered_metrics['breed_precision_at_5']:.4f}")
print("\n【Species Precision】")
print("                 未过滤        species过滤")
print("Precision@1：", f"{unfiltered_metrics['species_precision_at_1']:.4f}", "        ", f"{filtered_metrics['species_precision_at_1']:.4f}")
print("Precision@3：", f"{unfiltered_metrics['species_precision_at_3']:.4f}", "        ", f"{filtered_metrics['species_precision_at_3']:.4f}")
print("Precision@5：", f"{unfiltered_metrics['species_precision_at_5']:.4f}", "        ", f"{filtered_metrics['species_precision_at_5']:.4f}")
print("\n【查询耗时】")
print("未过滤：", f"{unfiltered_end - unfiltered_start:.6f}", "秒")
print("species过滤：", f"{filtered_end - filtered_start:.6f}", "秒")
print("\n重要说明：")
print("单次查询耗时受缓存、系统调度、数据规模等因素影响。")
print("不能根据这一次耗时判断过滤一定更快或更慢。")

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
output_data = {
    "query": {
        "id": query_id,
        "image_path": str(query_path),
        "breed": query_breed,
        "species": query_species,
    },
    "candidate_counts": {
        "unfiltered_gallery": unfiltered_candidate_count,
        "same_species_gallery": filtered_candidate_count,
    },
    "where_filter": where_filter,
    "unfiltered": {
        "search_seconds": unfiltered_end - unfiltered_start,
        "metrics": unfiltered_metrics,
        "results": unfiltered_results,
    },
    "filtered": {
        "search_seconds": filtered_end - filtered_start,
        "metrics": filtered_metrics,
        "results": filtered_results,
    },
}

with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
    json.dump(output_data, f, ensure_ascii=False, indent=2)
print("\n⑫ 实验结果保存成功")
print(OUTPUT_PATH)

del unfiltered_result
del filtered_result
del collection
del client
del model
gc.collect()

print("\n" + "=" * 70)
print("SeekDB Metadata过滤图像检索实验完成")
print("=" * 70)

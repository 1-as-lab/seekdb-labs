from pathlib import Path
import json

import matplotlib.pyplot as plt
from PIL import Image

RESULT_JSON_PATH = Path("./output/image_search_result.json")
OUTPUT_IMAGE_PATH = Path("./output/image_search_result.png")

print("=" * 60)
print("实验2：可视化图像检索结果")
print("=" * 60)

if not RESULT_JSON_PATH.exists():
    raise FileNotFoundError(
        "\n找不到检索结果文件：\n"
        f"{RESULT_JSON_PATH}\n\n"
        "请先运行：\n"
        "python 05_image_search.py"
    )
print("① 检索结果文件检查成功")

with open(RESULT_JSON_PATH, "r", encoding="utf-8") as f:
    result_data = json.load(f)
query = result_data["query"]
results = result_data["results"]
metrics = result_data["metrics"]

print("\n② 检索结果读取成功")
print("Query ID：", query["id"])
print("Query品种：", query["breed"])
print("Top-K：", result_data["top_k"])

if len(results) != 5:
    raise ValueError(
        "本可视化程序要求 Top-5 结果。"
        f"实际结果数量={len(results)}"
    )
print("Top-5数量检查成功")

query_path = Path(query["image_path"])
if not query_path.exists():
    raise FileNotFoundError(f"找不到 Query 图片：\n{query_path}")
for item in results:
    image_path = Path(item["image_path"])
    if not image_path.exists():
        raise FileNotFoundError(f"找不到检索结果图片：\n{image_path}")
print("③ 所有图片文件检查成功")


def load_image(image_path):
    with Image.open(image_path) as image:
        return image.convert("RGB").copy()


query_image = load_image(query_path)
result_images = []
for item in results:
    result_images.append(load_image(Path(item["image_path"])))
print("④ 图片读取成功")

figure, axes = plt.subplots(
    nrows=2,
    ncols=3,
    figsize=(12, 8),
)
axes = axes.flatten()

axes[0].imshow(query_image)
axes[0].set_title(
    "QUERY\n"
    f"{query['breed']}\n"
    f"ID: {query['id']}",
    fontsize=11,
)
axes[0].axis("off")

for index, item in enumerate(results):
    axis_index = index + 1
    axis = axes[axis_index]
    image = result_images[index]
    rank = item["rank"]
    breed = item["breed"]
    distance = item["distance"]
    breed_match = item["breed_match"]
    match_text = "MATCH" if breed_match else "MISS"
    axis.imshow(image)
    axis.set_title(
        f"TOP-{rank}\n"
        f"{breed}\n"
        f"L2={distance:.4f} | {match_text}",
        fontsize=10,
    )
    axis.axis("off")

precision_at_5 = metrics["breed_precision_at_5"]
figure.suptitle(
    "SeekDB Image Similarity Search\n"
    f"Query Breed: {query['breed']} | "
    f"Breed Precision@5: {precision_at_5:.2f}",
    fontsize=14,
)

plt.tight_layout(rect=[0, 0, 1, 0.92])
OUTPUT_IMAGE_PATH.parent.mkdir(parents=True, exist_ok=True)
figure.savefig(
    OUTPUT_IMAGE_PATH,
    dpi=160,
    bbox_inches="tight",
)
print("\n⑤ 可视化图片保存成功")
print(OUTPUT_IMAGE_PATH)
plt.close(figure)

print("\n" + "=" * 60)
print("本次检索可视化总结")
print("=" * 60)
print("Query：", query["id"])
print("Query品种：", query["breed"])
print("Breed Precision@1：", f"{metrics['breed_precision_at_1']:.4f}")
print("Breed Precision@3：", f"{metrics['breed_precision_at_3']:.4f}")
print("Breed Precision@5：", f"{metrics['breed_precision_at_5']:.4f}")
print("\n可视化结果：")
print(OUTPUT_IMAGE_PATH)
print("\n" + "=" * 60)
print("图像检索结果可视化完成")
print("=" * 60)

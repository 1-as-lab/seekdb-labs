from pathlib import Path
from collections import defaultdict
import json
import shutil

from PIL import Image

RAW_ROOT = Path("./data/oxford_pet_raw")
IMAGE_DIR = RAW_ROOT / "images"
ANNOTATION_DIR = RAW_ROOT / "annotations"
TRAINVAL_PATH = ANNOTATION_DIR / "trainval.txt"
TEST_PATH = ANNOTATION_DIR / "test.txt"
OUTPUT_ROOT = Path("./data/pet_small")
GALLERY_DIR = OUTPUT_ROOT / "gallery"
QUERY_DIR = OUTPUT_ROOT / "query"
METADATA_PATH = OUTPUT_ROOT / "metadata.json"

GALLERY_PER_BREED = 20
QUERY_PER_BREED = 5
EXPECTED_CLASS_COUNT = 37

SPECIES_MAP = {
    1: "cat",
    2: "dog",
}


def get_breed_name(image_id):
    parts = image_id.rsplit("_", 1)
    if len(parts) != 2:
        raise ValueError(f"无法从图片ID解析品种：{image_id}")
    return parts[0]


def parse_split_file(file_path, split_name):
    records = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) != 4:
                raise ValueError(
                    "标注格式异常：\n"
                    f"文件={file_path}\n"
                    f"行号={line_number}\n"
                    f"内容={line}"
                )
            image_id = parts[0]
            class_id = int(parts[1])
            species_id = int(parts[2])
            breed_id = int(parts[3])
            if species_id not in SPECIES_MAP:
                raise ValueError(f"未知 species ID：{species_id}")
            breed = get_breed_name(image_id)
            image_path = IMAGE_DIR / f"{image_id}.jpg"
            if not image_path.exists():
                raise FileNotFoundError(
                    "标注中存在图片，但图片文件不存在：\n"
                    f"{image_path}"
                )
            records.append(
                {
                    "image_id": image_id,
                    "class_id": class_id,
                    "species_id": species_id,
                    "species": SPECIES_MAP[species_id],
                    "breed_id": breed_id,
                    "breed": breed,
                    "source_split": split_name,
                    "source_path": str(image_path),
                }
            )
    return records


def group_by_class(records):
    grouped = defaultdict(list)
    for record in records:
        grouped[record["class_id"]].append(record)
    for class_id in grouped:
        grouped[class_id].sort(key=lambda item: item["image_id"])
    return grouped


def verify_image(image_path):
    with Image.open(image_path) as image:
        image.verify()


print("=" * 60)
print("实验2：准备 Oxford-IIIT Pet 小型检索数据集")
print("=" * 60)

required_paths = [IMAGE_DIR, TRAINVAL_PATH, TEST_PATH]
for path in required_paths:
    if not path.exists():
        raise FileNotFoundError(f"\n缺少必要文件或目录：\n{path}")
print("① 原始数据目录检查成功")

all_jpg_paths = sorted(IMAGE_DIR.glob("*.jpg"))
all_jpg_ids = {path.stem for path in all_jpg_paths}
print("\n② 原始图片统计")
print("images目录JPG数量：", len(all_jpg_paths))

print("\n③ 正在读取官方 split")
trainval_records = parse_split_file(TRAINVAL_PATH, "trainval")
test_records = parse_split_file(TEST_PATH, "test")
print("trainval记录数量：", len(trainval_records))
print("test记录数量：", len(test_records))
official_total = len(trainval_records) + len(test_records)
print("官方有效记录总数：", official_total)

trainval_ids = {item["image_id"] for item in trainval_records}
test_ids = {item["image_id"] for item in test_records}
split_overlap = trainval_ids & test_ids
print("\n④ 官方 split 重叠检查")
print("trainval 与 test 重复图片数量：", len(split_overlap))
if len(split_overlap) != 0:
    raise ValueError("官方 trainval 与 test 出现重复图片")
print("官方 split 无重复")

official_ids = trainval_ids | test_ids
unlisted_ids = sorted(all_jpg_ids - official_ids)
print("\n⑤ 未进入官方 split 的 JPG 检查")
print("未进入官方split的图片数量：", len(unlisted_ids))
if len(unlisted_ids) > 0:
    print("前10个未列入split的图片ID：")
    for image_id in unlisted_ids[:10]:
        print(" ", image_id)

trainval_by_class = group_by_class(trainval_records)
test_by_class = group_by_class(test_records)
trainval_class_ids = set(trainval_by_class.keys())
test_class_ids = set(test_by_class.keys())
print("\n⑥ 类别检查")
print("trainval类别数量：", len(trainval_class_ids))
print("test类别数量：", len(test_class_ids))
if len(trainval_class_ids) != EXPECTED_CLASS_COUNT:
    raise ValueError("trainval类别数量不是37")
if len(test_class_ids) != EXPECTED_CLASS_COUNT:
    raise ValueError("test类别数量不是37")
if trainval_class_ids != test_class_ids:
    raise ValueError("trainval和test的类别集合不一致")
print("37个类别检查成功")

for class_id in sorted(trainval_class_ids):
    gallery_count = len(trainval_by_class[class_id])
    query_count = len(test_by_class[class_id])
    if gallery_count < GALLERY_PER_BREED:
        raise ValueError(f"class_id={class_id} trainval图片不足")
    if query_count < QUERY_PER_BREED:
        raise ValueError(f"class_id={class_id} test图片不足")
print("每个类别图片数量检查成功")

print("\n⑦ 准备输出目录")
if OUTPUT_ROOT.exists():
    shutil.rmtree(OUTPUT_ROOT)
GALLERY_DIR.mkdir(parents=True, exist_ok=True)
QUERY_DIR.mkdir(parents=True, exist_ok=True)
print("输出目录准备完成")

gallery_metadata = []
print("\n⑧ 正在生成 Gallery")
for class_id in sorted(trainval_class_ids):
    candidates = trainval_by_class[class_id]
    selected = candidates[:GALLERY_PER_BREED]
    for record in selected:
        source_path = Path(record["source_path"])
        verify_image(source_path)
        destination_path = GALLERY_DIR / source_path.name
        shutil.copy2(source_path, destination_path)
        gallery_metadata.append(
            {
                "id": record["image_id"],
                "file_name": source_path.name,
                "relative_path": str(destination_path),
                "class_id": record["class_id"],
                "breed": record["breed"],
                "species_id": record["species_id"],
                "species": record["species"],
                "breed_id": record["breed_id"],
                "split": "gallery",
                "source_split": "trainval",
            }
        )
print("Gallery生成完成")
print("Gallery图片数量：", len(gallery_metadata))

query_metadata = []
print("\n⑨ 正在生成 Query")
for class_id in sorted(test_class_ids):
    candidates = test_by_class[class_id]
    selected = candidates[:QUERY_PER_BREED]
    for record in selected:
        source_path = Path(record["source_path"])
        verify_image(source_path)
        destination_path = QUERY_DIR / source_path.name
        shutil.copy2(source_path, destination_path)
        query_metadata.append(
            {
                "id": record["image_id"],
                "file_name": source_path.name,
                "relative_path": str(destination_path),
                "class_id": record["class_id"],
                "breed": record["breed"],
                "species_id": record["species_id"],
                "species": record["species"],
                "breed_id": record["breed_id"],
                "split": "query",
                "source_split": "test",
            }
        )
print("Query生成完成")
print("Query图片数量：", len(query_metadata))

gallery_ids = {item["id"] for item in gallery_metadata}
query_ids = {item["id"] for item in query_metadata}
gallery_query_overlap = gallery_ids & query_ids
print("\n⑩ Gallery / Query 重叠检查")
print("重复图片数量：", len(gallery_query_overlap))
if len(gallery_query_overlap) != 0:
    raise ValueError("Gallery 与 Query 出现重复图片")
print("Gallery 与 Query 完全独立")

expected_gallery_count = EXPECTED_CLASS_COUNT * GALLERY_PER_BREED
expected_query_count = EXPECTED_CLASS_COUNT * QUERY_PER_BREED
if len(gallery_metadata) != expected_gallery_count:
    raise ValueError("Gallery最终数量异常")
if len(query_metadata) != expected_query_count:
    raise ValueError("Query最终数量异常")
print("\n⑪ 最终数量检查成功")

class_info = {}
for record in trainval_records:
    class_id = record["class_id"]
    if class_id not in class_info:
        class_info[class_id] = {
            "class_id": class_id,
            "breed": record["breed"],
            "species_id": record["species_id"],
            "species": record["species"],
        }
classes = [class_info[class_id] for class_id in sorted(class_info)]

cat_classes = [item for item in classes if item["species"] == "cat"]
dog_classes = [item for item in classes if item["species"] == "dog"]
print("\n⑫ 品种统计")
print("猫品种数量：", len(cat_classes))
print("狗品种数量：", len(dog_classes))

metadata = {
    "dataset": "Oxford-IIIT Pet",
    "config": {
        "gallery_source": "official trainval",
        "query_source": "official test",
        "gallery_per_breed": GALLERY_PER_BREED,
        "query_per_breed": QUERY_PER_BREED,
        "class_count": EXPECTED_CLASS_COUNT,
    },
    "source_statistics": {
        "jpg_file_count": len(all_jpg_paths),
        "trainval_count": len(trainval_records),
        "test_count": len(test_records),
        "official_split_total": official_total,
        "unlisted_jpg_count": len(unlisted_ids),
    },
    "small_dataset_statistics": {
        "gallery_count": len(gallery_metadata),
        "query_count": len(query_metadata),
        "cat_breed_count": len(cat_classes),
        "dog_breed_count": len(dog_classes),
    },
    "classes": classes,
    "gallery": gallery_metadata,
    "query": query_metadata,
}

with open(METADATA_PATH, "w", encoding="utf-8") as f:
    json.dump(metadata, f, ensure_ascii=False, indent=2)
print("\n⑬ metadata.json 保存成功")
print(METADATA_PATH)

first_gallery = gallery_metadata[0]
print("\n" + "=" * 60)
print("第一个 Gallery 样本")
print("=" * 60)
print("ID：", first_gallery["id"])
print("品种：", first_gallery["breed"])
print("物种：", first_gallery["species"])
print("图片：", first_gallery["relative_path"])

first_query = query_metadata[0]
print("\n" + "=" * 60)
print("第一个 Query 样本")
print("=" * 60)
print("ID：", first_query["id"])
print("品种：", first_query["breed"])
print("物种：", first_query["species"])
print("图片：", first_query["relative_path"])

print("\n" + "=" * 60)
print("Oxford-IIIT Pet 小型检索数据集准备完成")
print("=" * 60)

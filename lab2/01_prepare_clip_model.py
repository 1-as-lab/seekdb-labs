from pathlib import Path
import gc
import hashlib
import time

import open_clip
import torch

MODEL_NAME = "ViT-B-32-quickgelu"

SOURCE_PATH = (
    Path.home()
    / "seekdb-labs"
    / "models"
    / "clip-vit-b-32"
    / "ViT-B-32.pt"
)

OUTPUT_PATH = (
    Path.home()
    / "seekdb-labs"
    / "models"
    / "clip-vit-b-32"
    / "ViT-B-32-openclip-state-dict.pt"
)

EXPECTED_SHA256 = (
    "40d365715913c9da98579312b702a82c"
    "18be219cc2a73407c4526f58eba950af"
)

METADATA_KEYS = [
    "input_resolution",
    "context_length",
    "vocab_size",
]


def calculate_sha256(file_path, chunk_size=1024 * 1024):
    sha256 = hashlib.sha256()
    with open(file_path, "rb") as f:
        while True:
            data = f.read(chunk_size)
            if not data:
                break
            sha256.update(data)
    return sha256.hexdigest()


print("=" * 60)
print("实验2：准备 OpenCLIP 本地权重")
print("=" * 60)
print("模型结构：", MODEL_NAME)
print("\n原始模型文件：")
print(SOURCE_PATH)
print("\n转换后模型文件：")
print(OUTPUT_PATH)

if not SOURCE_PATH.exists():
    raise FileNotFoundError(
        "\n找不到原始 CLIP 模型文件：\n"
        f"{SOURCE_PATH}"
    )

file_size_mb = SOURCE_PATH.stat().st_size / 1024 / 1024
print("\n① 原始模型文件检查成功")
print("文件大小：", f"{file_size_mb:.2f}", "MB")

print("\n② 正在校验 SHA256")
sha_start = time.perf_counter()
actual_sha256 = calculate_sha256(SOURCE_PATH)
sha_end = time.perf_counter()
print("实际 SHA256：")
print(actual_sha256)
print("预期 SHA256：")
print(EXPECTED_SHA256)

if actual_sha256 != EXPECTED_SHA256:
    raise ValueError("SHA256 不一致。停止处理模型文件。")

print("SHA256 校验成功")
print("校验耗时：", f"{sha_end - sha_start:.2f}", "秒")

print("\n③ 正在加载 OpenAI CLIP TorchScript 模型")
load_start = time.perf_counter()
openai_model = torch.jit.load(
    str(SOURCE_PATH),
    map_location="cpu",
)
openai_model.eval()
load_end = time.perf_counter()
print("TorchScript 模型加载成功")
print("加载耗时：", f"{load_end - load_start:.2f}", "秒")

print("\n④ 正在提取原始 state_dict")
original_state_dict = dict(openai_model.state_dict())
print("原始参数/字段数量：", len(original_state_dict))

print("\n⑤ 检查 OpenAI TorchScript 元数据")
for key in METADATA_KEYS:
    if key in original_state_dict:
        print(f"发现元数据字段：{key}")
        print("字段值：", original_state_dict[key])
    else:
        print(f"未发现字段：{key}")

print("\n⑥ 正在清理 state_dict")
clean_state_dict = original_state_dict.copy()
removed_keys = []
for key in METADATA_KEYS:
    if key in clean_state_dict:
        clean_state_dict.pop(key)
        removed_keys.append(key)

print("已删除字段：", removed_keys)
print("清理后参数数量：", len(clean_state_dict))

expected_clean_count = len(original_state_dict) - len(removed_keys)
if len(clean_state_dict) != expected_clean_count:
    raise ValueError("state_dict 清理后的数量异常")
print("参数数量检查成功")

print("\n清理后的前 10 个参数名称：")
for index, key in enumerate(clean_state_dict.keys()):
    if index >= 10:
        break
    print(f"{index + 1}.", key)

print("\n⑦ 正在保存清理后的权重")
save_start = time.perf_counter()
torch.save(clean_state_dict, OUTPUT_PATH)
save_end = time.perf_counter()
print("权重保存成功")
print("保存耗时：", f"{save_end - save_start:.2f}", "秒")

del openai_model
del original_state_dict
gc.collect()

print("\n⑧ 正在重新读取清理后的权重")
check_state_dict = torch.load(
    OUTPUT_PATH,
    map_location="cpu",
    weights_only=True,
)
print("重新读取成功")
print("重新读取参数数量：", len(check_state_dict))

if len(check_state_dict) != len(clean_state_dict):
    raise ValueError("保存前后参数数量不一致")
print("保存完整性检查成功")

print("\n⑨ 正在创建 OpenCLIP 模型结构")
model_start = time.perf_counter()
test_model = open_clip.create_model(
    model_name=MODEL_NAME,
    pretrained=None,
    device="cpu",
)
model_end = time.perf_counter()
print("OpenCLIP 模型结构创建成功")
print("创建耗时：", f"{model_end - model_start:.2f}", "秒")

print("\n⑩ 正在执行 strict=True 权重兼容性验证")
validation_start = time.perf_counter()
load_result = test_model.load_state_dict(
    check_state_dict,
    strict=True,
)
validation_end = time.perf_counter()
print("strict=True 加载成功")
print("Missing keys：", load_result.missing_keys)
print("Unexpected keys：", load_result.unexpected_keys)
print("兼容性验证耗时：", f"{validation_end - validation_start:.2f}", "秒")

if len(load_result.missing_keys) != 0:
    raise ValueError("仍存在 Missing Keys")
if len(load_result.unexpected_keys) != 0:
    raise ValueError("仍存在 Unexpected Keys")

print("\n模型结构与权重完全匹配")
output_size_mb = OUTPUT_PATH.stat().st_size / 1024 / 1024
print("\n输出权重大小：", f"{output_size_mb:.2f}", "MB")

del test_model
del check_state_dict
del clean_state_dict
gc.collect()

print("\n" + "=" * 60)
print("OpenCLIP 权重准备完成")
print("=" * 60)
print("后续实验统一使用：")
print(OUTPUT_PATH)

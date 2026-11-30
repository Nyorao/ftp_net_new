import argparse
import os

import numpy as np
from PIL import Image
from tqdm import tqdm


# 标签是 preprocess/mha2png.py 中 converter_mask 转换后的连续索引：
# 背景 0，椎体 1-9，椎管 10，椎间盘 11-19。
ANATOMY_TEXT_MAP = {
    11: "intervertebral disc L5/S", 1: "vertebra L5",
    12: "intervertebral disc L4/L5", 2: "vertebra L4",
    13: "intervertebral disc L3/L4", 3: "vertebra L3",
    14: "intervertebral disc L2/L3", 4: "vertebra L2",
    15: "intervertebral disc L1/L2", 5: "vertebra L1",
    16: "intervertebral disc T12/L1", 6: "vertebra T12",
    17: "intervertebral disc T11/T12", 7: "vertebra T11",
    18: "intervertebral disc T10/T11", 8: "vertebra T10",
    19: "intervertebral disc T9/T10", 9: "vertebra T9",
}

# 严格保持用户给定模板中从下到上的类别顺序。
BOTTOM_TO_TOP_ORDER = [
    11, 1, 12, 2, 13, 3, 14, 4, 15, 5, 16, 6, 17, 7, 18, 8, 19, 9
]
SPINAL_CANAL_LABEL = 10
BACKGROUND_LABEL = 0
KNOWN_LABELS = {BACKGROUND_LABEL, SPINAL_CANAL_LABEL, *ANATOMY_TEXT_MAP}
PROMPT_PREFIX = "An MR image of a spine, from bottom to top containing "
SPINAL_CANAL_TEXT = "the spinal canal located on the right side"
IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg")
DEFAULT_SPLIT_ROOT = "/data/zhp/SPIDER/for_ftp_v7"


def generate_dynamic_text(mask_array):
    """根据一张真实标签掩码中存在的类别，生成指定模板的文本提示。"""
    present_labels = {int(label) for label in np.unique(mask_array)}
    unknown_labels = present_labels - KNOWN_LABELS
    if unknown_labels:
        raise ValueError(f"掩码包含未知标签值: {sorted(unknown_labels)}")

    found_parts = [
        ANATOMY_TEXT_MAP[label]
        for label in BOTTOM_TO_TOP_ORDER
        if label in present_labels
    ]
    has_spinal_canal = SPINAL_CANAL_LABEL in present_labels

    # 只有背景时没有可写入模板的解剖类别。
    if not found_parts and not has_spinal_canal:
        return "An MR image of a spine."

    text = PROMPT_PREFIX + ", ".join(found_parts)
    if has_spinal_canal:
        if found_parts:
            text += " and "
        text += SPINAL_CANAL_TEXT
    return text + "."


def _list_image_files(directory):
    return sorted(
        filename
        for filename in os.listdir(directory)
        if os.path.isfile(os.path.join(directory, filename))
        and filename.lower().endswith(IMAGE_EXTENSIONS)
    )


def _validate_sample_pairs(image_dir, label_dir, subset):
    """确保每个划分内的 MR 图像和真实标签严格一一对应。"""
    image_files = set(_list_image_files(image_dir))
    label_files = set(_list_image_files(label_dir))
    missing_labels = sorted(image_files - label_files)
    missing_images = sorted(label_files - image_files)
    if missing_labels or missing_images:
        details = []
        if missing_labels:
            details.append(
                f"{len(missing_labels)} 张图像缺少同名标签，例如 {missing_labels[:3]}"
            )
        if missing_images:
            details.append(
                f"{len(missing_images)} 张标签缺少同名图像，例如 {missing_images[:3]}"
            )
        raise RuntimeError(f"[{subset}] 图像/标签不匹配: " + "; ".join(details))
    return sorted(label_files)


def _load_sample_mask(image_path, label_path):
    """实际打开一对 MR/标签图片，核验尺寸后返回标签像素。"""
    with Image.open(image_path) as image, Image.open(label_path) as mask:
        if image.size != mask.size:
            raise ValueError(
                f"图像和标签尺寸不一致: image={image.size}, label={mask.size}, "
                f"sample={image_path}"
            )
        image.verify()
        mask_array = np.array(mask)

    # 类别掩码必须是单通道；RGB/RGBA 往往意味着标签被错误地彩色化。
    if mask_array.ndim != 2:
        raise ValueError(
            f"标签必须是单通道二维图像，实际 shape={mask_array.shape}: {label_path}"
        )
    return mask_array


def process_text_generation(split_root_path, check_only=False):
    """核验 train/valid/test，并按每张真实标签生成对应文本。"""
    total_samples = 0
    processed_subsets = 0

    for subset in ("train", "valid", "test"):
        subset_dir = os.path.join(split_root_path, subset)
        image_dir = os.path.join(subset_dir, "image")
        label_dir = os.path.join(subset_dir, "label")
        text_dir = os.path.join(subset_dir, "text")

        if not os.path.isdir(subset_dir):
            print(f"[{subset}] 划分目录不存在，跳过: {subset_dir}")
            continue
        if not os.path.isdir(image_dir) or not os.path.isdir(label_dir):
            raise FileNotFoundError(
                f"[{subset}] 必须同时存在 image 和 label 目录: {subset_dir}"
            )

        label_files = _validate_sample_pairs(image_dir, label_dir, subset)
        if not check_only:
            os.makedirs(text_dir, exist_ok=True)

        action = "核验" if check_only else "生成"
        print(f"[{subset}] 正在{action} {len(label_files)} 个文本提示...")
        seen_text_names = set()
        for filename in tqdm(label_files, desc=f"{action} {subset}"):
            image_path = os.path.join(image_dir, filename)
            label_path = os.path.join(label_dir, filename)
            prompt_text = generate_dynamic_text(
                _load_sample_mask(image_path, label_path)
            )

            text_name = f"{os.path.splitext(filename)[0]}.txt"
            if text_name in seen_text_names:
                raise RuntimeError(f"[{subset}] 多个标签会写入同一文本文件: {text_name}")
            seen_text_names.add(text_name)

            if not check_only:
                text_path = os.path.join(text_dir, text_name)
                with open(text_path, "w", encoding="utf-8") as file:
                    file.write(prompt_text)

        total_samples += len(label_files)
        processed_subsets += 1

    if processed_subsets == 0:
        raise FileNotFoundError(f"未找到任何数据集划分: {split_root_path}")

    action = "核验" if check_only else "生成"
    print(f"完成：共{action} {processed_subsets} 个划分、{total_samples} 个真实样本。")
    return total_samples


def parse_args():
    parser = argparse.ArgumentParser(
        description="根据已划分数据集的真实标签掩码生成脊柱 MR 文本提示。"
    )
    parser.add_argument(
        "split_root",
        nargs="?",
        default=DEFAULT_SPLIT_ROOT,
        help=f"包含 train/valid/test 的数据集根目录（默认: {DEFAULT_SPLIT_ROOT}）",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="只核验图像/标签配对、标签值和可生成性，不覆盖文本文件。",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    process_text_generation(args.split_root, check_only=args.check_only)

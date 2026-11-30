"""将单张脊柱 MRI 切片提交给 Qwen3.8-Flash，并保存英文提示词。"""

import argparse
import base64
import mimetypes
import os
from http import HTTPStatus
from pathlib import Path


MODEL_NAME = "qwen3.8-flash"
BASE_HTTP_API_URL = "https://dashscope.aliyuncs.com/api/v1"
IMAGE_DIR = Path(
    "/data/zhp/dateset_spine copy/spider/slice_png_order/test/image"
)
OUTPUT_DIR = Path(
    "/data/zhp/dateset_spine copy/spider/slice_png_order/test/"
    "text_qwen1.8flash"
)

# 使用首个病例的中央矢状切片作为默认单样本，避免选择通常信息较少的边缘切片。
DEFAULT_IMAGE = IMAGE_DIR / "SPIDER_184_11_23.png"

ANATOMY_PARTS = [
    "intervertebral disc L5/S",
    "vertebra L5",
    "intervertebral disc L4/L5",
    "vertebra L4",
    "intervertebral disc L3/L4",
    "vertebra L3",
    "intervertebral disc L2/L3",
    "vertebra L2",
    "intervertebral disc L1/L2",
    "vertebra L1",
    "intervertebral disc T12/L1",
    "vertebra T12",
    "intervertebral disc T11/T12",
    "vertebra T11",
    "intervertebral disc T10/T11",
    "vertebra T10",
    "intervertebral disc T9/T10",
    "vertebra T9",
]
PROMPT_PREFIX = "An MR image of a spine, from bottom to top containing "
SPINAL_CANAL_TEXT = "the spinal canal located on the right side"
FULL_TEMPLATE = (
    PROMPT_PREFIX
    + ", ".join(ANATOMY_PARTS)
    + " and "
    + SPINAL_CANAL_TEXT
    + "."
)

QUESTION = f"""请识别这张 MRI 图像中实际可见的椎体、椎间盘和椎管。

请严格按照下面英文模板的句式，只删除图像中不存在或不可见的解剖部分；不得增加、改写或重新排序任何部分：
{FULL_TEMPLATE}

要求：
1. 剩余解剖结构必须保持模板中从下到上的顺序。
2. 只依据当前这张切片判断，不要猜测切片外或不可见的结构。
3. 如果椎管可见，保留“the spinal canal located on the right side”；否则删除它以及前面的“and”。
4. 只输出一行英文结果，不要输出解释、引号、Markdown、序号或其他内容。"""


def encode_image_as_data_url(image_path):
    """将本地图片编码为 DashScope 支持的 Base64 Data URL。"""
    mime_type, _ = mimetypes.guess_type(image_path.name)
    if mime_type not in {"image/png", "image/jpeg", "image/webp"}:
        raise ValueError(
            f"不支持或无法识别的图片格式: {image_path} (MIME={mime_type})"
        )

    encoded = base64.b64encode(image_path.read_bytes()).decode("ascii")
    return f"data:{mime_type};base64,{encoded}"


def extract_response_text(response):
    """检查 DashScope 状态并提取最终文本回复。"""
    if response.status_code != HTTPStatus.OK:
        raise RuntimeError(
            "DashScope 调用失败: "
            f"status={response.status_code}, "
            f"code={getattr(response, 'code', None)}, "
            f"message={getattr(response, 'message', None)}, "
            f"request_id={getattr(response, 'request_id', None)}"
        )

    try:
        content = response.output.choices[0].message.content
        for item in content:
            if "text" in item and item["text"]:
                return item["text"].strip()
    except (AttributeError, IndexError, KeyError, TypeError) as error:
        raise RuntimeError(f"DashScope 返回结构异常: {response}") from error

    raise RuntimeError(f"DashScope 响应中没有文本结果: {response}")


def validate_template_sentence(text):
    """确认回复只能由完整模板删除若干解剖类别得到。"""
    if "\n" in text or "\r" in text:
        raise ValueError("模型输出不是单行文本")
    if text == "An MR image of a spine.":
        return
    if not text.startswith(PROMPT_PREFIX) or not text.endswith("."):
        raise ValueError("模型输出不符合指定的英文句首或句末格式")

    body = text[len(PROMPT_PREFIX):-1]
    has_spinal_canal = False
    canal_suffix = " and " + SPINAL_CANAL_TEXT
    if body == SPINAL_CANAL_TEXT:
        anatomy_text = ""
        has_spinal_canal = True
    elif body.endswith(canal_suffix):
        anatomy_text = body[:-len(canal_suffix)]
        has_spinal_canal = True
    else:
        anatomy_text = body

    returned_parts = anatomy_text.split(", ") if anatomy_text else []
    if len(returned_parts) != len(set(returned_parts)):
        raise ValueError("模型输出包含重复的解剖结构")
    if any(part not in ANATOMY_PARTS for part in returned_parts):
        raise ValueError("模型输出包含模板之外或被改写的解剖结构")

    expected_order = [part for part in ANATOMY_PARTS if part in returned_parts]
    if returned_parts != expected_order:
        raise ValueError("模型输出没有保持从下到上的模板顺序")

    rebuilt = PROMPT_PREFIX + ", ".join(returned_parts)
    if has_spinal_canal:
        if returned_parts:
            rebuilt += " and "
        rebuilt += SPINAL_CANAL_TEXT
    rebuilt += "."
    if rebuilt != text:
        raise ValueError("模型输出不是通过删除模板中不存在的部分得到的")


def call_qwen(image_path, api_key):
    try:
        import dashscope
    except ImportError as error:
        raise RuntimeError(
            "未安装 dashscope，请先执行: pip install -U dashscope"
        ) from error

    dashscope.base_http_api_url = BASE_HTTP_API_URL
    messages = [
        {
            "role": "user",
            "content": [
                {"image": encode_image_as_data_url(image_path)},
                {"text": QUESTION},
            ],
        }
    ]
    response = dashscope.MultiModalConversation.call(
        api_key=api_key,
        model=MODEL_NAME,
        messages=messages,
        enable_thinking=False,
    )
    return extract_response_text(response)


def parse_args():
    parser = argparse.ArgumentParser(
        description="用 Qwen3.8-Flash 为一张脊柱 MRI 切片生成文本提示。"
    )
    parser.add_argument(
        "--image",
        type=Path,
        default=DEFAULT_IMAGE,
        help=f"待上传的单张切片（默认: {DEFAULT_IMAGE}）",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUTPUT_DIR,
        help=f"文本输出目录（默认: {OUTPUT_DIR}）",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="仅检查路径并显示请求信息，不调用 API、不产生费用。",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    image_path = args.image.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()

    if not image_path.is_file():
        raise FileNotFoundError(f"找不到待上传图片: {image_path}")
    output_path = output_dir / f"{image_path.stem}.txt"

    print(f"模型: {MODEL_NAME}")
    print(f"图片: {image_path}")
    print(f"输出: {output_path}")
    if args.dry_run:
        print("dry-run 完成：未调用 API，也未写入文本文件。")
        return

    api_key = os.getenv("DASHSCOPE_API_KEY")
    if not api_key:
        raise RuntimeError(
            "环境变量 DASHSCOPE_API_KEY 未设置；请先设置 API Key 再运行。"
        )

    answer = call_qwen(image_path, api_key)
    validate_template_sentence(answer)

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path.write_text(answer, encoding="utf-8")
    print(f"Qwen 返回: {answer}")
    print(f"已保存: {output_path}")


if __name__ == "__main__":
    main()

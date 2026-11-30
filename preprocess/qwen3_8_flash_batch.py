"""批量为 SPIDER train/test 切片生成 Qwen3.8-Flash 文本提示。"""

import argparse
import json
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

try:
    from .qwen3_8_flash_single_sample import (
        MODEL_NAME as FLASH_MODEL_NAME,
        call_qwen as call_qwen_flash,
        validate_template_sentence,
    )
    from .qwen3_8_max_client import (
        MODEL_NAME as MAX_MODEL_NAME,
        call_qwen as call_qwen_max,
    )
    from .gen_text2 import generate_dynamic_text, _load_sample_mask
except ImportError:
    from qwen3_8_flash_single_sample import (
        MODEL_NAME as FLASH_MODEL_NAME,
        call_qwen as call_qwen_flash,
        validate_template_sentence,
    )
    from qwen3_8_max_client import (
        MODEL_NAME as MAX_MODEL_NAME,
        call_qwen as call_qwen_max,
    )
    from gen_text2 import generate_dynamic_text, _load_sample_mask


DEFAULT_ROOT = Path(
    "/data/zhp/dateset_spine copy/spider/slice_png_order"
)
DEFAULT_ENV_FILE = Path(__file__).resolve().parents[1] / ".env"
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}
PROXY_ENVIRONMENT_VARIABLES = (
    "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY",
    "http_proxy", "https_proxy", "all_proxy",
)


def load_api_key(env_file):
    """优先读取进程环境，否则从 .env 中读取且不回显密钥。"""
    api_key = os.getenv("DASHSCOPE_API_KEY")
    if api_key:
        return api_key
    if not env_file.is_file():
        raise RuntimeError(
            f"未设置 DASHSCOPE_API_KEY，且找不到环境文件: {env_file}"
        )

    for raw_line in env_file.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export "):].lstrip()
        if "=" not in line:
            continue
        name, value = line.split("=", 1)
        if name.strip() != "DASHSCOPE_API_KEY":
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
            value = value[1:-1]
        if not value:
            raise RuntimeError(f"{env_file} 中的 DASHSCOPE_API_KEY 为空")
        return value

    raise RuntimeError(f"{env_file} 中不存在 DASHSCOPE_API_KEY")


MODEL_CONFIGS = {
    FLASH_MODEL_NAME: {
        "call": call_qwen_flash,
        "output_dir": "qwen_text",
        "failure_report": "qwen_text_failures.jsonl",
        "gt_on_rejection": False,
    },
    MAX_MODEL_NAME: {
        "call": call_qwen_max,
        "output_dir": "qwen_text_3.8max",
        "failure_report": "qwen_text_3.8max_failures.jsonl",
        "gt_on_rejection": True,
    },
}


def list_image_output_pairs(root, subsets, output_dir_name, overwrite=False):
    """建立 image/<name> 到 qwen_text/<stem>.txt 的严格一一映射。"""
    pending = []
    skipped = []

    for subset in subsets:
        image_dir = root / subset / "image"
        output_dir = root / subset / output_dir_name
        if not image_dir.is_dir():
            raise FileNotFoundError(f"找不到图片目录: {image_dir}")

        images = sorted(
            path
            for path in image_dir.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )
        if not images:
            raise RuntimeError(f"图片目录为空: {image_dir}")

        stems = [path.stem for path in images]
        if len(stems) != len(set(stems)):
            raise RuntimeError(f"[{subset}] 存在同 stem 的图片，无法唯一映射文本")

        for image_path in images:
            output_path = output_dir / f"{image_path.stem}.txt"
            if output_path.is_file() and not overwrite:
                try:
                    existing = output_path.read_text(encoding="utf-8").strip()
                    validate_template_sentence(existing)
                    skipped.append((subset, image_path, output_path))
                    continue
                except (OSError, UnicodeError, ValueError):
                    pass
            pending.append((subset, image_path, output_path))

    return pending, skipped


def save_text_atomically(output_path, text):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_suffix(
        f"{output_path.suffix}.{os.getpid()}.tmp"
    )
    try:
        temporary_path.write_text(text, encoding="utf-8")
        os.replace(temporary_path, output_path)
    finally:
        temporary_path.unlink(missing_ok=True)


def is_server_image_rejection(error):
    """识别百炼内容安全对输入图像的永久拒绝，而非临时网络错误。"""
    message = str(error).lower()
    return (
        "data_inspection_failed" in message
        or "input image data may contain inappropriate content" in message
    )


def generate_gt_fallback(image_path):
    """从同名 GT 掩码生成与 Qwen 要求完全相同的标准模板文本。"""
    label_path = image_path.parent.parent / "label" / image_path.name
    if not label_path.is_file():
        raise FileNotFoundError(f"服务端拒绝图片，且找不到同名 GT 标签: {label_path}")
    answer = generate_dynamic_text(_load_sample_mask(image_path, label_path))
    validate_template_sentence(answer)
    return answer, label_path


def process_one(
    item, api_key, retries, call_function, gt_on_rejection=False
):
    subset, image_path, output_path = item
    last_error = None

    for attempt in range(1, retries + 1):
        try:
            answer = call_function(image_path, api_key)
            validate_template_sentence(answer)
            save_text_atomically(output_path, answer)
            return {
                "ok": True,
                "subset": subset,
                "image": str(image_path),
                "output": str(output_path),
                "attempts": attempt,
            }
        except Exception as error:  # 单张失败不能中止其余 4212 张任务
            last_error = error
            if gt_on_rejection and is_server_image_rejection(error):
                try:
                    answer, label_path = generate_gt_fallback(image_path)
                    save_text_atomically(output_path, answer)
                    return {
                        "ok": True,
                        "subset": subset,
                        "image": str(image_path),
                        "output": str(output_path),
                        "attempts": attempt,
                        "source": "gt_fallback",
                        "label": str(label_path),
                        "rejection": f"{type(error).__name__}: {error}",
                    }
                except Exception as fallback_error:
                    last_error = RuntimeError(
                        f"服务器拒绝: {error}; GT 回退失败: {fallback_error}"
                    )
                    break
            if attempt < retries:
                time.sleep(min(2 ** (attempt - 1), 8) + random.random())

    return {
        "ok": False,
        "subset": subset,
        "image": str(image_path),
        "output": str(output_path),
        "attempts": retries,
        "error": f"{type(last_error).__name__}: {last_error}",
    }


def write_failure_report(root, failures, report_name):
    report_path = root / report_name
    if not failures:
        report_path.unlink(missing_ok=True)
        return None

    with report_path.open("w", encoding="utf-8") as file:
        for failure in failures:
            file.write(json.dumps(failure, ensure_ascii=False) + "\n")
    return report_path


def parse_args():
    parser = argparse.ArgumentParser(
        description="上传 SPIDER 切片到 Qwen3.8-Flash，并保存同名文本。"
    )
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument(
        "--model",
        choices=tuple(MODEL_CONFIGS),
        default=FLASH_MODEL_NAME,
        help=f"调用模型（默认: {FLASH_MODEL_NAME}）",
    )
    parser.add_argument(
        "--env-file",
        type=Path,
        default=DEFAULT_ENV_FILE,
        help=f"API Key 环境文件（默认: {DEFAULT_ENV_FILE}）",
    )
    parser.add_argument(
        "--subsets",
        nargs="+",
        choices=("train", "valid", "test"),
        default=("train", "valid", "test"),
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="并发请求数（默认: 4）",
    )
    parser.add_argument(
        "--retries",
        type=int,
        default=3,
        help="每张图片最大尝试次数（默认: 3）",
    )
    parser.add_argument(
        "--limit",
        type=int,
        help="只处理排序后的前 N 张待处理图片，用于小规模测试。",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="重新调用并覆盖已有且格式正确的文本；默认断点续跑并跳过。",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="只核对映射和数量，不调用 API、不写文件。",
    )
    parser.add_argument(
        "--use-system-proxy",
        action="store_true",
        help="使用系统 HTTP/HTTPS 代理；默认直连 DashScope。",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    if args.workers < 1 or args.retries < 1:
        raise ValueError("--workers 和 --retries 必须大于等于 1")
    if args.limit is not None and args.limit < 1:
        raise ValueError("--limit 必须大于等于 1")

    root = args.root.expanduser().resolve()
    model_config = MODEL_CONFIGS[args.model]
    pending, skipped = list_image_output_pairs(
        root,
        args.subsets,
        model_config["output_dir"],
        overwrite=args.overwrite,
    )
    if args.limit is not None:
        pending = pending[:args.limit]

    print(f"模型: {args.model}")
    print(f"数据集: {root}")
    print(f"划分: {', '.join(args.subsets)}")
    print(f"待处理: {len(pending)}，已存在且有效: {len(skipped)}")
    if pending:
        print(f"首项: {pending[0][1]} -> {pending[0][2]}")
        print(f"末项: {pending[-1][1]} -> {pending[-1][2]}")
    if args.dry_run:
        print("dry-run 完成：没有调用 API，也没有写入文件。")
        return
    if not pending:
        print("所有目标文本均已存在且格式有效，无需调用 API。")
        return

    if not args.use_system_proxy:
        for variable in PROXY_ENVIRONMENT_VARIABLES:
            os.environ.pop(variable, None)
        print("网络: 直连 DashScope（已忽略系统 HTTP/HTTPS 代理）")

    api_key = load_api_key(args.env_file.expanduser().resolve())

    failures = []
    gt_fallbacks = 0
    completed = 0
    started_at = time.monotonic()
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(
                process_one,
                item,
                api_key,
                args.retries,
                model_config["call"],
                model_config["gt_on_rejection"],
            ): item
            for item in pending
        }
        for future in as_completed(futures):
            result = future.result()
            completed += 1
            if not result["ok"]:
                failures.append(result)
                print(
                    f"[失败 {len(failures)}] {result['image']}: "
                    f"{result['error']}"
                )
            elif result.get("source") == "gt_fallback":
                gt_fallbacks += 1
                print(
                    f"[GT回退 {gt_fallbacks}] 服务端拒绝 {result['image']}，"
                    f"已从 {result['label']} 生成并保存标准模板文本。"
                )
            if completed == 1 or completed % 5 == 0 or completed == len(pending):
                elapsed = time.monotonic() - started_at
                rate = completed / elapsed if elapsed else 0.0
                print(
                    f"进度 {completed}/{len(pending)}，失败 {len(failures)}，"
                    f"速度 {rate:.2f} 张/秒"
                )

    report_path = write_failure_report(
        root, failures, model_config["failure_report"]
    )
    succeeded = len(pending) - len(failures)
    print(
        f"完成：本次成功 {succeeded}，失败 {len(failures)}，"
        f"其中 GT 回退 {gt_fallbacks}，此前已存在 {len(skipped)}。"
    )
    if report_path:
        print(f"失败清单: {report_path}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()

"""通过阿里云百炼 OpenAI 兼容接口调用 Qwen3.8-Max。"""

try:
    from .qwen3_8_flash_single_sample import (
        QUESTION,
        encode_image_as_data_url,
        validate_template_sentence,
    )
except ImportError:
    from qwen3_8_flash_single_sample import (
        QUESTION,
        encode_image_as_data_url,
        validate_template_sentence,
    )


MODEL_NAME = "qwen3.8-max"
BASE_URL = "https://maas.qianwenaiapi.com/compatible-mode/v1"
CONNECT_TIMEOUT_SECONDS = 10.0
READ_TIMEOUT_SECONDS = 180.0


def call_qwen(image_path, api_key):
    """上传单张图片，忽略思考过程并返回最终回答。"""
    try:
        import httpx
        from openai import OpenAI
    except ImportError as error:
        raise RuntimeError(
            "未安装 openai/httpx，请先执行: pip install -U openai httpx"
        ) from error

    # 此服务器到百炼域名的 IPv6 路由会停在 SYN-SENT。绑定 IPv4 本地地址，
    # 可确保 httpcore 只创建 IPv4 socket，避免每个并发请求等待系统 TCP 超时。
    transport = httpx.HTTPTransport(
        local_address="0.0.0.0",
        trust_env=False,
        retries=0,
    )
    timeout = httpx.Timeout(
        connect=CONNECT_TIMEOUT_SECONDS,
        read=READ_TIMEOUT_SECONDS,
        write=30.0,
        pool=10.0,
    )
    http_client = httpx.Client(
        transport=transport,
        timeout=timeout,
        trust_env=False,
    )

    with OpenAI(
        api_key=api_key,
        base_url=BASE_URL,
        http_client=http_client,
        max_retries=1,
    ) as client:
        stream = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": encode_image_as_data_url(image_path)
                            },
                        },
                        {"type": "text", "text": QUESTION},
                    ],
                }
            ],
            extra_body={
                "enable_thinking": True,
                "thinking_budget": 1024,
            },
            stream=True,
        )

        final_parts = []
        for chunk in stream:
            if not chunk.choices:
                continue
            content = chunk.choices[0].delta.content
            if content:
                final_parts.append(content)

    answer = "".join(final_parts).strip()
    if not answer:
        raise RuntimeError("Qwen3.8-Max 没有返回最终回复")
    return answer


__all__ = ["MODEL_NAME", "call_qwen", "validate_template_sentence"]

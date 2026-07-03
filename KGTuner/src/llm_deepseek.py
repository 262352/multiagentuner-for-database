"""
DeepSeek V4 Pro 统一调用封装。
严格 fail-fast: 任何失败均 raise RuntimeError，调用方 sys.exit(1)。
"""
import sys, json, time, logging
from openai import OpenAI
from config import DEEPSEEK_API_KEY, DEEPSEEK_BASE_URL, DEEPSEEK_MODEL, LLM_TIMEOUT, LLM_MAX_RETRIES, LLM_MAX_TOKENS, DEFAULT_TEMPERATURE

logger = logging.getLogger(__name__)


def call_deepseek(prompt: str, temperature: float = DEFAULT_TEMPERATURE,
                  max_tokens: int = LLM_MAX_TOKENS,
                  response_format: str = None, json_mode: bool = False) -> str:
    """调用 DeepSeek V4 Pro，返回响应文本。

    失败重试一次，仍失败则 raise RuntimeError 终止程序。

    Args:
        prompt: 用户提示
        temperature: 温度 (0~1)
        max_tokens: 最大输出 token 数
        response_format: "json_object" 强制 JSON 输出
        json_mode: True 时自动设置 response_format="json_object"

    Returns:
        LLM 响应文本（若 json_mode，则已解析为 dict）

    Raises:
        RuntimeError: 两次尝试均失败
    """
    client = OpenAI(api_key=DEEPSEEK_API_KEY, base_url=DEEPSEEK_BASE_URL, timeout=LLM_TIMEOUT)
    if json_mode:
        response_format = "json_object"

    kwargs = {
        "model": DEEPSEEK_MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if response_format:
        kwargs["response_format"] = {"type": response_format}

    for attempt in range(LLM_MAX_RETRIES + 1):
        try:
            response = client.chat.completions.create(**kwargs)
            content = response.choices[0].message.content
            if json_mode:
                try:
                    return json.loads(content)
                except json.JSONDecodeError as e:
                    raise RuntimeError(f"DeepSeek 返回的 JSON 无法解析: {e}\n内容: {content[:200]}")
            return content
        except RuntimeError:
            raise
        except Exception as e:
            logger.error(f"DeepSeek 调用失败 (尝试 {attempt+1}/{LLM_MAX_RETRIES+1}): {e}")
            if attempt < LLM_MAX_RETRIES:
                time.sleep(2)
            else:
                raise RuntimeError(f"DeepSeek API 调用失败（重试后仍失败）: {e}")


def call_deepseek_json(prompt: str, temperature: float = DEFAULT_TEMPERATURE,
                       max_tokens: int = LLM_MAX_TOKENS) -> dict:
    """便捷函数: 调用 DeepSeek 并返回解析后的 JSON dict。"""
    return call_deepseek(prompt, temperature, max_tokens, json_mode=True)

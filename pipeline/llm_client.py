"""
统一 LLM 客户端，支持 OpenAI / Anthropic / 智谱 BigModel (GLM)
修改 USE_PROVIDER 切换。
"""
import os
import json
import time

# ========== 在这里选择你的 LLM 提供商 ==========
USE_PROVIDER = "zhipu"  # "openai" | "anthropic" | "zhipu"
# ================================================

if USE_PROVIDER == "openai":
    import openai
    client = openai.OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
elif USE_PROVIDER == "anthropic":
    import anthropic
    client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
elif USE_PROVIDER == "zhipu":
    # 智谱 GLM 兼容 OpenAI 接口，只需改 base_url
    import openai
    client = openai.OpenAI(
        api_key=os.getenv("ZHIPU_API_KEY"),
        base_url="https://open.bigmodel.cn/api/paas/v4/"
    )


def call_llm(prompt: str, max_retries: int = 3, max_tokens: int = 800) -> str:
    """调用 LLM，带重试和错误处理，智谱限速时自动等待"""
    for attempt in range(max_retries):
        try:
            if USE_PROVIDER in ("openai", "zhipu"):
                model = "gpt-4o-mini" if USE_PROVIDER == "openai" else "glm-4-flash"
                resp = client.chat.completions.create(
                    model=model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.1,
                    max_tokens=max_tokens,
                    timeout=30
                )
                # 智谱限速：每次调用后等 0.5 秒
                if USE_PROVIDER == "zhipu":
                    time.sleep(0.5)
                return resp.choices[0].message.content.strip()
            elif USE_PROVIDER == "anthropic":
                resp = client.messages.create(
                    model="claude-sonnet-4-20250514",
                    max_tokens=500,
                    messages=[{"role": "user", "content": prompt}]
                )
                return resp.content[0].text.strip()
        except Exception as e:
            wait = 2 ** attempt + 1
            print(f"LLM call failed (attempt {attempt+1}/{max_retries}): {type(e).__name__}: {str(e)[:100]}", flush=True)
            print(f"  Waiting {wait}s before retry...", flush=True)
            time.sleep(wait)
    print("LLM call exhausted all retries, returning empty", flush=True)
    return "{}"


def call_llm_json(prompt: str) -> dict:
    """调用 LLM 并解析 JSON 输出，带清洗"""
    raw = call_llm(prompt)
    # 清洗常见的 LLM 输出问题
    raw = raw.strip()
    if raw.startswith("```json"):
        raw = raw[7:]
    if raw.startswith("```"):
        raw = raw[3:]
    if raw.endswith("```"):
        raw = raw[:-3]
    raw = raw.strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        print(f"JSON parse failed, raw output: {raw[:200]}")
        return {}

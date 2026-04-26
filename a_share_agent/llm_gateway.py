from __future__ import annotations

import json
import os
import time
from typing import Any, Dict, List, Optional

try:
    import requests
except Exception:  # pragma: no cover - optional dependency guard
    requests = None

from .config import DEFAULT_LLM_PROVIDER, PROVIDERS, AIAPIUnavailableError, Provider
from .utils import extract_json


def get_qwen_api_key() -> str:
    return os.getenv("QWEN_API_KEY", "") or os.getenv("DASHSCOPE_API_KEY", "")


def get_ark_api_key() -> str:
    return os.getenv("ARK_API_KEY", "")


def get_provider(provider_name: str) -> Provider:
    return PROVIDERS.get(str(provider_name or "").strip().lower(), PROVIDERS[DEFAULT_LLM_PROVIDER])


def resolve_llm_provider_name() -> str:
    return str(os.getenv("LLM_PROVIDER", DEFAULT_LLM_PROVIDER)).strip().lower()


def get_active_provider() -> Provider:
    return get_provider(resolve_llm_provider_name())


def get_provider_api_key(provider: Provider) -> str:
    for env_name in provider.api_key_envs:
        value = os.getenv(env_name, "")
        if value:
            return value
    return ""


def current_model_name(provider: Provider) -> str:
    return os.getenv(provider.model_env, provider.default_model)


def current_base_url(provider: Provider) -> str:
    return os.getenv(f"{provider.name.upper()}_BASE_URL", provider.base_url).rstrip("/")


def extract_response_text(data: Dict[str, Any]) -> str:
    text = str(data.get("output_text", "") or "")
    if text:
        return text
    choices = data.get("choices", [])
    if choices:
        return str(choices[0].get("message", {}).get("content", "") or "")
    chunks: List[str] = []
    for item in data.get("output", []):
        for content in item.get("content", []):
            if "text" in content:
                chunks.append(str(content.get("text", "") or ""))
            elif content.get("type") == "output_text":
                chunks.append(str(content.get("text", "") or ""))
    return "\n".join(chunk for chunk in chunks if chunk)


def ensure_api_key(provider: Provider) -> None:
    if get_provider_api_key(provider):
        return
    env_names = " 或 ".join(provider.api_key_envs)
    raise AIAPIUnavailableError(f"AI API失效: 未配置 {env_names}")


def call_llm(provider: Provider, system_prompt: str, user_payload: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    api_key = get_provider_api_key(provider)
    if requests is None or not api_key:
        return None

    last_error = ""
    for attempt in range(3):
        response = None
        if provider.mode == "responses":
            request_url = f"{current_base_url(provider)}/responses"
            request_json = {
                "model": current_model_name(provider),
                "input": [
                    {"role": "system", "content": [{"type": "input_text", "text": system_prompt}]},
                    {
                        "role": "user",
                        "content": [{"type": "input_text", "text": json.dumps(user_payload, ensure_ascii=False)}],
                    },
                ],
            }
        else:
            request_url = f"{current_base_url(provider)}/chat/completions"
            request_json = {
                "model": current_model_name(provider),
                "temperature": 0.1,
                "response_format": {"type": "json_object"},
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
                ],
            }

        try:
            response = requests.post(
                request_url,
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                json=request_json,
                timeout=180,
            )
            if response.status_code in {429, 500, 502, 503, 504} and attempt < 2:
                last_error = f"HTTP {response.status_code}: {response.text[:500]}"
                time.sleep(2 * (attempt + 1))
                continue
            if (
                provider.mode != "responses"
                and response.status_code == 400
                and "response_format" in response.text
            ):
                request_json.pop("response_format", None)
                response = requests.post(
                    request_url,
                    headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                    json=request_json,
                    timeout=180,
                )
            if response.status_code >= 400:
                raise AIAPIUnavailableError(
                    f"AI API失效: {provider.name} HTTP {response.status_code}: {response.text[:800]}"
                )
            data = response.json()
            text = extract_response_text(data)
            parsed = extract_json(text)
            return parsed or {"raw_text": text}
        except AIAPIUnavailableError:
            raise
        except Exception as exc:
            last_error = repr(exc)
            if attempt < 2:
                time.sleep(2 * (attempt + 1))
                continue

    raise AIAPIUnavailableError(f"AI API失效: {provider.name} 调用异常: {last_error}")

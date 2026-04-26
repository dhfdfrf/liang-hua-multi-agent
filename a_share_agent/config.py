from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_SYMBOL = "600519"
DEFAULT_START_DATE = "2024-01-01"
DEFAULT_END_DATE = "2025-12-31"
DEFAULT_RUN_MODE = "analysis"
DEFAULT_LLM_PROVIDER = "qwen"
DEFAULT_ANALYSIS_CONCURRENCY = 3
DEFAULT_POLICY_KEYWORD = "consumption upgrade / equipment renewal / technology innovation"
REPORT_ANALYSIS_CACHE_VERSION = "v3_score_band_sources_zh"


@dataclass(frozen=True)
class Provider:
    name: str
    label: str
    base_url: str
    default_model: str
    api_key_envs: tuple[str, ...]
    model_env: str
    mode: str = "chat_completions"


class AIAPIUnavailableError(RuntimeError):
    pass


QWEN_PROVIDER = Provider(
    name="qwen",
    label="阿里云通义千问",
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
    default_model="qwen-plus",
    api_key_envs=("QWEN_API_KEY", "DASHSCOPE_API_KEY"),
    model_env="QWEN_MODEL",
)

ARK_PROVIDER = Provider(
    name="ark",
    label="火山方舟 / 豆包",
    base_url="https://ark.cn-beijing.volces.com/api/v3",
    default_model="doubao-seed-2-0-pro-260215",
    api_key_envs=("ARK_API_KEY",),
    model_env="ARK_MODEL",
    mode="responses",
)

DEEPSEEK_PROVIDER = Provider(
    name="deepseek",
    label="DeepSeek",
    base_url="https://api.deepseek.com/v1",
    default_model="deepseek-chat",
    api_key_envs=("DEEPSEEK_API_KEY",),
    model_env="DEEPSEEK_MODEL",
)

ZHIPU_PROVIDER = Provider(
    name="zhipu",
    label="智谱 GLM",
    base_url="https://open.bigmodel.cn/api/paas/v4",
    default_model="glm-4.5",
    api_key_envs=("ZHIPU_API_KEY", "BIGMODEL_API_KEY"),
    model_env="ZHIPU_MODEL",
)

MOONSHOT_PROVIDER = Provider(
    name="moonshot",
    label="月之暗面 Kimi",
    base_url="https://api.moonshot.cn/v1",
    default_model="moonshot-v1-32k",
    api_key_envs=("MOONSHOT_API_KEY", "KIMI_API_KEY"),
    model_env="MOONSHOT_MODEL",
)

BAIDU_PROVIDER = Provider(
    name="baidu",
    label="百度千帆 / 文心",
    base_url="https://qianfan.baidubce.com/v2",
    default_model="ernie-4.5-turbo-128k",
    api_key_envs=("BAIDU_API_KEY", "QIANFAN_API_KEY"),
    model_env="BAIDU_MODEL",
)

HUNYUAN_PROVIDER = Provider(
    name="hunyuan",
    label="腾讯混元",
    base_url="https://api.hunyuan.cloud.tencent.com/v1",
    default_model="hunyuan-turbos-latest",
    api_key_envs=("HUNYUAN_API_KEY", "TENCENT_HUNYUAN_API_KEY"),
    model_env="HUNYUAN_MODEL",
)

MINIMAX_PROVIDER = Provider(
    name="minimax",
    label="MiniMax",
    base_url="https://api.minimax.chat/v1",
    default_model="MiniMax-Text-01",
    api_key_envs=("MINIMAX_API_KEY",),
    model_env="MINIMAX_MODEL",
)

LINGYI_PROVIDER = Provider(
    name="lingyi",
    label="零一万物 Yi",
    base_url="https://api.lingyiwanwu.com/v1",
    default_model="yi-large",
    api_key_envs=("LINGYI_API_KEY", "YI_API_KEY"),
    model_env="LINGYI_MODEL",
)

BAICHUAN_PROVIDER = Provider(
    name="baichuan",
    label="百川智能",
    base_url="https://api.baichuan-ai.com/v1",
    default_model="Baichuan4-Turbo",
    api_key_envs=("BAICHUAN_API_KEY",),
    model_env="BAICHUAN_MODEL",
)

SILICONFLOW_PROVIDER = Provider(
    name="siliconflow",
    label="硅基流动",
    base_url="https://api.siliconflow.cn/v1",
    default_model="Qwen/Qwen3-235B-A22B",
    api_key_envs=("SILICONFLOW_API_KEY",),
    model_env="SILICONFLOW_MODEL",
)

PROVIDERS = {
    provider.name: provider
    for provider in (
        ARK_PROVIDER,
        QWEN_PROVIDER,
        DEEPSEEK_PROVIDER,
        ZHIPU_PROVIDER,
        MOONSHOT_PROVIDER,
        BAIDU_PROVIDER,
        HUNYUAN_PROVIDER,
        MINIMAX_PROVIDER,
        LINGYI_PROVIDER,
        BAICHUAN_PROVIDER,
        SILICONFLOW_PROVIDER,
    )
}

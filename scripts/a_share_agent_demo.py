import argparse
import hashlib
import json
import os
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

try:
    import requests
except Exception:
    requests = None

try:
    import tushare as ts
except Exception:
    ts = None


DEFAULT_SYMBOL = "600519"
DEFAULT_START_DATE = "2024-01-01"
DEFAULT_END_DATE = "2025-12-31"
DEFAULT_INITIAL_CAPITAL = 1_000_000.0
DEFAULT_BUY_COST = 0.0006
DEFAULT_SELL_COST = 0.0016
DEFAULT_BUY_THRESHOLD = 0.70
DEFAULT_SELL_THRESHOLD = 0.35
DEFAULT_ADD_THRESHOLD = 0.78
DEFAULT_REDUCE_THRESHOLD = 0.52
DEFAULT_TOP_BUY_PCT = 0.10
DEFAULT_BOTTOM_SELL_PCT = 0.10
DEFAULT_PORTFOLIO_BUY_FRACTION = 2.0 / 3.0
DEFAULT_PORTFOLIO_MAX_POSITIONS = 3
DEFAULT_MIN_HOLD_DAYS = 3
DEFAULT_ACTION_COOLDOWN_DAYS = 2
DEFAULT_WEAK_EXIT_DAYS = 2
DEFAULT_STOP_LOSS_PCT = 0.04
DEFAULT_TRAILING_STOP_PCT = 0.05
DEFAULT_LLM_ACTION_MAX_SYMBOLS = 5
DEFAULT_POOL_SYMBOLS = ["600519", "000858", "300750"]
DEFAULT_POLICY_KEYWORD = "consumption upgrade / equipment renewal / technology innovation"
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEBUG_TUSHARE = False


@dataclass
class Provider:
    name: str
    base_url: str
    default_model: str


QWEN_PROVIDER = Provider(
    name="qwen",
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
    default_model="qwen-plus",
)
TUSHARE_BASE_URL = "https://api.waditu.com"
TUSHARE_HTTP_URL = "http://124.222.60.121:8020/"
TUSHARE_CLIENT = None


def make_symbol_record(symbol: str, name: str = "", industry: str = "") -> Dict[str, str]:
    return {
        "symbol": normalize_symbol(symbol),
        "name": name.strip(),
        "industry": industry.strip(),
    }


def extract_json(text: str) -> Dict[str, Any]:
    if not isinstance(text, str):
        return {}
    fenced = re.search(r"```json\s*(\{.*?\})\s*```", text, flags=re.S)
    if fenced:
        try:
            return json.loads(fenced.group(1))
        except Exception:
            pass
    start = text.find("{")
    end = text.rfind("}")
    if start >= 0 and end > start:
        try:
            return json.loads(text[start : end + 1])
        except Exception:
            pass
    return {}


def load_dotenv(dotenv_path: Path) -> None:
    if not dotenv_path.exists():
        return

    for raw_line in dotenv_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.lstrip("\ufeff").strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip("'").strip('"')
        if key and key not in os.environ:
            os.environ[key] = value


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="A-share stock scoring and ranking demo")
    parser.add_argument("--symbol", default=DEFAULT_SYMBOL, help="Single symbol mode fallback")
    parser.add_argument("--symbols", default="", help="Comma-separated stock pool, e.g. 600519,000858,300750")
    parser.add_argument(
        "--symbols-file",
        default="",
        help="Text file with codes or CSV file with symbol/code,name,industry columns",
    )
    parser.add_argument("--start-date", default=DEFAULT_START_DATE)
    parser.add_argument("--end-date", default=DEFAULT_END_DATE)
    parser.add_argument("--initial-capital", type=float, default=DEFAULT_INITIAL_CAPITAL)
    parser.add_argument("--buy-cost", type=float, default=DEFAULT_BUY_COST)
    parser.add_argument("--sell-cost", type=float, default=DEFAULT_SELL_COST)
    parser.add_argument("--buy-threshold", type=float, default=DEFAULT_BUY_THRESHOLD)
    parser.add_argument("--sell-threshold", type=float, default=DEFAULT_SELL_THRESHOLD)
    parser.add_argument("--add-threshold", type=float, default=DEFAULT_ADD_THRESHOLD)
    parser.add_argument("--reduce-threshold", type=float, default=DEFAULT_REDUCE_THRESHOLD)
    parser.add_argument("--top-buy-pct", type=float, default=DEFAULT_TOP_BUY_PCT)
    parser.add_argument("--bottom-sell-pct", type=float, default=DEFAULT_BOTTOM_SELL_PCT)
    parser.add_argument("--portfolio-buy-fraction", type=float, default=DEFAULT_PORTFOLIO_BUY_FRACTION)
    parser.add_argument("--portfolio-max-positions", type=int, default=DEFAULT_PORTFOLIO_MAX_POSITIONS)
    parser.add_argument("--min-hold-days", type=int, default=DEFAULT_MIN_HOLD_DAYS)
    parser.add_argument("--action-cooldown-days", type=int, default=DEFAULT_ACTION_COOLDOWN_DAYS)
    parser.add_argument("--weak-exit-days", type=int, default=DEFAULT_WEAK_EXIT_DAYS)
    parser.add_argument("--stop-loss-pct", type=float, default=DEFAULT_STOP_LOSS_PCT)
    parser.add_argument("--trailing-stop-pct", type=float, default=DEFAULT_TRAILING_STOP_PCT)
    parser.add_argument("--use-llm-actions", action="store_true", help="Use Qwen to decide daily portfolio actions")
    parser.add_argument("--llm-action-max-symbols", type=int, default=DEFAULT_LLM_ACTION_MAX_SYMBOLS)
    parser.add_argument("--policy-keyword", default=DEFAULT_POLICY_KEYWORD)
    parser.add_argument("--debug-tushare", action="store_true", help="Print Tushare API diagnostics")
    parser.add_argument(
        "--output-dir",
        default=str(Path("outputs") / "a_share_agent_demo"),
        help="Directory for single-stock or pool outputs",
    )
    return parser.parse_args()


def normalize_symbol(symbol: str) -> str:
    value = symbol.strip().upper().replace(".SH", "").replace(".SZ", "")
    if value.isdigit():
        return value.zfill(6)
    return value


def load_symbol_pool(args: argparse.Namespace) -> List[Dict[str, str]]:
    if args.symbols:
        raw_symbols = args.symbols.split(",")
        raw_records = [make_symbol_record(symbol) for symbol in raw_symbols]
    elif args.symbols_file:
        path = Path(args.symbols_file)
        if not path.is_absolute():
            path = PROJECT_ROOT / path
        if path.suffix.lower() == ".csv":
            df = pd.read_csv(path, encoding="utf-8-sig")
            symbol_col = next((col for col in df.columns if col.lower() in {"symbol", "code", "ts_code"}), None)
            if symbol_col is None:
                raise ValueError(f"No symbol/code column found in {path}")
            name_col = next((col for col in df.columns if col.lower() in {"name", "company", "company_name"}), None)
            industry_col = next((col for col in df.columns if col.lower() in {"industry", "sector"}), None)
            raw_records = [
                make_symbol_record(
                    symbol=str(row[symbol_col]),
                    name="" if name_col is None or pd.isna(row[name_col]) else str(row[name_col]),
                    industry="" if industry_col is None or pd.isna(row[industry_col]) else str(row[industry_col]),
                )
                for _, row in df.iterrows()
            ]
        else:
            text = path.read_text(encoding="utf-8-sig")
            raw_symbols = re.split(r"[\s,;|]+", text)
            raw_records = [make_symbol_record(symbol) for symbol in raw_symbols]
    else:
        raw_records = [make_symbol_record(args.symbol)]

    pool: List[Dict[str, str]] = []
    seen = set()
    for record in raw_records:
        symbol = normalize_symbol(record["symbol"])
        if not symbol:
            continue
        if symbol not in seen:
            cleaned = make_symbol_record(symbol=symbol, name=record.get("name", ""), industry=record.get("industry", ""))
            pool.append(cleaned)
            seen.add(symbol)
    return pool


def fetch_price_akshare(symbol: str, start: str, end: str) -> pd.DataFrame:
    try:
        import akshare as ak

        df = ak.stock_zh_a_hist(
            symbol=symbol,
            period="daily",
            start_date=start.replace("-", ""),
            end_date=end.replace("-", ""),
            adjust="qfq",
        )
        rename_map = {
            "日期": "date",
            "开盘": "open",
            "收盘": "close",
            "最高": "high",
            "最低": "low",
            "成交量": "volume",
            "成交额": "amount",
            "换手率": "turnover",
        }
        df = df.rename(columns=rename_map)
        keep = ["date", "open", "high", "low", "close", "volume", "amount", "turnover"]
        df = df[[col for col in keep if col in df.columns]].copy()
        df["date"] = pd.to_datetime(df["date"])
        for col in df.columns:
            if col != "date":
                df[col] = pd.to_numeric(df[col], errors="coerce")
        df = df.sort_values("date").dropna().reset_index(drop=True)
        if len(df) >= 60:
            return df
    except Exception:
        pass

    seed = int(symbol) if symbol.isdigit() else 42
    dates = pd.bdate_range(start=start, end=end)
    rng = np.random.default_rng(seed)
    rets = rng.normal(0.0004, 0.018, len(dates))
    close = 100 * np.cumprod(1 + rets)
    df = pd.DataFrame({"date": dates, "close": close})
    df["open"] = df["close"] * (1 + rng.normal(0, 0.003, len(df)))
    df["high"] = df[["open", "close"]].max(axis=1) * (1 + rng.uniform(0, 0.01, len(df)))
    df["low"] = df[["open", "close"]].min(axis=1) * (1 - rng.uniform(0, 0.01, len(df)))
    df["volume"] = rng.integers(1_000_000, 5_000_000, len(df))
    df["amount"] = df["close"] * df["volume"]
    df["turnover"] = rng.uniform(0.5, 3.0, len(df))
    return df


def fetch_fundamental_snapshot(symbol: str) -> Dict[str, float]:
    token = os.getenv("TUSHARE_TOKEN", "")
    if token:
        try:
            import tushare as ts

            pro = ts.pro_api(token)
            suffix = ".SH" if symbol.startswith("6") else ".SZ"
            fina = pro.fina_indicator(ts_code=f"{symbol}{suffix}")
            if fina is not None and len(fina) > 0:
                row = fina.sort_values("end_date").iloc[-1]
                return {
                    "revenue_yoy": float(row.get("tr_yoy", np.nan)),
                    "profit_yoy": float(row.get("netprofit_yoy", np.nan)),
                    "gross_margin": float(row.get("grossprofit_margin", np.nan)),
                    "roe": float(row.get("roe", np.nan)),
                    "debt_to_assets": float(row.get("debt_to_assets", np.nan)),
                    "ocf_to_or": float(row.get("ocfps", np.nan)),
                }
        except Exception:
            pass

    seed = int(symbol[-3:]) if symbol.isdigit() else 42
    rng = np.random.default_rng(seed)
    return {
        "revenue_yoy": float(rng.uniform(5, 28)),
        "profit_yoy": float(rng.uniform(2, 22)),
        "gross_margin": float(rng.uniform(20, 60)),
        "roe": float(rng.uniform(8, 24)),
        "debt_to_assets": float(rng.uniform(15, 55)),
        "ocf_to_or": float(rng.uniform(0.08, 0.32)),
    }


def fetch_news_articles(symbol: str, company_name: str = "", industry: str = "") -> List[Dict[str, str]]:
    label = company_name or symbol
    industry_text = industry or "the relevant industry"
    return [
        {
            "title": f"{label} reported stronger quarterly operations",
            "content": "The company disclosed revenue growth, better margin profile, and stable management guidance.",
            "source": "announcement",
        },
        {
            "title": f"{label} industry remains supported by policy",
            "content": f"Policy communication continues to emphasize domestic demand, equipment renewal, and innovation in {industry_text}.",
            "source": "policy_news",
        },
        {
            "title": f"{label} valuation remains under discussion",
            "content": "Investors are balancing growth durability against current valuation expectations.",
            "source": "media",
        },
    ]


def fetch_policy_texts(keyword: str) -> List[str]:
    return [
        f"Policy continues to support {keyword} through demand expansion, equipment renewal, and industrial upgrading.",
        "Authorities also emphasize information disclosure quality, capital efficiency, and orderly competition.",
    ]


def fetch_moneyflow_snapshot(symbol: str) -> Dict[str, float]:
    seed = int(symbol[-3:]) if symbol.isdigit() else 42
    rng = np.random.default_rng(seed + 7)
    return {
        "northbound_change_ratio": float(rng.uniform(-0.06, 0.12)),
        "margin_change_ratio": float(rng.uniform(-0.05, 0.10)),
        "block_trade_premium": float(rng.uniform(-0.03, 0.03)),
        "lhb_net_buy": float(rng.uniform(-0.08, 0.15)),
    }


def default_a_share_risk_snapshot() -> Dict[str, Any]:
    return {
        "is_st": False,
        "earnings_warning": False,
        "shareholder_reduction": False,
        "pledge_ratio": 0.0,
        "audit_risk": False,
        "suspension_risk": False,
        "source": "neutral_fallback",
        "risk_sources": [],
    }


def normalize_pledge_ratio(value: Any) -> float:
    ratio = float(pd.to_numeric(value, errors="coerce") or 0.0)
    if ratio > 1:
        return ratio / 100.0
    return ratio


def append_risk_source(snapshot: Dict[str, Any], source_name: str) -> None:
    sources = snapshot.setdefault("risk_sources", [])
    if source_name not in sources:
        sources.append(source_name)
    snapshot["source"] = source_name


def get_tushare_token() -> str:
    return os.getenv("TUSHARE_TOKEN", "")


def get_tushare_client():
    global TUSHARE_CLIENT
    token = get_tushare_token()
    if ts is None or not token:
        return None
    if TUSHARE_CLIENT is None:
        try:
            client = ts.pro_api(token)
            client._DataApi__http_url = TUSHARE_HTTP_URL
            TUSHARE_CLIENT = client
        except Exception:
            return None
    return TUSHARE_CLIENT


def to_ts_code(symbol: str) -> str:
    if symbol.endswith((".SH", ".SZ", ".BJ")):
        return symbol
    if symbol.startswith("6"):
        return f"{symbol}.SH"
    if symbol.startswith(("0", "3")):
        return f"{symbol}.SZ"
    if symbol.startswith(("4", "8", "9")):
        return f"{symbol}.BJ"
    return symbol


def tushare_query(api_name: str, params: Dict[str, Any], fields: List[str]) -> Optional[pd.DataFrame]:
    client = get_tushare_client()
    if client is None:
        if DEBUG_TUSHARE:
            print(f"[tushare] skip {api_name}: missing tushare client or TUSHARE_TOKEN")
        return None

    try:
        if DEBUG_TUSHARE:
            print(f"[tushare] query {api_name} params={params} fields={fields}")
        df = getattr(client, api_name)(**params, fields=",".join(fields))
        if df is None:
            return None
        if DEBUG_TUSHARE:
            print(f"[tushare] {api_name} rows={len(df)} fields={list(df.columns)}")
        return df
    except Exception as exc:
        if DEBUG_TUSHARE:
            print(f"[tushare] {api_name} request_failed: {exc}")
        return None


def fetch_a_share_risk_snapshot(symbol: str, company_name: str = "", industry: str = "") -> Dict[str, Any]:
    _ = industry
    snapshot = default_a_share_risk_snapshot()
    ts_code = to_ts_code(symbol)
    if DEBUG_TUSHARE:
        print(f"[tushare] risk_snapshot ts_code={ts_code} company_name={company_name}")

    stock_basic = tushare_query(
        "stock_basic",
        {"ts_code": ts_code},
        ["ts_code", "name", "list_status"],
    )
    if stock_basic is not None and not stock_basic.empty:
        fetched_name = str(stock_basic.iloc[0].get("name", "") or "")
        name_to_check = fetched_name or company_name
        snapshot["is_st"] = "ST" in name_to_check.upper()
        append_risk_source(snapshot, "tushare_stock_basic")
    elif DEBUG_TUSHARE:
        print("[tushare] stock_basic returned no rows")

    forecast = tushare_query(
        "forecast",
        {"ts_code": ts_code},
        ["ann_date", "type"],
    )
    if forecast is not None and not forecast.empty:
        forecast = forecast.sort_values("ann_date").tail(1)
        warning_types = {"预减", "首亏", "续亏", "略减"}
        snapshot["earnings_warning"] = str(forecast.iloc[0].get("type", "")) in warning_types
        append_risk_source(snapshot, "tushare_forecast")
    elif DEBUG_TUSHARE:
        print("[tushare] forecast returned no rows")

    holdertrade = tushare_query(
        "stk_holdertrade",
        {"ts_code": ts_code},
        ["ann_date", "in_de", "change_vol"],
    )
    if holdertrade is not None and not holdertrade.empty:
        holdertrade = holdertrade.sort_values("ann_date").tail(5)
        snapshot["shareholder_reduction"] = bool((holdertrade["in_de"].astype(str) == "DE").any())
        append_risk_source(snapshot, "tushare_holdertrade")
    elif DEBUG_TUSHARE:
        print("[tushare] stk_holdertrade returned no rows")

    pledge = tushare_query(
        "pledge_stat",
        {"ts_code": ts_code},
        ["end_date", "pledge_ratio"],
    )
    if pledge is not None and not pledge.empty:
        pledge = pledge.sort_values("end_date").tail(1)
        snapshot["pledge_ratio"] = normalize_pledge_ratio(pledge.iloc[0].get("pledge_ratio", 0.0))
        append_risk_source(snapshot, "tushare_pledge")
    elif DEBUG_TUSHARE:
        print("[tushare] pledge_stat returned no rows")

    audit = tushare_query(
        "fina_audit",
        {"ts_code": ts_code},
        ["end_date", "audit_result"],
    )
    if audit is not None and not audit.empty:
        audit = audit.sort_values("end_date").tail(1)
        audit_result = str(audit.iloc[0].get("audit_result", "") or "")
        clean_audit_result = audit_result.replace("标准无保留意见", "").replace("无保留意见", "")
        non_standard_terms = ["保留意见", "否定意见", "无法表示意见", "带强调事项", "非标"]
        snapshot["audit_risk"] = any(term in clean_audit_result for term in non_standard_terms)
        append_risk_source(snapshot, "tushare_fina_audit")
    elif DEBUG_TUSHARE:
        print("[tushare] fina_audit returned no rows")

    if DEBUG_TUSHARE:
        print(f"[tushare] final risk snapshot: {snapshot}")

    return snapshot


def get_qwen_api_key() -> str:
    return os.getenv("QWEN_API_KEY", "") or os.getenv("DASHSCOPE_API_KEY", "")


def call_llm(provider: Provider, system_prompt: str, user_payload: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    api_key = get_qwen_api_key()
    if requests is None or not api_key:
        return None

    try:
        response = requests.post(
            f"{provider.base_url}/chat/completions",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": os.getenv("QWEN_MODEL", provider.default_model),
                "temperature": 0.1,
                "response_format": {"type": "json_object"},
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
                ],
            },
            timeout=60,
        )
        response.raise_for_status()
        data = response.json()
        text = data["choices"][0]["message"]["content"]
        parsed = extract_json(text)
        return parsed or {"raw_text": text}
    except Exception:
        return None


def mock_llm(module_name: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    symbol = payload.get("symbol", DEFAULT_SYMBOL)
    company_name = payload.get("company_name") or f"Stock {symbol}"
    industry = payload.get("industry") or "its industry"
    seed = int(symbol[-3:]) if symbol.isdigit() else 42
    rng = np.random.default_rng(seed)

    if module_name == "financial":
        fields = payload["fundamental"]
        score = (
            0.35 * np.tanh((fields["revenue_yoy"] - 10) / 20)
            + 0.30 * np.tanh((fields["profit_yoy"] - 8) / 20)
            + 0.20 * np.tanh((fields["roe"] - 10) / 10)
            - 0.15 * np.tanh((fields["debt_to_assets"] - 40) / 20)
        )
        return {
            "score": float(np.clip(score, -1, 1)),
            "summary": f"{company_name} shows supportive growth and return metrics, with manageable leverage for {industry}.",
            "risks": ["Verify whether earnings quality is driven by recurring operations."],
            "confidence": float(rng.uniform(0.65, 0.85)),
        }

    if module_name == "news":
        text = " ".join(item["title"] + item["content"] for item in payload["news"]).lower()
        positive = sum(keyword in text for keyword in ["growth", "better", "support", "innovation"])
        negative = sum(keyword in text for keyword in ["risk", "lawsuit", "penalty", "valuation"])
        score = (positive - negative) / max(1, positive + negative)
        return {
            "score": float(np.clip(score, -1, 1)),
            "events": ["operations", "policy support", "valuation debate"],
            "summary": f"News flow around {company_name} is modestly positive, though valuation debate remains a drag.",
            "confidence": float(rng.uniform(0.60, 0.80)),
        }

    if module_name == "policy":
        text = " ".join(payload["policies"]).lower()
        positive = sum(keyword in text for keyword in ["support", "upgrade", "innovation", "renewal", "demand"])
        negative = sum(keyword in text for keyword in ["orderly competition", "risk", "restriction"])
        score = np.tanh((0.2 * positive - 0.15 * negative) / 3)
        return {
            "score": float(np.clip(score, -1, 1)),
            "scope": "industry",
            "summary": f"Policy tone is mildly supportive for {company_name} and the broader {industry} chain, with limited near-term catalyst strength.",
            "confidence": float(rng.uniform(0.58, 0.78)),
        }

    return {"score": 0.0, "summary": "N/A", "confidence": 0.50}


def analyze_with_qwen(module_name: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    system_prompt = (
        "You are an A-share quant research assistant. "
        "You must only discuss the company identified by the provided symbol/company_name/industry fields. "
        "Do not substitute another company name or another industry. "
        "Return strict JSON with at least: score(-1 to 1), summary, confidence(0 to 1). "
        "No markdown, no code fences."
    )
    result = call_llm(QWEN_PROVIDER, system_prompt, payload)
    if not result or "score" not in result:
        return mock_llm(module_name, payload)
    result["_provider"] = QWEN_PROVIDER.name
    return result


def safe_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    try:
        return float(value)
    except Exception:
        return None


def write_json_file(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8-sig")


def rule_action_for_state(
    prev_position: float,
    buy_prob: float,
    tech_score: float,
    veto: bool,
    buy_threshold: float,
    sell_threshold: float,
    add_threshold: float,
    reduce_threshold: float,
    holding_days: int,
    min_hold_days: int,
    entry_candidate: bool,
    days_since_rebalance: int,
    action_cooldown_days: int,
) -> Dict[str, Any]:
    action = "HOLD_CASH"
    target_position = prev_position

    if prev_position == 0.0:
        if veto or buy_prob <= sell_threshold:
            action = "HOLD_CASH"
            target_position = 0.0
        elif entry_candidate and buy_prob >= buy_threshold and tech_score > 0.0:
            action = "BUY"
            target_position = 0.5
        else:
            action = "HOLD_CASH"
            target_position = 0.0
    else:
        if veto or buy_prob <= sell_threshold:
            action = "SELL"
            target_position = 0.0
        elif (not entry_candidate) and holding_days >= min_hold_days and buy_prob < max(reduce_threshold, sell_threshold + 0.05):
            action = "SELL"
            target_position = 0.0
        elif days_since_rebalance < action_cooldown_days:
            action = "HOLD"
            target_position = prev_position
        elif buy_prob >= add_threshold and tech_score > 0.15 and prev_position < 1.0 and entry_candidate:
            action = "ADD"
            target_position = min(1.0, prev_position + 0.5)
        elif (buy_prob < reduce_threshold or not entry_candidate) and prev_position > 0.5 and holding_days >= min_hold_days:
            action = "REDUCE"
            target_position = max(0.5, prev_position - 0.5)
        else:
            action = "HOLD"
            target_position = prev_position

    return {"action": action, "target_position": float(target_position)}


def get_action_cache_dir(output_dir: Path) -> Path:
    return output_dir / "llm_action_cache"


def load_action_cache(cache_dir: Path, cache_key: str) -> Optional[Dict[str, Any]]:
    cache_file = cache_dir / f"{cache_key}.json"
    if not cache_file.exists():
        return None
    try:
        return json.loads(cache_file.read_text(encoding="utf-8-sig"))
    except Exception:
        return None


def save_action_cache(cache_dir: Path, cache_key: str, payload: Dict[str, Any]) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    write_json_file(cache_dir / f"{cache_key}.json", payload)


def sanitize_llm_action(
    raw_action: str,
    raw_target: Any,
    prev_position: float,
    fallback: Dict[str, Any],
) -> Dict[str, Any]:
    action = str(raw_action or "").upper()
    allowed = {"BUY", "ADD", "HOLD", "REDUCE", "SELL", "HOLD_CASH"}
    if action not in allowed:
        return fallback

    target = safe_float(raw_target)
    if target is None:
        target = fallback["target_position"]

    nearest = min([0.0, 0.5, 1.0], key=lambda level: abs(level - target))

    if prev_position == 0.0 and action not in {"BUY", "HOLD_CASH"}:
        return fallback
    if prev_position > 0.0 and action == "BUY":
        action = "ADD" if prev_position < 1.0 else "HOLD"
    if action == "HOLD":
        nearest = prev_position
    if action == "HOLD_CASH":
        nearest = 0.0
    if action == "SELL":
        nearest = 0.0
    if action == "BUY" and nearest <= 0.0:
        nearest = 0.5
    if action == "ADD" and nearest <= prev_position:
        nearest = min(1.0, prev_position + 0.5)
    if action == "REDUCE" and nearest >= prev_position:
        nearest = max(0.5, prev_position - 0.5)

    return {"action": action, "target_position": float(nearest)}


def decide_daily_actions_with_llm(
    date: pd.Timestamp,
    symbol_rows: List[Dict[str, Any]],
    args: argparse.Namespace,
    cache_dir: Path,
) -> Dict[str, Dict[str, Any]]:
    normalized_rows = []
    for row in symbol_rows:
        normalized_rows.append(
            {
                "symbol": row["symbol"],
                "company_name": row["company_name"],
                "industry": row["industry"],
                "current_position": row["current_position"],
                "holding_days": row["holding_days"],
                "days_since_rebalance": row.get("days_since_rebalance", 999),
                "buy_prob": round(float(row["buy_prob"]), 4),
                "final_score": round(float(row["final_score"]), 4),
                "tech_score": round(float(row["tech_score"]), 4),
                "risk_flags": row["risk_flags"],
                "risk_veto": bool(row["risk_veto"]),
                "entry_candidate": bool(row.get("entry_candidate", False)),
                "entry_rank": int(row.get("entry_rank", 999)),
                "financial_score": round(float(row.get("financial_score", row.get("fundamental_score", 0.0))), 4),
                "news_score": round(float(row["news_score"]), 4),
                "policy_score": round(float(row["policy_score"]), 4),
                "fallback_action": row["fallback"]["action"],
                "fallback_target_position": row["fallback"]["target_position"],
            }
        )

    cache_payload = {
        "date": str(pd.Timestamp(date).date()),
        "symbols": normalized_rows,
        "model": os.getenv("QWEN_MODEL", QWEN_PROVIDER.default_model),
        "version": "daily_action_v2",
    }
    cache_key = hashlib.sha256(json.dumps(cache_payload, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
    cached = load_action_cache(cache_dir, cache_key)
    if cached and "decisions" in cached:
        return {
            item["symbol"]: {"action": item["action"], "target_position": float(item["target_position"])}
            for item in cached["decisions"]
        }

    system_prompt = (
        "You are an A-share daily position manager for a long-only strategy. "
        "For each symbol return exactly one action from BUY, ADD, HOLD, REDUCE, SELL, HOLD_CASH "
        "and one target_position from 0.0, 0.5, 1.0. "
        "Entry_candidate=true means this symbol is in today's ranked entry set. "
        "Prefer opening or adding only on stronger ranked symbols unless current holdings must be reduced or sold. "
        "Respect current_position and risk_veto. If risk_veto is true, target_position must be 0.0. "
        "If current_position is 0.0, valid actions are BUY or HOLD_CASH. "
        "If current_position > 0.0, valid actions are ADD, HOLD, REDUCE, or SELL. "
        "Return strict JSON with {\"decisions\": [...]} and no markdown."
    )
    user_payload = {
        "trade_date": str(pd.Timestamp(date).date()),
        "strategy_rules": {
            "buy_threshold": args.buy_threshold,
            "sell_threshold": args.sell_threshold,
            "add_threshold": args.add_threshold,
            "reduce_threshold": args.reduce_threshold,
            "min_hold_days": args.min_hold_days,
        },
        "symbols": normalized_rows,
    }
    response = call_llm(QWEN_PROVIDER, system_prompt, user_payload)
    if not response or "decisions" not in response:
        return {row["symbol"]: row["fallback"] for row in symbol_rows}

    decisions: Dict[str, Dict[str, Any]] = {}
    for row in symbol_rows:
        symbol = row["symbol"]
        fallback = row["fallback"]
        match = next((item for item in response.get("decisions", []) if str(item.get("symbol", "")) == symbol), None)
        if match is None:
            decisions[symbol] = fallback
        else:
            decisions[symbol] = sanitize_llm_action(
                raw_action=match.get("action", ""),
                raw_target=match.get("target_position"),
                prev_position=float(row["current_position"]),
                fallback=fallback,
            )

    save_action_cache(
        cache_dir,
        cache_key,
        {
            "date": str(pd.Timestamp(date).date()),
            "decisions": [{"symbol": symbol, **decision} for symbol, decision in decisions.items()],
        },
    )
    return decisions


def build_action_reason(
    action: str,
    current_position: float,
    target_position: float,
    buy_prob: float,
    final_score: float,
    tech_score: float,
    risk_veto: bool,
    risk_flags: str,
    entry_candidate: bool,
    entry_rank: int,
    decision_source: str,
) -> str:
    reasons: List[str] = [f"source={decision_source}"]
    reasons.append(f"rank={entry_rank}")
    reasons.append(f"entry_candidate={str(bool(entry_candidate)).lower()}")
    reasons.append(f"buy_prob={buy_prob:.3f}")
    reasons.append(f"final_score={final_score:.3f}")
    reasons.append(f"tech_score={tech_score:.3f}")

    if risk_veto:
        reasons.append("risk_veto=true")
    elif risk_flags:
        reasons.append(f"risk_flags={risk_flags}")

    reasons.append(f"position={current_position:.1f}->{target_position:.1f}")

    if action == "BUY":
        reasons.append("open_position")
    elif action == "ADD":
        reasons.append("increase_position")
    elif action == "REDUCE":
        reasons.append("trim_position")
    elif action == "SELL":
        reasons.append("exit_position")
    elif action == "HOLD":
        reasons.append("keep_position")
    else:
        reasons.append("stay_in_cash")

    return "; ".join(reasons)


def should_force_exit(
    current_position: float,
    holding_days: int,
    buy_prob: float,
    final_score: float,
    tech_score: float,
    close_price: float,
    ma_20: float,
    entry_price: float,
    peak_close: float,
    weak_days: int,
    sell_threshold: float,
    reduce_threshold: float,
    min_hold_days: int,
    entry_candidate: bool,
    weak_exit_days: int,
    stop_loss_pct: float,
    trailing_stop_pct: float,
) -> bool:
    if current_position <= 0.0:
        return False
    if buy_prob <= sell_threshold:
        return True
    if holding_days < min_hold_days:
        return False

    weak_score = buy_prob < max(reduce_threshold, sell_threshold + 0.08)
    negative_edge = final_score < 0.05
    weak_trend = tech_score < -0.08 and buy_prob < 0.60
    below_ma = pd.notna(ma_20) and close_price < float(ma_20)
    stop_loss_hit = entry_price > 0 and close_price <= entry_price * (1 - stop_loss_pct)
    trailing_stop_hit = peak_close > 0 and close_price <= peak_close * (1 - trailing_stop_pct)
    lost_rank_and_weak = (not entry_candidate) and weak_days >= weak_exit_days
    weak_breakdown = below_ma and tech_score < -0.10 and weak_score
    half_position_still_weak = current_position <= 0.5 and (buy_prob < 0.58 or final_score < 0.10)
    return (
        stop_loss_hit
        or trailing_stop_hit
        or lost_rank_and_weak
        or weak_breakdown
        or weak_trend
        or (negative_edge and weak_score)
        or half_position_still_weak
    )


def build_risk_profile(
    fundamental: Dict[str, float],
    moneyflow: Dict[str, float],
    a_share_risk: Dict[str, Any],
) -> Dict[str, Any]:
    flags: List[str] = []
    penalty = 0.0
    veto = False

    if fundamental.get("profit_yoy", 0.0) < 0:
        flags.append("negative_profit_growth")
        penalty += 0.18
    if fundamental.get("revenue_yoy", 0.0) < 0:
        flags.append("negative_revenue_growth")
        penalty += 0.14
    if fundamental.get("debt_to_assets", 0.0) > 60:
        flags.append("high_leverage")
        penalty += 0.14
    if fundamental.get("ocf_to_or", 0.0) < 0.08:
        flags.append("weak_cash_conversion")
        penalty += 0.10
    if moneyflow.get("northbound_change_ratio", 0.0) < -0.03:
        flags.append("northbound_outflow")
        penalty += 0.10
    if moneyflow.get("margin_change_ratio", 0.0) < -0.03:
        flags.append("margin_unwind")
        penalty += 0.08
    if moneyflow.get("block_trade_premium", 0.0) < -0.02:
        flags.append("discounted_block_trade")
        penalty += 0.08
    if moneyflow.get("lhb_net_buy", 0.0) < -0.04:
        flags.append("negative_public_trading_flow")
        penalty += 0.12
    if a_share_risk.get("earnings_warning", False):
        flags.append("earnings_warning")
        penalty += 0.16
    if a_share_risk.get("shareholder_reduction", False):
        flags.append("shareholder_reduction")
        penalty += 0.10
    if a_share_risk.get("pledge_ratio", 0.0) > 0.25:
        flags.append("high_equity_pledge")
        penalty += 0.12
    if a_share_risk.get("audit_risk", False):
        flags.append("audit_risk")
        penalty += 0.18
    if a_share_risk.get("suspension_risk", False):
        flags.append("suspension_risk")
        penalty += 0.10
    if a_share_risk.get("is_st", False):
        flags.append("st_designation")
        penalty += 0.30

    if (
        fundamental.get("profit_yoy", 0.0) < -10
        or fundamental.get("revenue_yoy", 0.0) < -5
        or fundamental.get("debt_to_assets", 0.0) > 75
        or a_share_risk.get("is_st", False)
        or a_share_risk.get("audit_risk", False)
    ):
        veto = True
        flags.append("hard_risk_veto")

    score_penalty = min(0.55, penalty + (0.30 if veto else 0.0))
    overlay = max(0.15, 1.0 - score_penalty)
    return {
        "flags": flags,
        "score_penalty": score_penalty,
        "overlay": overlay,
        "veto": veto,
        "a_share_risk": a_share_risk,
    }


def add_technical_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["ret_1d"] = out["close"].pct_change()
    out["mom_20"] = out["close"].pct_change(20)
    out["mom_60"] = out["close"].pct_change(60)
    out["vol_20"] = out["ret_1d"].rolling(20).std()
    out["ma_20"] = out["close"].rolling(20).mean()
    out["ma_60"] = out["close"].rolling(60).mean()

    delta = out["close"].diff()
    up = delta.clip(lower=0).rolling(14).mean()
    down = (-delta.clip(upper=0)).rolling(14).mean()
    rs = up / down.replace(0, np.nan)
    out["rsi_14"] = 100 - 100 / (1 + rs)
    out["tech_score"] = (
        0.35 * np.tanh(out["mom_20"].fillna(0) * 8)
        + 0.25 * np.tanh(out["mom_60"].fillna(0) * 6)
        + 0.25 * np.where(out["ma_20"] > out["ma_60"], 1, -1)
        - 0.15 * np.tanh(out["vol_20"].fillna(0) * 20)
    )
    out["tech_score"] = out["tech_score"].clip(-1, 1)
    return out


def build_daily_features(
    price_df: pd.DataFrame,
    fundamental_score: float,
    news_score: float,
    policy_score: float,
    moneyflow: Dict[str, float],
    risk_profile: Dict[str, Any],
    buy_threshold: float,
    sell_threshold: float,
) -> pd.DataFrame:
    df = add_technical_features(price_df)
    fund_flow_score = (
        0.30 * np.tanh(moneyflow["northbound_change_ratio"] * 8)
        + 0.25 * np.tanh(moneyflow["margin_change_ratio"] * 10)
        + 0.20 * np.tanh(moneyflow["lhb_net_buy"] * 10)
        - 0.10 * np.tanh(abs(moneyflow["block_trade_premium"]) * 20)
    )
    fund_flow_score = float(np.clip(fund_flow_score, -1, 1))

    df["fundamental_score"] = fundamental_score
    df["news_score"] = news_score
    df["policy_score"] = policy_score
    df["fund_flow_score"] = fund_flow_score
    df["final_score_raw"] = (
        0.30 * df["fundamental_score"]
        + 0.20 * df["news_score"]
        + 0.15 * df["policy_score"]
        + 0.15 * df["fund_flow_score"]
        + 0.20 * df["tech_score"]
    )

    volatility = df["vol_20"].fillna(df["vol_20"].median()).fillna(0)
    risk_penalty = np.tanh(volatility * 15)
    df["risk_overlay"] = risk_profile["overlay"]
    df["risk_score_penalty"] = risk_profile["score_penalty"]
    df["final_score"] = (
        df["final_score_raw"] * df["risk_overlay"] * (1 - 0.25 * risk_penalty) - df["risk_score_penalty"]
    ).clip(-1, 1)
    df["buy_prob"] = 0.5 * (df["final_score"] + 1.0)
    df["signal"] = np.select(
        [df["buy_prob"] >= buy_threshold, df["buy_prob"] <= sell_threshold],
        [1, -1],
        default=0,
    )
    return df


def add_explanations(
    row: pd.Series,
    fin_res: Dict[str, Any],
    news_res: Dict[str, Any],
    policy_res: Dict[str, Any],
    risk_profile: Dict[str, Any],
    sell_threshold: float,
    buy_threshold: float,
) -> str:
    reasons: List[str] = []
    if row["fundamental_score"] > 0.1:
        reasons.append(f"Financial: {fin_res.get('summary', '')}")
    if row["news_score"] > 0.05:
        reasons.append(f"News: {news_res.get('summary', '')}")
    if row["policy_score"] > 0.05:
        reasons.append(f"Policy: {policy_res.get('summary', '')}")
    if row["fund_flow_score"] > 0.05:
        reasons.append("Flow: northbound, margin, and trading-public data are supportive.")
    if row["tech_score"] > 0.05:
        reasons.append("Technical: momentum and moving-average structure are supportive.")
    if risk_profile["flags"]:
        reasons.append(f"Risk: {', '.join(risk_profile['flags'])}.")
    if row["buy_prob"] <= sell_threshold:
        reasons.append("Composite score falls into the sell/avoid range.")
    elif row["buy_prob"] < buy_threshold:
        reasons.append("Composite score remains in the hold/watch range.")
    return " ".join(reasons[:4]) if reasons else "No clear edge. Hold."


def derive_daily_actions(
    df: pd.DataFrame,
    risk_profile: Dict[str, Any],
    buy_threshold: float,
    sell_threshold: float,
    add_threshold: float,
    reduce_threshold: float,
    min_hold_days: int,
    action_cooldown_days: int,
    weak_exit_days: int,
    stop_loss_pct: float,
    trailing_stop_pct: float,
) -> pd.DataFrame:
    out = df.copy().dropna(subset=["ret_1d", "buy_prob"]).reset_index(drop=True)
    actions: List[str] = []
    target_positions: List[float] = []
    current_target = 0.0
    holding_days = 0
    days_since_rebalance = 999
    weak_days = 0
    entry_price = 0.0
    peak_close = 0.0

    for _, row in out.iterrows():
        veto = risk_profile["veto"]
        buy_prob = float(row["buy_prob"])
        final_score = float(row["final_score"])
        tech_score = float(row["tech_score"])
        close_price = float(row["close"])
        ma_20 = float(row["ma_20"]) if pd.notna(row["ma_20"]) else np.nan
        action = "HOLD"
        target = current_target

        if current_target == 0.0:
            holding_days = 0
            weak_days = 0
            if veto or buy_prob <= sell_threshold:
                action = "HOLD_CASH"
                target = 0.0
            elif buy_prob >= buy_threshold and tech_score > 0.0:
                action = "BUY"
                target = 0.5
                holding_days = 1
                days_since_rebalance = 0
                entry_price = close_price
                peak_close = close_price
            else:
                action = "HOLD_CASH"
                target = 0.0
                days_since_rebalance += 1
        else:
            holding_days += 1
            peak_close = max(peak_close, close_price)
            entry_candidate = buy_prob >= max(reduce_threshold, sell_threshold + 0.08)
            weak_signal = (not entry_candidate and buy_prob < max(reduce_threshold, sell_threshold + 0.08)) or (
                tech_score < -0.08 and buy_prob < 0.60
            ) or final_score < 0.08
            weak_days = weak_days + 1 if weak_signal else 0
            if veto or buy_prob <= sell_threshold:
                action = "SELL"
                target = 0.0
                holding_days = 0
                days_since_rebalance = 0
                weak_days = 0
                entry_price = 0.0
                peak_close = 0.0
            elif should_force_exit(
                current_position=current_target,
                holding_days=holding_days,
                buy_prob=buy_prob,
                final_score=final_score,
                tech_score=tech_score,
                close_price=close_price,
                ma_20=ma_20,
                entry_price=entry_price,
                peak_close=peak_close,
                weak_days=weak_days,
                sell_threshold=sell_threshold,
                reduce_threshold=reduce_threshold,
                min_hold_days=min_hold_days,
                entry_candidate=entry_candidate,
                weak_exit_days=weak_exit_days,
                stop_loss_pct=stop_loss_pct,
                trailing_stop_pct=trailing_stop_pct,
            ):
                action = "SELL"
                target = 0.0
                holding_days = 0
                days_since_rebalance = 0
                weak_days = 0
                entry_price = 0.0
                peak_close = 0.0
            elif days_since_rebalance < action_cooldown_days:
                action = "HOLD"
                target = current_target
                days_since_rebalance += 1
            elif buy_prob >= add_threshold and tech_score > 0.15 and current_target < 1.0:
                action = "ADD"
                target = min(1.0, current_target + 0.5)
                days_since_rebalance = 0
            elif buy_prob < reduce_threshold and current_target > 0.5 and holding_days >= min_hold_days:
                action = "REDUCE"
                target = max(0.5, current_target - 0.5)
                days_since_rebalance = 0
            else:
                action = "HOLD"
                target = current_target
                days_since_rebalance += 1

        actions.append(action)
        target_positions.append(target)
        current_target = target

    out["action"] = actions
    out["target_position"] = target_positions
    return out


def run_backtest(
    df: pd.DataFrame,
    initial_capital: float,
    buy_cost: float,
    sell_cost: float,
    risk_profile: Dict[str, Any],
    buy_threshold: float,
    sell_threshold: float,
    add_threshold: float,
    reduce_threshold: float,
    min_hold_days: int,
    action_cooldown_days: int,
    weak_exit_days: int,
    stop_loss_pct: float,
    trailing_stop_pct: float,
) -> Dict[str, Any]:
    bt = derive_daily_actions(
        df=df,
        risk_profile=risk_profile,
        buy_threshold=buy_threshold,
        sell_threshold=sell_threshold,
        add_threshold=add_threshold,
        reduce_threshold=reduce_threshold,
        min_hold_days=min_hold_days,
        action_cooldown_days=action_cooldown_days,
        weak_exit_days=weak_exit_days,
        stop_loss_pct=stop_loss_pct,
        trailing_stop_pct=trailing_stop_pct,
    )
    bt["exec_signal"] = bt["signal"].shift(1).fillna(0)
    bt["exec_buy_prob"] = bt["buy_prob"].shift(1).fillna(0.5)
    bt["exec_action"] = bt["action"].shift(1).fillna("HOLD_CASH")
    bt["position"] = bt["target_position"].shift(1).fillna(0.0)
    prev_position = bt["position"].shift(1).fillna(0.0)
    bt["position_change"] = bt["position"] - prev_position
    buy_delta = bt["position_change"].clip(lower=0.0)
    sell_delta = (-bt["position_change"]).clip(lower=0.0)
    bt["trade"] = np.abs(bt["position_change"])
    bt["cost"] = buy_delta * buy_cost + sell_delta * sell_cost
    bt["strategy_ret"] = bt["position"] * bt["ret_1d"].fillna(0.0) - bt["cost"]
    bt["equity"] = initial_capital * (1 + bt["strategy_ret"]).cumprod()
    bt["benchmark"] = initial_capital * (1 + bt["ret_1d"].fillna(0.0)).cumprod()
    bt["drawdown"] = bt["equity"] / bt["equity"].cummax() - 1

    daily = bt["strategy_ret"].fillna(0.0)
    metrics = compute_return_metrics(daily, initial_capital)
    action_counts = bt["action"].value_counts().to_dict()

    holding_days = 0
    hold_durations: List[int] = []
    for action in bt["action"]:
        if action == "BUY":
            holding_days = 1
        elif action in {"HOLD", "ADD", "REDUCE"} and holding_days > 0:
            holding_days += 1
        elif action == "SELL" and holding_days > 0:
            hold_durations.append(holding_days)
            holding_days = 0
    if holding_days > 0:
        hold_durations.append(holding_days)

    metrics.update(
        {
            "annual_turnover": float(bt["trade"].mean() * 252),
            "total_return": float(bt["equity"].iloc[-1] / initial_capital - 1),
            "trade_count": int((bt["trade"] > 0).sum()),
            "buy_count": int(action_counts.get("BUY", 0)),
            "add_count": int(action_counts.get("ADD", 0)),
            "reduce_count": int(action_counts.get("REDUCE", 0)),
            "sell_count": int(action_counts.get("SELL", 0)),
            "hold_count": int(action_counts.get("HOLD", 0)),
            "avg_position": float(bt["position"].mean()),
            "avg_holding_days": float(np.mean(hold_durations)) if hold_durations else 0.0,
            "last_equity": float(bt["equity"].iloc[-1]),
        }
    )
    return {"backtest": bt, "metrics": metrics}


def compute_return_metrics(daily_returns: pd.Series, initial_capital: float) -> Dict[str, Any]:
    daily = daily_returns.fillna(0.0)
    if len(daily) == 0:
        return {
            "annual_return": 0.0,
            "annual_vol": 0.0,
            "sharpe": None,
            "max_drawdown": 0.0,
            "win_rate": 0.0,
            "total_return": 0.0,
            "last_equity": initial_capital,
        }

    equity = initial_capital * (1 + daily).cumprod()
    ann_return = float((1 + daily.mean()) ** 252 - 1)
    ann_vol = float(daily.std(ddof=0) * np.sqrt(252))
    sharpe = ann_return / ann_vol if ann_vol > 0 else None
    running_max = equity.cummax()
    max_drawdown = float((equity / running_max - 1).min())
    return {
        "annual_return": ann_return,
        "annual_vol": ann_vol,
        "sharpe": float(sharpe) if sharpe is not None else None,
        "max_drawdown": max_drawdown,
        "win_rate": float((daily > 0).mean()),
        "total_return": float(equity.iloc[-1] / initial_capital - 1),
        "last_equity": float(equity.iloc[-1]),
    }


def decide_action(buy_prob: float, buy_threshold: float, sell_threshold: float) -> str:
    if buy_prob >= buy_threshold:
        return "BUY"
    if buy_prob <= sell_threshold:
        return "SELL"
    return "HOLD"


def merge_decisions(*decisions: str) -> str:
    order = {"BUY": 3, "HOLD": 2, "SELL": 1, "VETO": 0}
    return min(decisions, key=lambda decision: order.get(decision, 2))


def score_symbol(record: Dict[str, str], args: argparse.Namespace) -> Dict[str, Any]:
    symbol = record["symbol"]
    company_name = record.get("name", "")
    industry = record.get("industry", "")
    price_df = fetch_price_akshare(symbol, args.start_date, args.end_date)
    price_df["symbol"] = symbol
    fundamental = fetch_fundamental_snapshot(symbol)
    news = fetch_news_articles(symbol, company_name=company_name, industry=industry)
    policies = fetch_policy_texts(args.policy_keyword)
    moneyflow = fetch_moneyflow_snapshot(symbol)
    a_share_risk = fetch_a_share_risk_snapshot(symbol, company_name=company_name, industry=industry)
    risk_profile = build_risk_profile(fundamental, moneyflow, a_share_risk)

    fin_res = analyze_with_qwen(
        "financial",
        {
            "symbol": symbol,
            "company_name": company_name,
            "industry": industry,
            "fundamental": fundamental,
        },
    )
    news_res = analyze_with_qwen(
        "news",
        {
            "symbol": symbol,
            "company_name": company_name,
            "industry": industry,
            "news": news,
        },
    )
    policy_res = analyze_with_qwen(
        "policy",
        {
            "symbol": symbol,
            "company_name": company_name,
            "industry": industry,
            "policies": policies,
        },
    )

    features = build_daily_features(
        price_df=price_df,
        fundamental_score=float(fin_res.get("score", 0.0)),
        news_score=float(news_res.get("score", 0.0)),
        policy_score=float(policy_res.get("score", 0.0)),
        moneyflow=moneyflow,
        risk_profile=risk_profile,
        buy_threshold=args.buy_threshold,
        sell_threshold=args.sell_threshold,
    )

    latest = features.iloc[-1].copy()
    latest["symbol"] = symbol
    explanation = add_explanations(
        latest,
        fin_res=fin_res,
        news_res=news_res,
        policy_res=policy_res,
        risk_profile=risk_profile,
        sell_threshold=args.sell_threshold,
        buy_threshold=args.buy_threshold,
    )
    raw_decision = "VETO" if risk_profile["veto"] else decide_action(float(latest["buy_prob"]), args.buy_threshold, args.sell_threshold)
    backtest = run_backtest(
        df=features,
        initial_capital=args.initial_capital,
        buy_cost=args.buy_cost,
        sell_cost=args.sell_cost,
        risk_profile=risk_profile,
        buy_threshold=args.buy_threshold,
        sell_threshold=args.sell_threshold,
        add_threshold=args.add_threshold,
        reduce_threshold=args.reduce_threshold,
        min_hold_days=args.min_hold_days,
        action_cooldown_days=args.action_cooldown_days,
        weak_exit_days=args.weak_exit_days,
        stop_loss_pct=args.stop_loss_pct,
        trailing_stop_pct=args.trailing_stop_pct,
    )
    latest_action = backtest["backtest"]["action"].iloc[-1] if not backtest["backtest"].empty else "HOLD_CASH"

    return {
        "symbol": symbol,
        "company_name": company_name,
        "industry": industry,
        "latest": latest,
        "latest_action": latest_action,
        "decision": raw_decision,
        "raw_decision": raw_decision,
        "explanation": explanation,
        "risk_profile": risk_profile,
        "modules": {
            "financial": fin_res,
            "news": news_res,
            "policy": policy_res,
            "moneyflow_snapshot": moneyflow,
            "a_share_risk_snapshot": a_share_risk,
        },
        "metrics": backtest["metrics"],
        "backtest_df": backtest["backtest"],
    }


def save_symbol_outputs(output_dir: Path, result: Dict[str, Any]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    latest = result["latest"]
    summary = {
        "symbol": result["symbol"],
        "company_name": result["company_name"],
        "industry": result["industry"],
        "date": str(pd.Timestamp(latest["date"]).date()),
        "decision": result["decision"],
        "latest_action": result.get("latest_action"),
        "raw_decision": result.get("raw_decision", result["decision"]),
        "buy_prob": float(latest["buy_prob"]),
        "final_score": float(latest["final_score"]),
        "explanation": result["explanation"],
        "risk_profile": result["risk_profile"],
        "modules": result["modules"],
        "metrics": result["metrics"],
    }
    write_json_file(output_dir / "summary.json", summary)
    result["backtest_df"].to_csv(output_dir / "backtest.csv", index=False, encoding="utf-8-sig")


def build_ranking_rows(results: List[Dict[str, Any]]) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for result in results:
        latest = result["latest"]
        modules = result["modules"]
        rows.append(
            {
                "symbol": result["symbol"],
                "company_name": result["company_name"],
                "industry": result["industry"],
                "date": str(pd.Timestamp(latest["date"]).date()),
                "decision": result["decision"],
                "latest_action": result.get("latest_action"),
                "raw_decision": result.get("raw_decision", result["decision"]),
                "buy_prob": float(latest["buy_prob"]),
                "final_score": float(latest["final_score"]),
                "fundamental_score": float(latest["fundamental_score"]),
                "news_score": float(latest["news_score"]),
                "policy_score": float(latest["policy_score"]),
                "fund_flow_score": float(latest["fund_flow_score"]),
                "tech_score": float(latest["tech_score"]),
                "financial_confidence": safe_float(modules["financial"].get("confidence")),
                "news_confidence": safe_float(modules["news"].get("confidence")),
                "policy_confidence": safe_float(modules["policy"].get("confidence")),
                "annual_return": safe_float(result["metrics"].get("annual_return")),
                "sharpe": safe_float(result["metrics"].get("sharpe")),
                "max_drawdown": safe_float(result["metrics"].get("max_drawdown")),
                "risk_flags": "|".join(result["risk_profile"]["flags"]),
                "risk_veto": bool(result["risk_profile"]["veto"]),
                "is_st": bool(result["risk_profile"]["a_share_risk"].get("is_st", False)),
                "earnings_warning": bool(result["risk_profile"]["a_share_risk"].get("earnings_warning", False)),
                "shareholder_reduction": bool(result["risk_profile"]["a_share_risk"].get("shareholder_reduction", False)),
                "pledge_ratio": safe_float(result["risk_profile"]["a_share_risk"].get("pledge_ratio")),
                "audit_risk": bool(result["risk_profile"]["a_share_risk"].get("audit_risk", False)),
                "risk_sources": "|".join(result["risk_profile"]["a_share_risk"].get("risk_sources", [])),
                "explanation": result["explanation"],
            }
        )
    ranking = pd.DataFrame(rows)
    if not ranking.empty:
        ranking = ranking.sort_values(
            by=["buy_prob", "final_score", "sharpe", "annual_return"],
            ascending=[False, False, False, False],
        ).reset_index(drop=True)
        ranking.insert(0, "rank", np.arange(1, len(ranking) + 1))
    return ranking


def run_portfolio_backtest(
    results: List[Dict[str, Any]],
    initial_capital: float,
    buy_fraction: float,
    max_positions: int,
    args: argparse.Namespace,
    output_dir: Path,
) -> Dict[str, Any]:
    frames: List[pd.DataFrame] = []
    for result in results:
        bt = result["backtest_df"][
            [
                "date",
                "symbol",
                "close",
                "ma_20",
                "ret_1d",
                "buy_prob",
                "final_score",
                "tech_score",
                "fundamental_score",
                "news_score",
                "policy_score",
            ]
        ].copy()
        bt["date"] = pd.to_datetime(bt["date"])
        bt["company_name"] = result["company_name"]
        bt["industry"] = result["industry"]
        bt["risk_flags"] = "|".join(result["risk_profile"]["flags"])
        bt["risk_veto"] = bool(result["risk_profile"]["veto"])
        frames.append(bt)

    panel = pd.concat(frames, ignore_index=True)
    panel["selected"] = 0
    panel["effective_position"] = 0.0
    panel["portfolio_action"] = "HOLD_CASH"
    panel["portfolio_target_position"] = 0.0
    panel["fallback_action"] = "HOLD_CASH"
    panel["fallback_target_position"] = 0.0
    panel["decision_source"] = "rule"
    panel["entry_candidate"] = False
    panel["entry_rank"] = 999
    panel["action_reason"] = ""
    cache_dir = get_action_cache_dir(output_dir)
    state: Dict[str, Dict[str, Any]] = {
        result["symbol"]: {
            "position": 0.0,
            "holding_days": 0,
            "last_action": "HOLD_CASH",
            "days_since_rebalance": 999,
            "weak_days": 0,
            "entry_price": 0.0,
            "peak_close": 0.0,
        }
        for result in results
    }

    for date, day_df in panel.groupby("date", sort=True):
        working = day_df.copy()
        working["current_position"] = working["symbol"].map(lambda symbol: state[symbol]["position"])
        working["holding_days"] = working["symbol"].map(lambda symbol: state[symbol]["holding_days"])
        working["days_since_rebalance"] = working["symbol"].map(lambda symbol: state[symbol]["days_since_rebalance"])
        working["weak_days"] = working["symbol"].map(lambda symbol: state[symbol]["weak_days"])
        working["entry_price"] = working["symbol"].map(lambda symbol: state[symbol]["entry_price"])
        working["peak_close"] = working["symbol"].map(lambda symbol: state[symbol]["peak_close"])
        ranked_candidates = (
            working.loc[~working["risk_veto"]]
            .sort_values(["buy_prob", "final_score"], ascending=False)
            .head(max(1, max_positions))
            .copy()
        )
        entry_symbols = set(ranked_candidates["symbol"].tolist())
        top_buy_prob = float(ranked_candidates["buy_prob"].max()) if not ranked_candidates.empty else 0.0
        dynamic_buy_threshold = min(args.buy_threshold, max(args.sell_threshold + 0.10, min(0.60, top_buy_prob)))
        dynamic_add_threshold = min(args.add_threshold, max(dynamic_buy_threshold + 0.05, args.reduce_threshold + 0.08))
        working["entry_candidate"] = working["symbol"].isin(entry_symbols)
        working["entry_rank"] = (
            working["buy_prob"].rank(method="first", ascending=False).astype(int)
        )
        working["fallback"] = working.apply(
            lambda row: rule_action_for_state(
                prev_position=float(row["current_position"]),
                buy_prob=float(row["buy_prob"]),
                tech_score=float(row["tech_score"]),
                veto=bool(row["risk_veto"]),
                buy_threshold=dynamic_buy_threshold,
                sell_threshold=args.sell_threshold,
                add_threshold=dynamic_add_threshold,
                reduce_threshold=args.reduce_threshold,
                holding_days=int(row["holding_days"]),
                min_hold_days=args.min_hold_days,
                entry_candidate=bool(row["entry_candidate"]),
                days_since_rebalance=int(row["days_since_rebalance"]),
                action_cooldown_days=args.action_cooldown_days,
            ),
            axis=1,
        )

        held_rows = working.loc[working["current_position"] > 0]
        candidate_rows = working.sort_values("buy_prob", ascending=False).head(max(1, args.llm_action_max_symbols))
        decision_rows = pd.concat([held_rows, candidate_rows], ignore_index=True).drop_duplicates(subset=["symbol"])
        decision_symbols = set(decision_rows["symbol"].tolist())

        if args.use_llm_actions and not decision_rows.empty:
            llm_inputs = decision_rows[
                [
                    "symbol",
                    "company_name",
                    "industry",
                    "current_position",
                    "holding_days",
                    "days_since_rebalance",
                    "buy_prob",
                    "final_score",
                    "tech_score",
                    "risk_flags",
                    "risk_veto",
                    "entry_candidate",
                    "entry_rank",
                    "fundamental_score",
                    "news_score",
                    "policy_score",
                    "fallback",
                ]
            ].to_dict(orient="records")
            llm_decisions = decide_daily_actions_with_llm(
                date=pd.Timestamp(date),
                symbol_rows=llm_inputs,
                args=args,
                cache_dir=cache_dir,
            )
        else:
            llm_decisions = {row["symbol"]: row["fallback"] for row in decision_rows.to_dict(orient="records")}

        desired_positions: List[Dict[str, Any]] = []
        for _, row in working.iterrows():
            symbol = row["symbol"]
            current_position = float(state[symbol]["position"])
            decision = llm_decisions.get(symbol, {"action": "HOLD_CASH", "target_position": 0.0})
            desired_positions.append(
                {
                    "symbol": symbol,
                    "current_position": current_position,
                    "buy_prob": float(row["buy_prob"]),
                    "final_score": float(row["final_score"]),
                    "action": decision["action"],
                    "target_position": float(decision["target_position"]),
                }
            )

        desired_df = pd.DataFrame(desired_positions)
        keep_symbols = set()
        if not desired_df.empty:
            keep_df = desired_df.loc[desired_df["target_position"] > 0].copy()
            if not keep_df.empty:
                keep_df = keep_df.sort_values(
                    by=["current_position", "target_position", "buy_prob", "final_score"],
                    ascending=[False, False, False, False],
                ).head(max_positions)
                keep_symbols = set(keep_df["symbol"].tolist())

        for _, row in working.iterrows():
            symbol = row["symbol"]
            current_position = float(state[symbol]["position"])
            prev_holding_days = int(state[symbol]["holding_days"])
            prev_days_since_rebalance = int(state[symbol]["days_since_rebalance"])
            prev_weak_days = int(state[symbol]["weak_days"])
            prev_entry_price = float(state[symbol]["entry_price"])
            prev_peak_close = float(state[symbol]["peak_close"])
            close_price = float(row["close"])
            ma_20 = float(row["ma_20"]) if pd.notna(row["ma_20"]) else np.nan
            decision = llm_decisions.get(symbol, {"action": "HOLD_CASH", "target_position": 0.0})
            action = decision["action"]
            target_position = float(decision["target_position"])
            fallback = row["fallback"]
            decision_source = "llm" if args.use_llm_actions and symbol in decision_symbols else "rule"

            updated_peak_close = max(prev_peak_close, close_price) if current_position > 0 else close_price
            weak_signal = (
                (not bool(row["entry_candidate"]) and float(row["buy_prob"]) < max(args.reduce_threshold, args.sell_threshold + 0.08))
                or (float(row["tech_score"]) < -0.08 and float(row["buy_prob"]) < 0.60)
                or float(row["final_score"]) < 0.08
            )
            updated_weak_days = prev_weak_days + 1 if (current_position > 0 and weak_signal) else 0

            if should_force_exit(
                current_position=current_position,
                holding_days=prev_holding_days,
                buy_prob=float(row["buy_prob"]),
                final_score=float(row["final_score"]),
                tech_score=float(row["tech_score"]),
                close_price=close_price,
                ma_20=ma_20,
                entry_price=prev_entry_price,
                peak_close=updated_peak_close,
                weak_days=updated_weak_days,
                sell_threshold=args.sell_threshold,
                reduce_threshold=args.reduce_threshold,
                min_hold_days=args.min_hold_days,
                entry_candidate=bool(row["entry_candidate"]),
                weak_exit_days=args.weak_exit_days,
                stop_loss_pct=args.stop_loss_pct,
                trailing_stop_pct=args.trailing_stop_pct,
            ):
                action = "SELL"
                target_position = 0.0
                decision_source = "exit_rule"

            if target_position > 0 and symbol not in keep_symbols:
                if current_position > 0:
                    action = "SELL"
                else:
                    action = "HOLD_CASH"
                target_position = 0.0
                decision_source = "portfolio_cap"

            if target_position > 0:
                next_holding_days = prev_holding_days + 1 if current_position > 0 else 1
            else:
                next_holding_days = 0
            if abs(target_position - current_position) > 1e-9:
                next_days_since_rebalance = 0
            else:
                next_days_since_rebalance = prev_days_since_rebalance + 1
            if target_position > 0:
                next_entry_price = prev_entry_price if current_position > 0 and prev_entry_price > 0 else close_price
                next_peak_close = max(prev_peak_close, close_price) if current_position > 0 else close_price
                next_weak_days = updated_weak_days
            else:
                next_entry_price = 0.0
                next_peak_close = 0.0
                next_weak_days = 0

            state[symbol]["position"] = target_position
            state[symbol]["holding_days"] = next_holding_days
            state[symbol]["last_action"] = action
            state[symbol]["days_since_rebalance"] = next_days_since_rebalance
            state[symbol]["entry_price"] = next_entry_price
            state[symbol]["peak_close"] = next_peak_close
            state[symbol]["weak_days"] = next_weak_days

            panel.loc[row.name, "selected"] = 1 if target_position > 0 else 0
            panel.loc[row.name, "effective_position"] = current_position
            panel.loc[row.name, "portfolio_action"] = action
            panel.loc[row.name, "portfolio_target_position"] = target_position
            panel.loc[row.name, "fallback_action"] = fallback["action"]
            panel.loc[row.name, "fallback_target_position"] = float(fallback["target_position"])
            panel.loc[row.name, "decision_source"] = decision_source
            panel.loc[row.name, "entry_candidate"] = bool(row["entry_candidate"])
            panel.loc[row.name, "entry_rank"] = int(row["entry_rank"])
            panel.loc[row.name, "action_reason"] = build_action_reason(
                action=action,
                current_position=current_position,
                target_position=target_position,
                buy_prob=float(row["buy_prob"]),
                final_score=float(row["final_score"]),
                tech_score=float(row["tech_score"]),
                risk_veto=bool(row["risk_veto"]),
                risk_flags=str(row["risk_flags"]),
                entry_candidate=bool(row["entry_candidate"]),
                entry_rank=int(row["entry_rank"]),
                decision_source=decision_source,
            )

    panel = panel.sort_values(["symbol", "date"]).reset_index(drop=True)
    prev_effective = panel.groupby("symbol")["effective_position"].shift(1).fillna(0.0)
    panel["exec_position_change"] = panel["effective_position"] - prev_effective
    panel["decision_position_change"] = panel["portfolio_target_position"] - panel["effective_position"]
    panel["position_change"] = panel["decision_position_change"]
    buy_delta = panel["exec_position_change"].clip(lower=0.0)
    sell_delta = (-panel["exec_position_change"]).clip(lower=0.0)
    panel["trade_cost"] = buy_delta * args.buy_cost + sell_delta * args.sell_cost
    panel["strategy_ret"] = panel["effective_position"] * panel["ret_1d"].fillna(0.0) - panel["trade_cost"]
    panel["buy_action_flag"] = (panel["portfolio_action"] == "BUY").astype(int)
    panel["add_action_flag"] = (panel["portfolio_action"] == "ADD").astype(int)
    panel["reduce_action_flag"] = (panel["portfolio_action"] == "REDUCE").astype(int)
    panel["sell_action_flag"] = (panel["portfolio_action"] == "SELL").astype(int)

    grouped = (
        panel.groupby("date", sort=True)
        .agg(
            universe_size=("symbol", "size"),
            active_count=("effective_position", lambda x: int((x > 0).sum())),
            selected_count=("portfolio_target_position", lambda x: int((x > 0).sum())),
            gross_ret_sum=("ret_1d", "sum"),
            benchmark_ret=("ret_1d", "mean"),
            cost_sum=("trade_cost", "sum"),
            buy_actions=("buy_action_flag", "sum"),
            add_actions=("add_action_flag", "sum"),
            reduce_actions=("reduce_action_flag", "sum"),
            sell_actions=("sell_action_flag", "sum"),
        )
        .reset_index()
    )
    grouped["portfolio_ret"] = 0.0
    active_mask = grouped["active_count"] > 0
    strategy_sum = panel.groupby("date", sort=True)["strategy_ret"].sum().reset_index(drop=True)
    grouped.loc[active_mask, "portfolio_ret"] = (
        strategy_sum.loc[active_mask].to_numpy() / grouped.loc[active_mask, "active_count"].to_numpy()
    )
    grouped["equity"] = initial_capital * (1 + grouped["portfolio_ret"]).cumprod()
    grouped["benchmark_equity"] = initial_capital * (1 + grouped["benchmark_ret"]).cumprod()
    grouped["drawdown"] = grouped["equity"] / grouped["equity"].cummax() - 1
    grouped["benchmark_drawdown"] = grouped["benchmark_equity"] / grouped["benchmark_equity"].cummax() - 1

    metrics = compute_return_metrics(grouped["portfolio_ret"], initial_capital)
    benchmark_metrics = compute_return_metrics(grouped["benchmark_ret"], initial_capital)
    metrics["annual_turnover_days"] = float((grouped["cost_sum"] > 0).mean() * 252)
    metrics["avg_active_positions"] = float(grouped["active_count"].mean())
    metrics["avg_selected_positions"] = float(grouped["selected_count"].mean())
    metrics["benchmark_annual_return"] = benchmark_metrics["annual_return"]
    metrics["benchmark_total_return"] = benchmark_metrics["total_return"]
    metrics["benchmark_last_equity"] = benchmark_metrics["last_equity"]
    metrics["portfolio_buy_fraction"] = buy_fraction
    metrics["portfolio_max_positions"] = max_positions
    metrics["portfolio_buy_actions"] = int(grouped["buy_actions"].sum())
    metrics["portfolio_add_actions"] = int(grouped["add_actions"].sum())
    metrics["portfolio_reduce_actions"] = int(grouped["reduce_actions"].sum())
    metrics["portfolio_sell_actions"] = int(grouped["sell_actions"].sum())
    metrics["use_llm_actions"] = bool(args.use_llm_actions)
    metrics["llm_action_max_symbols"] = int(args.llm_action_max_symbols)
    metrics["decision_source_counts"] = panel["decision_source"].value_counts().to_dict()
    return {"backtest": grouped, "panel": panel, "metrics": metrics}


def save_pool_outputs(output_dir: Path, ranking: pd.DataFrame, results: List[Dict[str, Any]]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    ranking.to_csv(output_dir / "ranking.csv", index=False, encoding="utf-8-sig")
    write_json_file(output_dir / "ranking.json", ranking.to_dict(orient="records"))

    symbols_dir = output_dir / "symbols"
    if symbols_dir.exists():
        shutil.rmtree(symbols_dir)

    pool_summary = {
        "count": int(len(ranking)),
        "top_symbol": ranking.iloc[0]["symbol"] if not ranking.empty else None,
        "top_decision": ranking.iloc[0]["decision"] if not ranking.empty else None,
        "decision_counts": ranking["decision"].value_counts().to_dict() if not ranking.empty else {},
        "generated_at": str(pd.Timestamp.now(tz="UTC")),
    }
    write_json_file(output_dir / "pool_summary.json", pool_summary)

    for result in results:
        save_symbol_outputs(symbols_dir / result["symbol"], result)


def save_portfolio_outputs(output_dir: Path, portfolio_result: Dict[str, Any]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    portfolio_result["backtest"].to_csv(output_dir / "portfolio_backtest.csv", index=False, encoding="utf-8-sig")
    portfolio_result["panel"].to_csv(output_dir / "portfolio_action_audit.csv", index=False, encoding="utf-8-sig")
    trade_audit = portfolio_result["panel"].loc[
        (portfolio_result["panel"]["portfolio_action"] != "HOLD_CASH")
        | (portfolio_result["panel"]["effective_position"] > 0)
        | (portfolio_result["panel"]["portfolio_target_position"] > 0)
    ].copy()
    trade_audit.to_csv(output_dir / "portfolio_trade_audit.csv", index=False, encoding="utf-8-sig")
    write_json_file(output_dir / "portfolio_summary.json", portfolio_result["metrics"])
    try:
        import matplotlib.pyplot as plt

        bt = portfolio_result["backtest"]
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(bt["date"], bt["equity"], label="portfolio")
        ax.plot(bt["date"], bt["benchmark_equity"], label="benchmark")
        ax.set_title("Portfolio Equity Curve")
        ax.legend()
        fig.tight_layout()
        fig.savefig(output_dir / "portfolio_equity.png", dpi=150)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(bt["date"], bt["drawdown"], label="portfolio_drawdown")
        ax.plot(bt["date"], bt["benchmark_drawdown"], label="benchmark_drawdown")
        ax.set_title("Portfolio Drawdown")
        ax.legend()
        fig.tight_layout()
        fig.savefig(output_dir / "portfolio_drawdown.png", dpi=150)
        plt.close(fig)
    except Exception:
        pass


def print_single_result(result: Dict[str, Any], output_dir: Path) -> None:
    latest = result["latest"]
    print("=" * 88)
    label = f"{result['symbol']} {result['company_name']}".strip()
    print(f"Symbol: {label}")
    if result["industry"]:
        print(f"Industry: {result['industry']}")
    print(f"Date: {pd.Timestamp(latest['date']).date()}")
    print(f"Decision: {result['decision']}")
    print(f"buy_prob: {float(latest['buy_prob']):.3f}, final_score: {float(latest['final_score']):.3f}")
    print(f"Explanation: {result['explanation']}")
    print("-" * 88)
    print("Module scores")
    print(json.dumps(result["modules"], ensure_ascii=False, indent=2))
    print("-" * 88)
    print("Backtest metrics")
    print(json.dumps(result["metrics"], ensure_ascii=False, indent=2))
    print(f"Output directory: {output_dir.resolve()}")
    print("=" * 88)


def print_pool_result(ranking: pd.DataFrame, output_dir: Path) -> None:
    print("=" * 88)
    print(f"Scored symbols: {len(ranking)}")
    if ranking.empty:
        print("No symbols were scored.")
        print("=" * 88)
        return
    preview = ranking[["rank", "symbol", "decision", "buy_prob", "final_score", "sharpe"]]
    print(preview.to_string(index=False))
    print("-" * 88)
    print(f"Decision counts: {ranking['decision'].value_counts().to_dict()}")
    top_pick = ranking.iloc[0]
    print(
        "Top pick: "
        f"{top_pick['symbol']} | decision={top_pick['decision']} | "
        f"buy_prob={top_pick['buy_prob']:.3f} | final_score={top_pick['final_score']:.3f}"
    )
    print(f"Output directory: {output_dir.resolve()}")
    print("=" * 88)


def print_portfolio_result(portfolio_result: Dict[str, Any]) -> None:
    metrics = portfolio_result["metrics"]
    print("Portfolio backtest")
    print(
        json.dumps(
            {
                "total_return": metrics["total_return"],
                "annual_return": metrics["annual_return"],
                "annual_vol": metrics["annual_vol"],
                "sharpe": metrics["sharpe"],
                "max_drawdown": metrics["max_drawdown"],
                "avg_active_positions": metrics["avg_active_positions"],
                "avg_selected_positions": metrics["avg_selected_positions"],
                "buy_actions": metrics["portfolio_buy_actions"],
                "add_actions": metrics["portfolio_add_actions"],
                "reduce_actions": metrics["portfolio_reduce_actions"],
                "sell_actions": metrics["portfolio_sell_actions"],
                "portfolio_buy_fraction": metrics["portfolio_buy_fraction"],
                "portfolio_max_positions": metrics["portfolio_max_positions"],
                "use_llm_actions": metrics["use_llm_actions"],
                "llm_action_max_symbols": metrics["llm_action_max_symbols"],
                "decision_source_counts": metrics["decision_source_counts"],
                "benchmark_total_return": metrics["benchmark_total_return"],
                "benchmark_annual_return": metrics["benchmark_annual_return"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    print("-" * 88)


def apply_pool_decisions(results: List[Dict[str, Any]], top_buy_pct: float, bottom_sell_pct: float) -> None:
    if not results:
        return

    sorted_results = sorted(
        results,
        key=lambda result: (
            float(result["latest"]["buy_prob"]),
            float(result["latest"]["final_score"]),
            safe_float(result["metrics"].get("sharpe")) or -999.0,
            safe_float(result["metrics"].get("annual_return")) or -999.0,
        ),
        reverse=True,
    )

    count = len(sorted_results)
    buy_count = max(1, int(np.ceil(count * max(0.0, top_buy_pct))))
    sell_count = max(1, int(np.ceil(count * max(0.0, bottom_sell_pct)))) if count >= 5 else 0

    for index, result in enumerate(sorted_results):
        if result["raw_decision"] == "VETO":
            result["decision"] = "VETO"
            continue

        if index < buy_count:
            bucket_decision = "BUY"
        elif index >= count - sell_count:
            bucket_decision = "SELL"
        else:
            bucket_decision = "HOLD"

        result["decision"] = merge_decisions(result["raw_decision"], bucket_decision)


def main() -> None:
    global DEBUG_TUSHARE
    load_dotenv(PROJECT_ROOT / ".env")
    args = parse_args()
    DEBUG_TUSHARE = args.debug_tushare
    symbols = load_symbol_pool(args)
    output_dir = Path(args.output_dir)

    results: List[Dict[str, Any]] = []
    for record in symbols:
        label = f"{record['symbol']} {record.get('name', '')}".strip()
        print(f"[run] scoring {label}")
        results.append(score_symbol(record, args))

    if len(results) == 1:
        save_symbol_outputs(output_dir, results[0])
        print_single_result(results[0], output_dir)
        return

    apply_pool_decisions(results, args.top_buy_pct, args.bottom_sell_pct)
    ranking = build_ranking_rows(results)
    save_pool_outputs(output_dir, ranking, results)
    portfolio_result = run_portfolio_backtest(
        results,
        args.initial_capital,
        buy_fraction=args.portfolio_buy_fraction,
        max_positions=args.portfolio_max_positions,
        args=args,
        output_dir=output_dir,
    )
    save_portfolio_outputs(output_dir, portfolio_result)
    print_pool_result(ranking, output_dir)
    print_portfolio_result(portfolio_result)


if __name__ == "__main__":
    main()

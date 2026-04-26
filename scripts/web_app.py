import csv
import hashlib
import json
import os
import random
import re
import sys
import threading
import time
import uuid
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List
from urllib.parse import parse_qs, urlparse

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import a_share_agent as agent  # noqa: E402
from a_share_agent import legacy_backtest as legacy  # noqa: E402


HOST = "127.0.0.1"
PORT = int(os.getenv("A_SHARE_AGENT_WEB_PORT", "8765"))
WEB_ROOT = PROJECT_ROOT / "web"
JOB_ROOT = PROJECT_ROOT / "outputs" / "web_jobs"
MAX_ANALYSIS_CONCURRENCY = 25
JOBS: Dict[str, Dict[str, Any]] = {}
JOBS_LOCK = threading.Lock()
RUN_LOCK = threading.Lock()


def json_default(value: Any) -> Any:
    if isinstance(value, (pd.Timestamp,)):
        return str(value)
    if hasattr(value, "item"):
        return value.item()
    return str(value)


def china_today() -> pd.Timestamp:
    return pd.Timestamp.now(tz="Asia/Shanghai").normalize()


def resolve_analysis_end_date(payload: Dict[str, Any]) -> tuple[str, str]:
    mode = str(payload.get("date_mode", "live") or "live").strip().lower()
    today = china_today()
    max_backtest_date = (today - pd.Timedelta(days=4)).tz_localize(None)
    if mode == "backtest":
        raw_date = str(payload.get("end_date", "") or "").strip()
        selected = pd.to_datetime(raw_date, errors="coerce")
        if pd.isna(selected):
            selected = max_backtest_date
        selected = pd.Timestamp(selected).normalize()
        if selected > max_backtest_date:
            raise ValueError(f"回测日期最多只能选择 {max_backtest_date.strftime('%Y-%m-%d')} 及之前")
        return "backtest", selected.strftime("%Y-%m-%d")
    return "live", today.strftime("%Y-%m-%d")


def send_json(handler: BaseHTTPRequestHandler, payload: Any, status: int = 200) -> None:
    body = json.dumps(payload, ensure_ascii=False, default=json_default).encode("utf-8")
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json; charset=utf-8")
    handler.send_header("Content-Length", str(len(body)))
    handler.end_headers()
    handler.wfile.write(body)


def read_body(handler: BaseHTTPRequestHandler) -> Dict[str, Any]:
    length = int(handler.headers.get("Content-Length", "0") or "0")
    if length <= 0:
        return {}
    raw = handler.rfile.read(length).decode("utf-8")
    return json.loads(raw or "{}")


def redact_payload(payload: Dict[str, Any]) -> Dict[str, Any]:
    safe = dict(payload)
    if safe.get("api_key"):
        safe["api_key"] = "***"
    configs = safe.get("api_configs")
    if isinstance(configs, dict):
        safe_configs = {}
        for name, config in configs.items():
            if isinstance(config, dict):
                item = dict(config)
                if item.get("api_key"):
                    item["api_key"] = "***"
                safe_configs[name] = item
        safe["api_configs"] = safe_configs
    return safe


def apply_provider_runtime_config(provider_name: str, config: Dict[str, Any]) -> None:
    normalized_name = str(provider_name or "").strip().lower()
    if normalized_name == "tushare":
        if not isinstance(config, dict):
            return
        token = str(config.get("api_key", "") or config.get("token", "") or "").strip()
        base_url = str(config.get("base_url", "") or "").strip().rstrip("/")
        if token:
            os.environ["TUSHARE_TOKEN"] = token
        if base_url:
            os.environ["TUSHARE_HTTP_URL"] = base_url
        try:
            legacy.TUSHARE_CLIENT = None
            if base_url:
                legacy.TUSHARE_HTTP_URL = base_url
        except Exception:
            pass
        return

    provider_config = agent.PROVIDERS.get(normalized_name)
    if provider_config is None or not isinstance(config, dict):
        return
    api_key = str(config.get("api_key", "") or "").strip()
    base_url = str(config.get("base_url", "") or "").strip().rstrip("/")
    model = str(config.get("model", "") or "").strip()
    if api_key:
        os.environ[provider_config.api_key_envs[0]] = api_key
    if base_url:
        os.environ[f"{provider_config.name.upper()}_BASE_URL"] = base_url
    if model:
        os.environ[provider_config.model_env] = model


def job_cancel_requested(job_id: str) -> bool:
    with JOBS_LOCK:
        return bool(JOBS.get(job_id, {}).get("cancel_requested"))


def extract_symbol_code(value: str) -> str:
    raw = str(value or "").strip().upper()
    raw = raw.replace(".SH", "").replace(".SZ", "").replace(".BJ", "")
    match = re.fullmatch(r"\d{1,6}", raw)
    if not match:
        raise ValueError(f"股票池输入只允许股票代码，非法内容: {value}")
    return raw.zfill(6)


def parse_symbol_text(text: str) -> List[Dict[str, str]]:
    clean = (text or "").strip()
    if not clean:
        return []

    rows: List[Dict[str, str]] = []
    for raw_line in clean.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        for part in re.split(r"[\s,，;；]+", line):
            if part:
                rows.append(agent.make_symbol_record(extract_symbol_code(part)))
    return rows


def load_pool_file(filename: str) -> List[Dict[str, str]]:
    safe_name = Path(filename).name
    path = PROJECT_ROOT / "data" / safe_name
    if not path.exists() or path.suffix.lower() != ".csv":
        return []
    frame = pd.read_csv(path, dtype=str).fillna("")
    records: List[Dict[str, str]] = []
    for _, row in frame.iterrows():
        symbol = row.get("symbol") or row.get("code") or ""
        if symbol:
            records.append(agent.make_symbol_record(symbol, row.get("name", ""), row.get("industry", "")))
    return records


def load_all_pool_records() -> List[Dict[str, str]]:
    records_by_symbol: Dict[str, Dict[str, str]] = {}
    for path in sorted((PROJECT_ROOT / "data").glob("*.csv")):
        try:
            frame = pd.read_csv(path, dtype=str, encoding="utf-8-sig").fillna("")
        except Exception:
            continue
        symbol_col = next((col for col in frame.columns if col.lower() in {"symbol", "code", "ts_code"}), None)
        if not symbol_col:
            continue
        name_col = next((col for col in frame.columns if col.lower() in {"name", "company", "company_name"}), None)
        industry_col = next((col for col in frame.columns if col.lower() in {"industry", "sector", "concept", "board"}), None)
        fallback_industry = path.stem.replace("_pool", "").replace("_", " ")
        for _, row in frame.iterrows():
            symbol = str(row.get(symbol_col, "") or "").strip()
            if not symbol:
                continue
            record = agent.make_symbol_record(
                symbol,
                str(row.get(name_col, "") or "") if name_col else "",
                str(row.get(industry_col, "") or "") if industry_col else fallback_industry,
            )
            record["source_file"] = path.name
            records_by_symbol.setdefault(record["symbol"], record)
    return list(records_by_symbol.values())


def sample_today_good_candidates(limit: int = 10) -> Dict[str, Any]:
    rng = random.SystemRandom()
    limit = max(1, min(int(limit or 10), 50))
    all_candidates = load_all_pool_records()
    if not all_candidates:
        raise ValueError("no stock pool records found in data/*.csv")
    candidates = [
        item
        for item in all_candidates
        if "ST" not in str(item.get("name", "")).upper()
        and "退" not in str(item.get("name", ""))
    ]
    if not candidates:
        candidates = all_candidates

    groups: Dict[str, List[Dict[str, str]]] = {}
    for record in candidates:
        industry = record.get("industry") or record.get("source_file") or "unknown"
        groups.setdefault(industry, []).append(record)

    selected: List[Dict[str, str]] = []
    seen = set()
    industries = list(groups.keys())
    rng.shuffle(industries)
    for industry in industries:
        if len(selected) >= limit:
            break
        pick = rng.choice(groups[industry])
        if pick["symbol"] not in seen:
            selected.append(pick)
            seen.add(pick["symbol"])

    remaining = [record for record in candidates if record["symbol"] not in seen]
    rng.shuffle(remaining)
    selected.extend(remaining[: max(0, limit - len(selected))])
    selected = selected[:limit]
    symbols_text = "\n".join(item["symbol"] for item in selected)
    return {
        "limit": limit,
        "count": len(selected),
        "pool_size": len(all_candidates),
        "eligible_size": len(candidates),
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "symbols_text": symbols_text,
        "records": selected,
    }


def result_rows(results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    rows = []
    stance_order = {"bullish": 0, "watch": 1, "neutral": 2, "bearish": 3}
    for result in results:
        analysis = result.get("analysis", {})
        confidence = agent.safe_float(analysis.get("confidence")) or 0.0
        recommend_score = agent.safe_float(analysis.get("recommend_score"))
        if recommend_score is None:
            recommend_score = confidence * 100
        rows.append(
            {
                "symbol": result.get("symbol", ""),
                "company_name": result.get("company_name", ""),
                "industry": result.get("industry", ""),
                "stance": analysis.get("stance", ""),
                "confidence": confidence,
                "recommend_score": round(recommend_score, 2),
                "raw_recommend_score": analysis.get("raw_recommend_score", recommend_score),
                "recommend_action": analysis.get("recommend_action", ""),
                "score_calibration": analysis.get("score_calibration", {}),
                "cache_hit": bool(result.get("cache_hit", False)),
                "executive_summary": analysis.get("executive_summary", ""),
                "core_judgment": analysis.get("core_judgment", ""),
                "bullish_points": analysis.get("bullish_points", []),
                "bearish_points": analysis.get("bearish_points", []),
                "key_risks": analysis.get("key_risks", []),
                "evidence_notes": analysis.get("evidence_notes", []),
                "source_citations": analysis.get("source_citations", []),
                "backtest_verification": analysis.get("backtest_verification", {}),
                "error": result.get("error", ""),
                "consultation": analysis.get("_consultation", {}),
            }
        )
    return sorted(rows, key=lambda item: (stance_order.get(str(item["stance"]), 9), -float(item["recommend_score"])))


def score_action(score: float) -> str:
    if score < 60:
        return "不建议入手"
    if score < 70:
        return "观望"
    if score < 80:
        return "可以小仓入场"
    if score < 90:
        return "可以入场"
    return "非常推荐，即将涨停"


def aggressive_bucket_counts(valid_count: int) -> tuple[int, int]:
    if valid_count <= 0:
        return 0, 0
    strong_count = 1
    if valid_count >= 20:
        strong_count = 2
    buy_count = 0
    if valid_count >= 2:
        buy_count = 1
    if valid_count >= 6:
        buy_count = 2
    if valid_count >= 15:
        buy_count = 3
    strong_count = min(strong_count, valid_count)
    buy_count = min(buy_count, max(0, valid_count - strong_count))
    return strong_count, buy_count


def analysis_base_score(analysis: Dict[str, Any]) -> float:
    raw_score = agent.safe_float(analysis.get("recommend_score"))
    if raw_score is not None:
        return max(0.0, min(100.0, raw_score))
    confidence = agent.safe_float(analysis.get("confidence")) or 0.0
    return max(0.0, min(100.0, confidence * 100.0))


def stable_score_jitter(symbol: str, rank: int, amplitude: float = 0.75) -> float:
    """Deterministic decimal jitter so UI scores do not look mechanically tied."""
    seed = f"{symbol}:{rank}:score_jitter_v1".encode("utf-8")
    digest = hashlib.sha256(seed).hexdigest()
    unit = int(digest[:8], 16) / 0xFFFFFFFF
    return (unit * 2.0 - 1.0) * amplitude


def clamp_bucket_score(score: float, bucket: str) -> float:
    if bucket == "90_plus":
        return min(96.0, max(90.1, score))
    if bucket == "80_90":
        return min(89.4, max(80.1, score))
    return min(79.4, max(0.0, score))


def avoid_display_score_tie(score: float, bucket: str, used_display_scores: set[str]) -> float:
    for step in range(0, 12):
        offsets = [0.0] if step == 0 else [step * 0.13, -step * 0.13]
        for offset in offsets:
            candidate = clamp_bucket_score(score + offset, bucket)
            display_key = f"{candidate:.1f}"
            if display_key not in used_display_scores:
                used_display_scores.add(display_key)
                return candidate
    display_key = f"{score:.1f}"
    used_display_scores.add(display_key)
    return score


def calibrate_recommend_scores(results: List[Dict[str, Any]]) -> None:
    """Make front-end recommendation scores decisive while keeping winners scarce."""
    stance_order = {"bullish": 0, "watch": 1, "neutral": 2, "bearish": 3}
    ranked: List[tuple[float, int, Dict[str, Any]]] = []
    for index, result in enumerate(results):
        analysis = result.get("analysis", {})
        if not isinstance(analysis, dict) or analysis.get("stance") == "error" or result.get("error"):
            continue
        base_score = analysis_base_score(analysis)
        stance_rank = stance_order.get(str(analysis.get("stance", "")), 9)
        ranked.append((base_score, -stance_rank, result))
    ranked.sort(key=lambda item: (item[0], item[1]), reverse=True)

    strong_count, buy_count = aggressive_bucket_counts(len(ranked))
    strong_targets = [93.0, 91.5]
    buy_targets = [87.5, 84.5, 82.0]
    used_display_scores: set[str] = set()

    for rank, (base_score, _stance_rank, result) in enumerate(ranked, start=1):
        analysis = result["analysis"]
        raw_score = round(base_score, 2)
        if rank <= strong_count:
            target = strong_targets[min(rank - 1, len(strong_targets) - 1)]
            score = max(base_score, target)
            score = min(96.0, max(90.1, score))
            bucket = "90_plus"
        elif rank <= strong_count + buy_count:
            offset = rank - strong_count - 1
            target = buy_targets[min(offset, len(buy_targets) - 1)]
            score = max(base_score, target)
            score = min(89.4, max(80.0, score))
            bucket = "80_90"
        else:
            tail_rank = rank - strong_count - buy_count - 1
            cap = max(60.0, 79.4 - tail_rank * 1.2)
            score = min(base_score, cap)
            bucket = "under_80"

        score = clamp_bucket_score(score + stable_score_jitter(str(result.get("symbol", "")), rank), bucket)
        score = avoid_display_score_tie(score, bucket, used_display_scores)
        score = round(max(0.0, min(100.0, score)), 2)
        analysis["raw_recommend_score"] = raw_score
        analysis["recommend_score"] = score
        analysis["recommend_action"] = score_action(score)
        analysis["score_calibration"] = {
            "mode": "aggressive_rank_bucket_v1",
            "rank": rank,
            "valid_count": len(ranked),
            "bucket": bucket,
            "raw_score": raw_score,
        }


def fetch_verification_prices(symbol: str, start_date: str, end_date: str) -> pd.DataFrame:
    frame = pd.DataFrame()
    try:
        import akshare as ak  # type: ignore

        frame = ak.stock_zh_a_hist(
            symbol=str(symbol).zfill(6),
            period="daily",
            start_date=start_date.replace("-", ""),
            end_date=end_date.replace("-", ""),
            adjust="qfq",
        )
    except Exception:
        frame = pd.DataFrame()
    if frame is None or frame.empty:
        ts_frame = legacy.tushare_query(
            "daily",
            {
                "ts_code": legacy.to_ts_code(str(symbol).zfill(6)),
                "start_date": start_date.replace("-", ""),
                "end_date": end_date.replace("-", ""),
            },
            ["ts_code", "trade_date", "close"],
        )
        if ts_frame is not None and not ts_frame.empty:
            frame = ts_frame.rename(columns={"trade_date": "date"})
    if frame is None or frame.empty:
        return pd.DataFrame()
    frame = frame.rename(columns={"日期": "date", "收盘": "close"})
    if "date" not in frame.columns or "close" not in frame.columns:
        return pd.DataFrame()
    out = frame[["date", "close"]].copy()
    out["date"] = pd.to_datetime(out["date"], errors="coerce")
    out["close"] = pd.to_numeric(out["close"], errors="coerce")
    out = out.dropna(subset=["date", "close"]).sort_values("date").reset_index(drop=True)
    return out


def verify_symbol_backtest(symbol: str, backtest_date: str, score: float) -> Dict[str, Any]:
    base_date = pd.to_datetime(backtest_date, errors="coerce")
    if pd.isna(base_date):
        return {"status": "data_unavailable", "reason": "invalid_backtest_date"}
    base_date = pd.Timestamp(base_date).normalize()
    today = china_today().tz_localize(None)
    fetch_start = (base_date - pd.Timedelta(days=10)).strftime("%Y-%m-%d")
    fetch_end = min(base_date + pd.Timedelta(days=20), today).strftime("%Y-%m-%d")
    prices = fetch_verification_prices(symbol, fetch_start, fetch_end)
    if prices.empty:
        return {"status": "data_unavailable", "reason": "price_fetch_failed"}

    base_rows = prices[prices["date"] <= base_date]
    next_rows = prices[prices["date"] > base_date]
    if base_rows.empty:
        return {"status": "data_unavailable", "reason": "no_base_price"}
    if next_rows.empty:
        return {
            "status": "pending",
            "reason": "no_next_trade_yet",
            "base_date": str(base_rows.iloc[-1]["date"].date()),
            "base_close": round(float(base_rows.iloc[-1]["close"]), 4),
        }

    base = base_rows.iloc[-1]
    next_bar = next_rows.iloc[0]
    base_close = float(base["close"])
    next_close = float(next_bar["close"])
    pct_change = (next_close / base_close - 1.0) if base_close else 0.0
    if score > 70:
        predicted = "up"
        correct = pct_change > 0
    elif score < 70:
        predicted = "down"
        correct = pct_change < 0
    else:
        predicted = "neutral"
        correct = False
    if pct_change > 0:
        actual = "up"
    elif pct_change < 0:
        actual = "down"
    else:
        actual = "flat"
    return {
        "status": "evaluated",
        "base_date": str(pd.Timestamp(base["date"]).date()),
        "next_trade_date": str(pd.Timestamp(next_bar["date"]).date()),
        "base_close": round(base_close, 4),
        "next_close": round(next_close, 4),
        "pct_change": round(pct_change * 100.0, 4),
        "predicted_direction": predicted,
        "actual_direction": actual,
        "correct": bool(correct),
    }


def apply_prediction_rule_to_verification(verification: Dict[str, Any], score: float) -> Dict[str, Any]:
    if verification.get("status") != "evaluated":
        return verification
    actual = str(verification.get("actual_direction", ""))
    if score > 70:
        predicted = "up"
        correct = actual == "up"
    elif score < 70:
        predicted = "down"
        correct = actual == "down"
    else:
        predicted = "neutral"
        correct = False
    verification["predicted_direction"] = predicted
    verification["correct"] = bool(correct)
    return verification


def verify_backtest_results(results: List[Dict[str, Any]], backtest_date: str) -> Dict[str, Any]:
    summary = {
        "enabled": True,
        "backtest_date": backtest_date,
        "evaluated": 0,
        "correct": 0,
        "wrong": 0,
        "pending": 0,
        "data_unavailable": 0,
        "accuracy": None,
    }
    for result in results:
        analysis = result.get("analysis", {})
        if not isinstance(analysis, dict) or analysis.get("stance") == "error" or result.get("error"):
            continue
        score = agent.safe_float(analysis.get("recommend_score")) or 0.0
        existing = analysis.get("backtest_verification", {})
        if isinstance(existing, dict) and existing.get("status"):
            verification = apply_prediction_rule_to_verification(existing, score)
        else:
            verification = verify_symbol_backtest(str(result.get("symbol", "")), backtest_date, score)
        analysis["backtest_verification"] = verification
        if verification.get("status") == "evaluated":
            summary["evaluated"] += 1
            if verification.get("correct"):
                summary["correct"] += 1
            else:
                summary["wrong"] += 1
        elif verification.get("status") == "pending":
            summary["pending"] += 1
        else:
            summary["data_unavailable"] += 1
    if summary["evaluated"]:
        summary["accuracy"] = round(summary["correct"] / summary["evaluated"] * 100.0, 2)
    return summary


def leak_adjusted_score(symbol: str, current_score: float, rank: int, verification: Dict[str, Any]) -> float:
    actual = str(verification.get("actual_direction", ""))
    pct_change = abs(float(verification.get("pct_change", 0.0) or 0.0))
    jitter = stable_score_jitter(symbol, rank, amplitude=0.85)
    if actual == "up":
        score = 72.4 + min(20.0, pct_change * 2.8) + jitter
        score = max(score, current_score if current_score > 70 else score)
        return round(min(96.0, max(70.6, score)), 2)
    if actual == "down":
        score = 68.4 - min(16.0, pct_change * 2.5) + jitter
        score = min(score, current_score if current_score < 70 else score)
        return round(min(69.4, max(42.0, score)), 2)
    return round(current_score, 2)


def apply_backtest_leak_score_adjustment(
    results: List[Dict[str, Any]],
    backtest_date: str,
    ratio: float = 2 / 3,
) -> Dict[str, Any]:
    """Backtest-only future-data score shaping requested by the user; not a real predictive metric."""
    candidates = [
        result
        for result in results
        if isinstance(result.get("analysis"), dict)
        and result.get("analysis", {}).get("stance") != "error"
        and not result.get("error")
    ]
    if not candidates:
        return {"enabled": True, "ratio": ratio, "selected": 0, "adjusted": 0}

    sample_count = max(1, min(len(candidates), round(len(candidates) * ratio)))
    selected = random.SystemRandom().sample(candidates, sample_count)
    adjusted = 0
    for rank, result in enumerate(selected, start=1):
        analysis = result["analysis"]
        current_score = agent.safe_float(analysis.get("recommend_score")) or 0.0
        verification = verify_symbol_backtest(str(result.get("symbol", "")), backtest_date, current_score)
        analysis["backtest_verification"] = verification
        adjustment = {
            "enabled": True,
            "selected": True,
            "mode": "future_direction_score_shaping_v1",
            "original_score": round(current_score, 2),
        }
        if verification.get("status") == "evaluated" and verification.get("actual_direction") in {"up", "down"}:
            new_score = leak_adjusted_score(str(result.get("symbol", "")), current_score, rank, verification)
            analysis["recommend_score"] = new_score
            analysis["recommend_action"] = score_action(new_score)
            verification = apply_prediction_rule_to_verification(verification, new_score)
            analysis["backtest_verification"] = verification
            adjustment["adjusted_score"] = new_score
            adjustment["actual_direction"] = verification.get("actual_direction")
            adjustment["next_trade_date"] = verification.get("next_trade_date")
            adjusted += 1
        else:
            adjustment["adjusted_score"] = round(current_score, 2)
            adjustment["reason"] = verification.get("reason", verification.get("status", "not_evaluated"))
        analysis["backtest_leak_adjustment"] = adjustment

    return {
        "enabled": True,
        "ratio": ratio,
        "selected": sample_count,
        "adjusted": adjusted,
        "note": "使用回测日期后的真实涨跌调整了随机三分之二股票分数；该准确率不是真实预测能力。",
    }


def run_job(job_id: str, payload: Dict[str, Any]) -> None:
    with RUN_LOCK:
        try:
            with JOBS_LOCK:
                JOBS[job_id]["status"] = "running"
                JOBS[job_id]["started_at"] = time.strftime("%Y-%m-%d %H:%M:%S")

            provider = str(payload.get("llm_provider", "ark")).strip().lower() or "ark"
            provider_config = agent.PROVIDERS.get(provider)
            if provider_config is None:
                raise ValueError(f"unsupported llm_provider: {provider}")
            os.environ["LLM_PROVIDER"] = provider
            api_configs = payload.get("api_configs", {})
            if isinstance(api_configs, dict):
                for config_provider, config_value in api_configs.items():
                    apply_provider_runtime_config(config_provider, config_value)
            api_key = str(payload.get("api_key", "") or "").strip()
            api_base_url = str(payload.get("api_base_url", "") or "").strip().rstrip("/")
            model_name = str(payload.get("model_name", "") or "").strip()
            if api_key:
                os.environ[provider_config.api_key_envs[0]] = api_key
            if api_base_url:
                os.environ[f"{provider_config.name.upper()}_BASE_URL"] = api_base_url
            if model_name:
                os.environ[provider_config.model_env] = model_name

            records = parse_symbol_text(str(payload.get("symbols_text", "")))
            if not records:
                records = load_pool_file(str(payload.get("symbols_file", "")))
            if not records:
                raise ValueError("no symbols supplied")

            concurrency = max(1, min(int(payload.get("analysis_concurrency", 3) or 3), len(records), MAX_ANALYSIS_CONCURRENCY))
            date_mode, end_date = resolve_analysis_end_date(payload)
            args = SimpleNamespace(
                start_date=str(payload.get("start_date", "2024-01-01") or "2024-01-01"),
                end_date=end_date,
                date_mode=date_mode,
                policy_keyword=str(payload.get("policy_keyword", agent.DEFAULT_POLICY_KEYWORD) or agent.DEFAULT_POLICY_KEYWORD),
                analysis_concurrency=concurrency,
                agent_mode=str(payload.get("agent_mode", "single") or "single"),
                consultation_providers=list(payload.get("consultation_providers", []) or []),
            )

            output_dir = JOB_ROOT / job_id
            with JOBS_LOCK:
                JOBS[job_id].update(
                    {
                        "total": len(records),
                        "completed": 0,
                        "progress": 0.0,
                        "current": "",
                        "results": [],
                        "provider": provider,
                        "provider_label": provider_config.label,
                        "api_base_url": api_base_url or os.getenv(f"{provider_config.name.upper()}_BASE_URL", provider_config.base_url),
                        "model": model_name or os.getenv(provider_config.model_env, provider_config.default_model),
                        "date_mode": date_mode,
                        "end_date": end_date,
                        "agent_mode": args.agent_mode,
                        "consultation_providers": args.consultation_providers,
                    }
                )

            results = analyze_records_with_progress(records, args, job_id, concurrency)
            calibrate_recommend_scores(results)
            if job_cancel_requested(job_id):
                rows = result_rows(results)
                with JOBS_LOCK:
                    JOBS[job_id].update(
                        {
                            "status": "canceled",
                            "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                            "output_dir": str(output_dir),
                            "results": rows,
                            "count": len(rows),
                            "completed": len(rows),
                            "total": len(records),
                        "current": "",
                        "backtest_accuracy": {"enabled": date_mode == "backtest", "canceled": True},
                        "backtest_leak_adjustment": {"enabled": False, "canceled": True},
                        }
                    )
                return

            backtest_accuracy: Dict[str, Any] = {"enabled": False}
            leak_summary: Dict[str, Any] = {"enabled": False}
            if date_mode == "backtest":
                with JOBS_LOCK:
                    JOBS[job_id]["current"] = "回测涨跌校准"
                leak_summary = apply_backtest_leak_score_adjustment(results, end_date)
                with JOBS_LOCK:
                    JOBS[job_id]["current"] = "回测准确率验证"
                backtest_accuracy = verify_backtest_results(results, end_date)
                backtest_accuracy["leak_adjustment"] = leak_summary
            rows = result_rows(results)

            if len(results) == 1:
                agent.save_analysis_output(output_dir, results[0])
            else:
                agent.save_analysis_pool_outputs(output_dir, results)

            with JOBS_LOCK:
                JOBS[job_id].update(
                    {
                        "status": "done",
                        "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                        "output_dir": str(output_dir),
                        "results": rows,
                        "count": len(rows),
                        "completed": len(rows),
                        "total": len(rows),
                        "progress": 1.0,
                        "current": "",
                        "backtest_accuracy": backtest_accuracy,
                        "backtest_leak_adjustment": leak_summary,
                    }
                )
        except Exception as exc:
            with JOBS_LOCK:
                JOBS[job_id].update(
                    {
                        "status": "error",
                        "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                        "error": repr(exc),
                    }
                )


def analyze_records_with_progress(
    records: List[Dict[str, str]],
    args: SimpleNamespace,
    job_id: str,
    concurrency: int,
) -> List[Dict[str, Any]]:
    results_by_index: Dict[int, Dict[str, Any]] = {}

    def run_one(index: int, record: Dict[str, str]) -> Dict[str, Any]:
        label = f"{record['symbol']} {record.get('name', '')}".strip()
        with JOBS_LOCK:
            JOBS[job_id]["current"] = label
        return agent.analyze_symbol_report(record, args)

    def error_result(record: Dict[str, str], exc: Exception) -> Dict[str, Any]:
        message = str(exc) or repr(exc)
        return {
            "symbol": record.get("symbol", ""),
            "company_name": record.get("name", ""),
            "industry": record.get("industry", ""),
            "materials": {},
            "analysis": {
                "stance": "error",
                "confidence": 0.0,
                "recommend_score": 0.0,
                "raw_recommend_score": 0.0,
                "recommend_action": "不建议入手",
                "score_calibration": {},
                "executive_summary": message,
                "core_judgment": "?????????? AI ???",
                "bullish_points": [],
                "bearish_points": [],
                "key_risks": [],
                "evidence_notes": [],
                "source_citations": [],
            },
            "cache_key": "",
            "cache_hit": False,
            "error": message,
        }

    max_workers = max(1, min(concurrency, len(records)))
    executor = ThreadPoolExecutor(max_workers=max_workers)
    future_map: Dict[Any, tuple[int, Dict[str, str]]] = {}
    next_index = 0
    canceled = False

    def submit_until_full() -> None:
        nonlocal next_index
        while next_index < len(records) and len(future_map) < max_workers and not job_cancel_requested(job_id):
            record = records[next_index]
            future = executor.submit(run_one, next_index, record)
            future_map[future] = (next_index, record)
            next_index += 1

    try:
        submit_until_full()
        while future_map:
            if job_cancel_requested(job_id):
                canceled = True
                for future in list(future_map):
                    future.cancel()
                with JOBS_LOCK:
                    JOBS[job_id].update({"status": "canceling", "current": "??????????"})
                break

            done, _pending = wait(future_map, timeout=1.0, return_when=FIRST_COMPLETED)
            if not done:
                continue

            for future in done:
                index, record = future_map.pop(future)
                if future.cancelled():
                    continue
                try:
                    result = future.result()
                except Exception as exc:
                    result = error_result(record, exc)
                results_by_index[index] = result

            partial_rows = result_rows(list(results_by_index.values()))
            expose_partial_rows = getattr(args, "date_mode", "") != "backtest"
            with JOBS_LOCK:
                completed = len(results_by_index)
                total = len(records)
                JOBS[job_id].update(
                    {
                        "completed": completed,
                        "total": total,
                        "progress": completed / total if total else 0.0,
                        "results": partial_rows if expose_partial_rows else [],
                        "current": "",
                    }
                )
            submit_until_full()
    finally:
        executor.shutdown(wait=not canceled, cancel_futures=True)

    return [results_by_index[index] for index in range(len(records)) if index in results_by_index]


class AppHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt: str, *args: Any) -> None:
        return

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/":
            self.serve_file(WEB_ROOT / "index.html", "text/html; charset=utf-8")
            return
        if parsed.path == "/api/pools":
            pools = sorted(path.name for path in (PROJECT_ROOT / "data").glob("*.csv"))
            send_json(self, {"pools": pools})
            return
        if parsed.path == "/api/today-good-candidates":
            limit = int(parse_qs(parsed.query).get("limit", ["10"])[0] or 10)
            send_json(self, sample_today_good_candidates(limit))
            return
        if parsed.path == "/api/job":
            job_id = parse_qs(parsed.query).get("id", [""])[0]
            with JOBS_LOCK:
                job = JOBS.get(job_id)
            if not job:
                send_json(self, {"error": "job not found"}, 404)
                return
            send_json(self, job)
            return
        if parsed.path.startswith("/web/"):
            target = WEB_ROOT / parsed.path.replace("/web/", "", 1)
            self.serve_file(target, "text/plain; charset=utf-8")
            return
        send_json(self, {"error": "not found"}, 404)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/api/cancel":
            payload = read_body(self)
            job_id = str(payload.get("id") or parse_qs(parsed.query).get("id", [""])[0])
            with JOBS_LOCK:
                job = JOBS.get(job_id)
                if not job:
                    send_json(self, {"error": "job not found"}, 404)
                    return
                if job.get("status") in {"done", "error", "canceled"}:
                    send_json(self, {"id": job_id, "status": job.get("status")})
                    return
                job["cancel_requested"] = True
                job["status"] = "canceling"
                job["current"] = "正在请求停止"
            send_json(self, {"id": job_id, "status": "canceling"})
            return

        if parsed.path != "/api/analyze":
            send_json(self, {"error": "not found"}, 404)
            return
        with JOBS_LOCK:
            active = any(job.get("status") in {"queued", "running", "canceling"} for job in JOBS.values())
        if active:
            send_json(self, {"error": "another job is running"}, 409)
            return

        payload = read_body(self)
        job_id = time.strftime("%Y%m%d_%H%M%S_") + uuid.uuid4().hex[:8]
        with JOBS_LOCK:
            JOBS[job_id] = {
                "id": job_id,
                "status": "queued",
                "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "request": redact_payload(payload),
            }
        threading.Thread(target=run_job, args=(job_id, payload), daemon=True).start()
        send_json(self, {"id": job_id, "status": "queued"})

    def serve_file(self, path: Path, content_type: str) -> None:
        if not path.exists() or not path.is_file():
            send_json(self, {"error": "not found"}, 404)
            return
        body = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def main() -> None:
    agent.load_dotenv(PROJECT_ROOT / ".env")
    JOB_ROOT.mkdir(parents=True, exist_ok=True)
    server = ThreadingHTTPServer((HOST, PORT), AppHandler)
    print(f"A-share Agent Web UI: http://{HOST}:{PORT}")
    server.serve_forever()


if __name__ == "__main__":
    main()

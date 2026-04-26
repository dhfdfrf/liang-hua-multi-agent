from __future__ import annotations

import hashlib
import json
from argparse import Namespace
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List

import pandas as pd

from .config import AIAPIUnavailableError, PROVIDERS, REPORT_ANALYSIS_CACHE_VERSION, Provider
from .llm_gateway import call_llm, current_model_name, ensure_api_key, get_active_provider, get_provider, get_provider_api_key
from .materials import build_analysis_materials
from .storage import get_report_analysis_cache_dir, load_json_cache, save_json_cache
from .utils import extract_json

REPORT_CORE_KEYS = {
    "stance",
    "confidence",
    "recommend_score",
    "executive_summary",
    "core_judgment",
}

REPORT_ARRAY_KEYS = {
    "bullish_points",
    "bearish_points",
    "order_signals",
    "expansion_signals",
    "customer_signals",
    "pricing_signals",
    "demand_signals",
    "major_events",
    "key_risks",
    "monitoring_points",
    "evidence_notes",
    "source_citations",
}

REPORT_TEXT_KEYS = {"management_view"}
REPORT_REQUIRED_KEYS = REPORT_CORE_KEYS | REPORT_ARRAY_KEYS | REPORT_TEXT_KEYS
REPORT_STANCES = {"bullish", "neutral", "bearish", "watch"}


def recommend_action(score: float) -> str:
    if score < 60:
        return "不建议入手"
    if score < 70:
        return "观望"
    if score < 80:
        return "可以小仓入场"
    if score < 90:
        return "可以入场"
    return "非常推荐，即将涨停"


def fallback_recommend_score(stance: str, confidence: float) -> float:
    confidence = max(0.0, min(1.0, confidence))
    if stance == "bullish":
        score = 65.0 + confidence * 35.0
    elif stance == "watch":
        score = 55.0 + confidence * 15.0
    elif stance == "neutral":
        score = 45.0 + confidence * 15.0
    elif stance == "bearish":
        score = 55.0 - confidence * 35.0
    else:
        score = confidence * 100.0
    return round(max(0.0, min(100.0, score)), 2)


def report_recommend_score(report: Dict[str, Any]) -> float:
    try:
        score = float(report.get("recommend_score", ""))
    except Exception:
        score = fallback_recommend_score(
            str(report.get("stance", "watch") or "watch"),
            float(report.get("confidence", 0.0) or 0.0),
        )
    if not pd.notna(score):
        score = fallback_recommend_score(
            str(report.get("stance", "watch") or "watch"),
            float(report.get("confidence", 0.0) or 0.0),
        )
    return max(0.0, min(100.0, score))


def stance_from_score(score: float) -> str:
    if score >= 70:
        return "bullish"
    if score >= 60:
        return "watch"
    return "bearish"


def merge_source_citations_from_reports(reports: List[Dict[str, Any]], limit: int = 10) -> List[Dict[str, Any]]:
    citations: List[Dict[str, Any]] = []
    seen = set()
    for report in reports:
        provider_name = str(report.get("_provider", "") or "")
        for citation in report.get("source_citations", [])[:4]:
            if not isinstance(citation, dict):
                continue
            item = dict(citation)
            key = item.get("url") or f"{provider_name}:{item.get('title', '')}:{item.get('pub_time', '')}"
            if key in seen:
                continue
            seen.add(key)
            item["agent"] = provider_name
            citations.append(item)
            if len(citations) >= limit:
                return citations
    return citations


def apply_consultation_average_score(result: Dict[str, Any], reports: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not reports:
        return normalize_report_analysis(result)
    normalized = normalize_report_analysis(result)
    scores = [report_recommend_score(report) for report in reports]
    confidences = []
    for report in reports:
        try:
            confidences.append(max(0.0, min(1.0, float(report.get("confidence", 0.0) or 0.0))))
        except Exception:
            pass
    avg_score = round(sum(scores) / len(scores), 2)
    avg_conf = round(sum(confidences) / len(confidences), 4) if confidences else normalized.get("confidence", 0.0)
    normalized["recommend_score"] = avg_score
    normalized["recommend_action"] = recommend_action(avg_score)
    normalized["confidence"] = avg_conf
    normalized["stance"] = stance_from_score(avg_score)
    normalized.setdefault("evidence_notes", [])
    normalized["evidence_notes"].append(
        f"多Agent最终推荐分数采用参与模型的简单平均值: {avg_score:.2f}。"
    )
    if not normalized.get("source_citations"):
        normalized["source_citations"] = merge_source_citations_from_reports(reports)
    return normalize_report_analysis(normalized)


def report_schema_keys() -> str:
    return ", ".join(sorted(REPORT_REQUIRED_KEYS))


def find_report_candidate(value: Any) -> Dict[str, Any]:
    if not isinstance(value, dict):
        return {}
    if REPORT_CORE_KEYS.intersection(value.keys()):
        return value
    for key in ("analysis", "report_analysis", "result", "data", "output"):
        nested = value.get(key)
        if isinstance(nested, dict):
            found = find_report_candidate(nested)
            if found:
                return found
    raw_text = value.get("raw_text")
    if isinstance(raw_text, str) and raw_text.strip():
        parsed = extract_json(raw_text)
        if parsed:
            return find_report_candidate(parsed) or parsed
    return value


def normalize_report_analysis(result: Dict[str, Any]) -> Dict[str, Any]:
    normalized = dict(find_report_candidate(result))
    stance = str(normalized.get("stance", "watch") or "watch").strip().lower()
    normalized["stance"] = stance if stance in REPORT_STANCES else "watch"
    try:
        confidence = float(normalized.get("confidence", 0.0) or 0.0)
    except Exception:
        confidence = 0.0
    normalized["confidence"] = max(0.0, min(1.0, confidence))
    try:
        recommend_score = float(normalized.get("recommend_score", ""))
    except Exception:
        recommend_score = fallback_recommend_score(normalized["stance"], normalized["confidence"])
    if not pd.notna(recommend_score):
        recommend_score = fallback_recommend_score(normalized["stance"], normalized["confidence"])
    normalized["recommend_score"] = round(max(0.0, min(100.0, recommend_score)), 2)
    normalized["recommend_action"] = recommend_action(normalized["recommend_score"])
    normalized["executive_summary"] = str(normalized.get("executive_summary", "") or "")
    normalized["core_judgment"] = str(normalized.get("core_judgment", "") or normalized["executive_summary"])
    for key in REPORT_TEXT_KEYS:
        normalized[key] = str(normalized.get(key, "") or "")
    for key in REPORT_ARRAY_KEYS:
        value = normalized.get(key, [])
        if value is None:
            normalized[key] = []
        elif isinstance(value, list):
            normalized[key] = value
        else:
            normalized[key] = [str(value)]
    return normalized


def missing_core_keys(result: Dict[str, Any]) -> List[str]:
    candidate = find_report_candidate(result)
    missing = []
    for key in REPORT_CORE_KEYS:
        if key not in candidate:
            missing.append(key)
            continue
        value = candidate.get(key)
        if value is None or (isinstance(value, str) and not value.strip()):
            missing.append(key)
    return sorted(missing)


def incomplete_report_analysis(materials: Dict[str, Any], bad_result: Dict[str, Any], missing: List[str]) -> Dict[str, Any]:
    raw_text = str(bad_result.get("raw_text", "") or "")
    summary = raw_text[:600] if raw_text else "模型已响应，但返回结构不符合分析协议，未形成有效推荐。"
    return normalize_report_analysis(
        {
            "stance": "watch",
            "confidence": 0.0,
            "recommend_score": 0.0,
            "recommend_action": "不建议入手",
            "executive_summary": summary,
            "core_judgment": "模型返回格式不完整，本次不生成买入建议。",
            "bullish_points": [],
            "bearish_points": [],
            "order_signals": [],
            "expansion_signals": [],
            "customer_signals": [],
            "pricing_signals": [],
            "demand_signals": [],
            "management_view": "",
            "major_events": [],
            "key_risks": [f"模型返回缺少字段: {', '.join(missing)}"],
            "monitoring_points": [],
            "evidence_notes": [],
            "source_citations": [],
            "_raw_incomplete_result": bad_result,
            "_symbol": materials.get("symbol", ""),
        }
    )


def repair_report_analysis(
    materials: Dict[str, Any],
    bad_result: Dict[str, Any],
    missing: List[str],
    provider: Provider | None = None,
) -> Dict[str, Any]:
    provider = provider or get_active_provider()
    repair_prompt = (
        "You are a JSON repair adapter. Convert the supplied model output into strict JSON. "
        "All natural-language values must be written in Simplified Chinese. "
        f"The JSON must contain exactly these business keys: {report_schema_keys()}. "
        "Do not add markdown or explanations. "
        "If the original output lacks a field, infer conservatively from the original output and context; "
        "if inference is impossible use stance='watch', confidence=0.0, recommend_score=0, and empty arrays. "
        "source_citations must be an array of objects with title, source, pub_time, url, reason."
    )
    repair_payload = {
        "symbol": materials.get("symbol", ""),
        "company_name": materials.get("company_name", ""),
        "industry": materials.get("industry", ""),
        "price_context": materials.get("price_context", {}),
        "strategy_snapshot": materials.get("strategy_snapshot", {}),
        "material_source_links": materials.get("material_source_links", []),
        "missing_fields": missing,
        "bad_result": bad_result,
    }
    repaired = call_llm(provider, repair_prompt, repair_payload)
    if not repaired:
        return {}
    if missing_core_keys(repaired):
        return {}
    return normalize_report_analysis(repaired)


def analyze_report(materials: Dict[str, Any], provider: Provider | None = None) -> Dict[str, Any]:
    provider = provider or get_active_provider()
    ensure_api_key(provider)
    system_prompt = (
        "You are an A-share buy-side research analyst. "
        "You must write all natural-language output in Simplified Chinese. "
        "Do not output English unless it is an unavoidable company/product proper noun. "
        "Analyze all supplied materials end-to-end. "
        "Do not reduce the task to fixed rule slots only; use the full context and make a judgment. "
        "Use strategy_snapshot as a deterministic risk/trend reference, but make your own final research judgment. "
        "Return strict JSON with these keys exactly: "
        "stance, confidence, recommend_score, recommend_action, executive_summary, core_judgment, bullish_points, bearish_points, "
        "order_signals, expansion_signals, customer_signals, pricing_signals, demand_signals, "
        "management_view, major_events, key_risks, monitoring_points, evidence_notes, source_citations. "
        "Use arrays for the *_points, *_signals, major_events, key_risks, monitoring_points, evidence_notes fields. "
        "stance must be one of bullish, neutral, bearish, watch. "
        "confidence must be a number between 0 and 1. "
        "recommend_score must be 0-100 and must follow this UI rule: <60=不建议入手, 60-70=观望, 70-80=可以小仓入场, "
        "80-90=可以入场, 90-100=非常推荐，即将涨停. "
        "Only assign 90+ when the evidence suggests unusually strong near-term upside momentum and event catalyst. "
        "Use a wider score distribution; do not cluster all normal candidates around 60-75. "
        "If the evidence is strong, be willing to use 80-95; if the evidence is weak, keep it below 70. "
        "source_citations must be an array of cited materials actually used in your judgment; each item must contain "
        "title, source, pub_time, url, reason. Prefer URLs from material_source_links and do not invent URLs. "
        "For executive_summary and core_judgment, use clear Chinese sentences suitable for a Chinese retail investor UI. "
        "No markdown, no code fences."
    )
    payload = {
        "symbol": materials["symbol"],
        "company_name": materials.get("company_name", ""),
        "industry": materials.get("industry", ""),
        "as_of_date": materials.get("as_of_date", ""),
        "price_context": materials.get("price_context", {}),
        "fundamental_snapshot": materials.get("fundamental_snapshot", {}),
        "moneyflow_snapshot": materials.get("moneyflow_snapshot", {}),
        "a_share_risk_snapshot": materials.get("a_share_risk_snapshot", {}),
        "strategy_snapshot": materials.get("strategy_snapshot", {}),
        "material_sources": materials.get("material_sources", {}),
        "material_source_links": materials.get("material_source_links", []),
        "material_coverage": materials.get("material_coverage", {}),
        "announcement_articles": materials.get("announcement_articles", []),
        "irm_qa_articles": materials.get("irm_qa_articles", []),
        "news_articles": materials.get("news_articles", []),
        "policy_articles": materials.get("policy_articles", []),
        "policy_texts": materials.get("policy_texts", []),
    }
    result = call_llm(provider, system_prompt, payload)
    if not result:
        raise AIAPIUnavailableError(f"AI API失效: {provider.name} report_analysis 模块调用失败")
    raw_result = result
    missing = missing_core_keys(raw_result)
    result = normalize_report_analysis(raw_result)
    if missing:
        repaired = repair_report_analysis(materials, raw_result, missing, provider)
        if repaired:
            repaired_missing = missing_core_keys(repaired)
            result = repaired
            missing = repaired_missing
    if missing:
        result = incomplete_report_analysis(materials, result, missing)
    result["_provider"] = provider.name
    result["_model"] = current_model_name(provider)
    return result


def consultation_provider_names(args: Namespace) -> List[str]:
    raw = getattr(args, "consultation_providers", []) or []
    if isinstance(raw, str):
        raw = [part.strip() for part in raw.split(",") if part.strip()]
    names = []
    for name in raw:
        normalized = str(name or "").strip().lower()
        if normalized in PROVIDERS and normalized not in names:
            names.append(normalized)
    return names


def fallback_consultation_result(materials: Dict[str, Any], reports: List[Dict[str, Any]]) -> Dict[str, Any]:
    avg_score = sum(report_recommend_score(r) for r in reports) / max(1, len(reports))
    avg_conf = sum(float(r.get("confidence", 0.0) or 0.0) for r in reports) / max(1, len(reports))
    score = round(max(0.0, min(100.0, avg_score)), 2)
    stance = stance_from_score(score)

    bullish = []
    bearish = []
    risks = []
    evidence = []
    source_citations = []
    for report in reports:
        provider_name = report.get("_provider", "")
        bullish.extend([f"{provider_name}: {item}" for item in report.get("bullish_points", [])[:2]])
        bearish.extend([f"{provider_name}: {item}" for item in report.get("bearish_points", [])[:2]])
        risks.extend([f"{provider_name}: {item}" for item in report.get("key_risks", [])[:2]])
        if report.get("core_judgment"):
            evidence.append(f"{provider_name}: {report.get('core_judgment')}")
        for citation in report.get("source_citations", [])[:3]:
            if isinstance(citation, dict):
                item = dict(citation)
                item["agent"] = provider_name
                source_citations.append(item)

    return normalize_report_analysis(
        {
            "stance": stance,
            "confidence": max(0.0, min(1.0, avg_conf)),
            "recommend_score": score,
            "recommend_action": recommend_action(score),
            "executive_summary": f"多Agent会诊完成，共有 {len(reports)} 个模型给出有效意见。综合结论为 {stance}，需结合盘中成交和风险承受能力执行。",
            "core_judgment": "多模型意见已做平均合成；若模型间分歧较大，应降低仓位或等待更清晰信号。",
            "bullish_points": bullish[:6],
            "bearish_points": bearish[:6],
            "order_signals": [],
            "expansion_signals": [],
            "customer_signals": [],
            "pricing_signals": [],
            "demand_signals": [],
            "management_view": "",
            "major_events": [],
            "key_risks": risks[:6],
            "monitoring_points": [],
            "evidence_notes": evidence[:6],
            "source_citations": source_citations[:10],
            "_consultation_fallback": True,
            "_symbol": materials.get("symbol", ""),
        }
    )


def synthesize_consultation_report(
    materials: Dict[str, Any],
    reports: List[Dict[str, Any]],
    judge_provider: Provider,
) -> Dict[str, Any]:
    if not get_provider_api_key(judge_provider):
        return fallback_consultation_result(materials, reports)
    prompt = (
        "你是A股多Agent投研会诊的主控分析师。"
        "请综合多个模型的分析结果，输出一个最终结论。"
        "所有自然语言必须使用简体中文。"
        f"必须返回严格JSON，字段为: {report_schema_keys()}。"
        "stance只能是 bullish, watch, neutral, bearish 之一；confidence为0到1。"
        "recommend_score必须是0-100，并严格对应：<60不建议入手，60-70观望，70-80可以小仓入场，80-90可以入场，90-100非常推荐，即将涨停。"
        "source_citations必须保留可核验出处，格式为包含title, source, pub_time, url, reason的对象数组。"
        "不要输出markdown。"
    )
    payload = {
        "symbol": materials.get("symbol", ""),
        "company_name": materials.get("company_name", ""),
        "industry": materials.get("industry", ""),
        "price_context": materials.get("price_context", {}),
        "strategy_snapshot": materials.get("strategy_snapshot", {}),
        "agent_reports": reports,
    }
    try:
        result = call_llm(judge_provider, prompt, payload)
        if not result or missing_core_keys(result):
            return fallback_consultation_result(materials, reports)
        return normalize_report_analysis(result)
    except Exception:
        return fallback_consultation_result(materials, reports)


def analyze_report_consultation(materials: Dict[str, Any], provider_names: List[str], judge_provider_name: str) -> Dict[str, Any]:
    providers = [get_provider(name) for name in provider_names if name in PROVIDERS]
    available = [provider for provider in providers if get_provider_api_key(provider)]
    unavailable = [provider.name for provider in providers if not get_provider_api_key(provider)]
    if not available:
        raise AIAPIUnavailableError(f"AI API失效: 多Agent会诊没有可用API Key，缺失通道 {unavailable}")

    reports: List[Dict[str, Any]] = []
    errors: List[Dict[str, str]] = []
    with ThreadPoolExecutor(max_workers=max(1, min(len(available), 8))) as executor:
        future_map = {executor.submit(analyze_report, materials, provider): provider for provider in available}
        for future in as_completed(future_map):
            provider = future_map[future]
            try:
                reports.append(future.result())
            except Exception as exc:
                errors.append({"provider": provider.name, "error": str(exc) or repr(exc)})

    if not reports:
        raise AIAPIUnavailableError(f"AI API失效: 多Agent会诊全部失败 {errors}")

    judge_provider = get_provider(judge_provider_name)
    result = synthesize_consultation_report(materials, reports, judge_provider)
    result = apply_consultation_average_score(result, reports)
    result["_provider"] = "consultation"
    result["_model"] = f"judge={judge_provider.name}:{current_model_name(judge_provider)}"
    result["_consultation"] = {
        "judge_provider": judge_provider.name,
        "providers": [report.get("_provider", "") for report in reports],
        "models": {report.get("_provider", ""): report.get("_model", "") for report in reports},
        "unavailable": unavailable,
        "errors": errors,
        "raw_reports": reports,
    }
    if unavailable:
        result["evidence_notes"].append(f"以下会诊通道未配置API Key，已跳过: {', '.join(unavailable)}")
    if errors:
        result["evidence_notes"].append(f"部分会诊通道调用失败: {errors}")
    return result


def analyze_symbol_report(record: Dict[str, str], args: Namespace) -> Dict[str, Any]:
    materials = build_analysis_materials(record, args)
    provider = get_active_provider()
    model_name = current_model_name(provider)
    consultation_names = consultation_provider_names(args)
    consultation_mode = bool(getattr(args, "agent_mode", "") == "consultation" and consultation_names)
    cache_payload = {
        "version": REPORT_ANALYSIS_CACHE_VERSION,
        "mode": "consultation" if consultation_mode else "single",
        "provider": provider.name,
        "model": model_name,
        "consultation_providers": consultation_names,
        "materials": materials,
    }
    cache_key = hashlib.sha256(json.dumps(cache_payload, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()
    cache_dir = get_report_analysis_cache_dir()
    cached = load_json_cache(cache_dir, cache_key)
    if cached and "analysis" in cached:
        analysis = cached["analysis"]
        cache_hit = True
    else:
        if consultation_mode:
            analysis = analyze_report_consultation(materials, consultation_names, provider.name)
        else:
            analysis = analyze_report(materials)
        save_json_cache(
            cache_dir,
            cache_key,
            {
                "version": REPORT_ANALYSIS_CACHE_VERSION,
                "symbol": record["symbol"],
                "cached_at": str(pd.Timestamp.now(tz="Asia/Shanghai")),
                "analysis": analysis,
                "materials": materials,
            },
        )
        cache_hit = False
    return {
        "symbol": record["symbol"],
        "company_name": record.get("name", ""),
        "industry": record.get("industry", ""),
        "materials": materials,
        "analysis": analysis,
        "cache_key": cache_key,
        "cache_hit": cache_hit,
    }


def analyze_symbol_pool_concurrent(records: List[Dict[str, str]], args: Namespace) -> List[Dict[str, Any]]:
    if not records:
        return []
    max_workers = max(1, min(int(args.analysis_concurrency), len(records)))
    if max_workers == 1:
        return [analyze_symbol_report(record, args) for record in records]

    results_by_index: Dict[int, Dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_map = {
            executor.submit(analyze_symbol_report, record): (index, record)
            for index, record in enumerate(records)
        }
        for future in as_completed(future_map):
            index, _record = future_map[future]
            results_by_index[index] = future.result()
    return [results_by_index[index] for index in range(len(records))]

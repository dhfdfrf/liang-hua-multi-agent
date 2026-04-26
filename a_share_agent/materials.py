from __future__ import annotations

from argparse import Namespace
from typing import Any, Dict, List

import pandas as pd

from . import data_sources as ds
from .strategy import build_basic_strategy_snapshot
from .utils import safe_float


def build_price_context(price_df: pd.DataFrame) -> Dict[str, Any]:
    if price_df is None or price_df.empty:
        return {}
    ordered = price_df.sort_values("date").reset_index(drop=True).copy()
    latest = ordered.iloc[-1]
    ret_5d = float(ordered["close"].pct_change(5).iloc[-1]) if len(ordered) > 5 else 0.0
    ret_20d = float(ordered["close"].pct_change(20).iloc[-1]) if len(ordered) > 20 else 0.0
    vol_20 = float(ordered["close"].pct_change().rolling(20).std().iloc[-1]) if len(ordered) > 20 else 0.0
    return {
        "latest_date": str(pd.Timestamp(latest["date"]).date()),
        "close": safe_float(latest.get("close")),
        "amount": safe_float(latest.get("amount")),
        "turnover": safe_float(latest.get("turnover")),
        "ret_5d": ret_5d,
        "ret_20d": ret_20d,
        "vol_20": vol_20,
    }


def build_material_source_links(materials: Dict[str, Any]) -> List[Dict[str, Any]]:
    links: List[Dict[str, Any]] = []
    seen = set()
    buckets = [
        ("announcement", materials.get("announcement_articles", [])),
        ("irm_qa", materials.get("irm_qa_articles", [])),
        ("news", materials.get("news_articles", [])),
        ("policy", materials.get("policy_articles", [])),
    ]
    for material_type, articles in buckets:
        for article in articles or []:
            if not isinstance(article, dict):
                continue
            title = ds.compact_text(article.get("title", ""))
            url = ds.compact_text(article.get("url", ""))
            source = ds.compact_text(article.get("source", ""))
            pub_time = ds.compact_text(article.get("pub_time", ""))
            if not title and not url:
                continue
            key = url or f"{material_type}:{source}:{pub_time}:{title}"
            if key in seen:
                continue
            seen.add(key)
            links.append(
                {
                    "type": material_type,
                    "title": title or url,
                    "source": source or material_type,
                    "pub_time": pub_time,
                    "url": url,
                }
            )
    return links[:24]


def build_analysis_materials(record: Dict[str, str], args: Namespace) -> Dict[str, Any]:
    symbol = record["symbol"]
    company_name = record.get("name", "")
    industry = record.get("industry", "")

    price_df = ds.fetch_price(symbol, args.start_date, args.end_date)
    fundamental = ds.fetch_fundamental_snapshot(symbol)
    announcement_articles = ds.fetch_sina_announcement_articles(symbol, args.end_date)
    irm_qa_articles = ds.fetch_irm_qa_articles(symbol, args.end_date)
    news = announcement_articles + irm_qa_articles
    if not news:
        news = ds.fetch_news_articles(symbol, company_name=company_name, industry=industry)

    policy_articles = ds.fetch_gov_policy_articles(args.policy_keyword, industry, args.end_date)
    policies = [
        ds.compact_text(f"{item.get('title', '')} {item.get('content', '')}")[:8000]
        for item in policy_articles
        if ds.compact_text(item.get("content", ""))
    ]
    if not policies:
        policies = ds.fetch_policy_texts(args.policy_keyword)

    materials = {
        "symbol": symbol,
        "company_name": company_name,
        "industry": industry,
        "as_of_date": args.end_date,
        "price_context": build_price_context(price_df),
        "fundamental_snapshot": fundamental,
        "announcement_articles": announcement_articles,
        "irm_qa_articles": irm_qa_articles,
        "news_articles": news,
        "policy_articles": policy_articles,
        "policy_texts": policies,
        "moneyflow_snapshot": ds.fetch_moneyflow_snapshot(symbol),
        "a_share_risk_snapshot": ds.fetch_a_share_risk_snapshot(symbol, company_name=company_name, industry=industry),
        "material_sources": {
            "announcement_source": "sina_announcement" if announcement_articles else "template_fallback",
            "irm_qa_source": "tushare_irm_qa_sz" if irm_qa_articles else "none",
            "policy_source": "gov_cn_policy" if policy_articles else "template_policy",
        },
        "material_coverage": {
            "announcement_count": len(announcement_articles),
            "irm_qa_count": len(irm_qa_articles),
            "news_article_count": len(news),
            "policy_article_count": len(policy_articles),
            "policy_count": len(policies),
        },
    }
    materials["material_source_links"] = build_material_source_links(materials)
    materials["strategy_snapshot"] = build_basic_strategy_snapshot(materials)
    return materials

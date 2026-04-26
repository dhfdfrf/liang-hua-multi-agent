from __future__ import annotations

from typing import Any, Dict, List

import pandas as pd

from .utils import make_symbol_record, normalize_symbol
from . import legacy_backtest as legacy


def fetch_price(symbol: str, start: str, end: str) -> pd.DataFrame:
    return legacy.fetch_price_akshare(symbol, start, end)


def fetch_fundamental_snapshot(symbol: str) -> Dict[str, float]:
    return legacy.fetch_fundamental_snapshot(symbol)


def fetch_news_articles(symbol: str, company_name: str = "", industry: str = "") -> List[Dict[str, str]]:
    return legacy.fetch_news_articles(symbol, company_name=company_name, industry=industry)


def fetch_sina_announcement_articles(symbol: str, as_of_date: str, limit: int = 6) -> List[Dict[str, str]]:
    return legacy.fetch_sina_announcement_articles(symbol, as_of_date, limit=limit)


def fetch_irm_qa_articles(symbol: str, as_of_date: str, limit: int = 8) -> List[Dict[str, str]]:
    return legacy.fetch_irm_qa_articles(symbol, as_of_date, limit=limit)


def fetch_gov_policy_articles(keyword: str, industry: str, as_of_date: str, limit: int = 5) -> List[Dict[str, str]]:
    return legacy.fetch_gov_policy_articles(keyword, industry, as_of_date, limit=limit)


def fetch_policy_texts(keyword: str) -> List[str]:
    return legacy.fetch_policy_texts(keyword)


def fetch_moneyflow_snapshot(symbol: str) -> Dict[str, float]:
    return legacy.fetch_moneyflow_snapshot(symbol)


def fetch_a_share_risk_snapshot(symbol: str, company_name: str = "", industry: str = "") -> Dict[str, Any]:
    return legacy.fetch_a_share_risk_snapshot(symbol, company_name=company_name, industry=industry)


def compact_text(text: Any) -> str:
    return legacy.compact_text(text)

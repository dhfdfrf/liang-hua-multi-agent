from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from .config import PROJECT_ROOT
from .utils import safe_float, write_json_file


def get_report_analysis_cache_dir() -> Path:
    return PROJECT_ROOT / "data" / "report_analysis_cache"


def load_json_cache(cache_dir: Path, cache_key: str) -> Optional[Dict[str, Any]]:
    cache_file = cache_dir / f"{cache_key}.json"
    if not cache_file.exists():
        return None
    try:
        return json.loads(cache_file.read_text(encoding="utf-8-sig"))
    except Exception:
        return None


def save_json_cache(cache_dir: Path, cache_key: str, payload: Dict[str, Any]) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    write_json_file(cache_dir / f"{cache_key}.json", payload)


def save_analysis_output(output_dir: Path, result: Dict[str, Any]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "symbol": result["symbol"],
        "company_name": result["company_name"],
        "industry": result["industry"],
        "cache_key": result["cache_key"],
        "cache_hit": result["cache_hit"],
        "llm_provider": str(result["analysis"].get("_provider", "")),
        "llm_model": str(result["analysis"].get("_model", "")),
        "analysis": result["analysis"],
        "materials": result["materials"],
    }
    write_json_file(output_dir / "report_analysis.json", payload)


def save_analysis_pool_outputs(output_dir: Path, results: List[Dict[str, Any]]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    symbols_dir = output_dir / "symbols"
    if symbols_dir.exists():
        shutil.rmtree(symbols_dir)
    rows: List[Dict[str, Any]] = []
    for result in results:
        save_analysis_output(symbols_dir / result["symbol"], result)
        analysis = result["analysis"]
        confidence = safe_float(analysis.get("confidence"))
        recommend_score = safe_float(analysis.get("recommend_score"))
        if recommend_score is None:
            recommend_score = (confidence or 0.0) * 100
        rows.append(
            {
                "symbol": result["symbol"],
                "company_name": result["company_name"],
                "industry": result["industry"],
                "stance": str(analysis.get("stance", "")),
                "recommend_score": round(recommend_score, 2),
                "recommend_action": str(analysis.get("recommend_action", "")),
                "confidence": confidence,
                "cache_hit": bool(result.get("cache_hit", False)),
                "executive_summary": str(analysis.get("executive_summary", "")),
                "core_judgment": str(analysis.get("core_judgment", "")),
                "source_citations": analysis.get("source_citations", []),
            }
        )
    summary_df = pd.DataFrame(rows)
    summary_df.to_csv(output_dir / "report_analysis_index.csv", index=False, encoding="utf-8-sig")
    write_json_file(output_dir / "report_analysis_index.json", summary_df.to_dict(orient="records"))

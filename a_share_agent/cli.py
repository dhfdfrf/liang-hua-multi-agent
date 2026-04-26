from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Dict, List

import pandas as pd

from . import legacy_backtest as legacy
from .advisor import analyze_symbol_pool_concurrent
from .config import (
    AIAPIUnavailableError,
    DEFAULT_ANALYSIS_CONCURRENCY,
    DEFAULT_END_DATE,
    DEFAULT_LLM_PROVIDER,
    DEFAULT_POLICY_KEYWORD,
    DEFAULT_RUN_MODE,
    DEFAULT_START_DATE,
    DEFAULT_SYMBOL,
    PROJECT_ROOT,
    PROVIDERS,
)
from .storage import save_analysis_output, save_analysis_pool_outputs
from .utils import load_dotenv, make_symbol_record


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="A-share AI stock advisor")
    parser.add_argument("--mode", choices=["analysis", "scoring"], default=DEFAULT_RUN_MODE)
    parser.add_argument("--llm-provider", choices=sorted(PROVIDERS), default=os.getenv("LLM_PROVIDER", DEFAULT_LLM_PROVIDER))
    parser.add_argument("--symbol", default=DEFAULT_SYMBOL)
    parser.add_argument("--symbols", default="")
    parser.add_argument("--symbols-file", default="")
    parser.add_argument("--start-date", default=DEFAULT_START_DATE)
    parser.add_argument("--end-date", default=DEFAULT_END_DATE)
    parser.add_argument("--policy-keyword", default=DEFAULT_POLICY_KEYWORD)
    parser.add_argument("--analysis-concurrency", type=int, default=DEFAULT_ANALYSIS_CONCURRENCY)
    parser.add_argument("--output-dir", default=str(Path("outputs") / "a_share_agent_demo"))
    # Keep old strategy/backtest flags parseable; scoring mode is delegated to legacy_backtest.
    parser.add_argument("--debug-tushare", action="store_true")
    return parser.parse_known_args()[0]


def load_symbol_pool(args: argparse.Namespace) -> List[Dict[str, str]]:
    if args.symbols:
        return [make_symbol_record(symbol) for symbol in args.symbols.split(",") if symbol.strip()]
    if args.symbols_file:
        path = Path(args.symbols_file)
        if not path.is_absolute():
            path = PROJECT_ROOT / path
        if path.suffix.lower() == ".csv":
            df = pd.read_csv(path, dtype=str).fillna("")
            symbol_col = next((col for col in df.columns if col.lower() in {"symbol", "code", "ts_code"}), None)
            if symbol_col is None:
                raise ValueError(f"No symbol/code column found in {path}")
            name_col = next((col for col in df.columns if col.lower() in {"name", "company", "company_name"}), None)
            industry_col = next((col for col in df.columns if col.lower() in {"industry", "sector", "concept"}), None)
            return [
                make_symbol_record(row[symbol_col], row.get(name_col, "") if name_col else "", row.get(industry_col, "") if industry_col else "")
                for _, row in df.iterrows()
            ]
        return [make_symbol_record(line.strip()) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return [make_symbol_record(args.symbol)]


def print_analysis_result(result: Dict[str, object], output_dir: Path) -> None:
    analysis = result["analysis"]
    print(f"symbol={result['symbol']} name={result.get('company_name', '')}")
    print(f"stance={analysis.get('stance')} confidence={analysis.get('confidence')} cache_hit={result.get('cache_hit')}")
    print(f"summary={analysis.get('executive_summary', '')}")
    print(f"output_dir={output_dir}")


def print_analysis_pool_result(results: List[Dict[str, object]], output_dir: Path) -> None:
    print(f"analyzed={len(results)} output_dir={output_dir}")
    for result in results:
        analysis = result["analysis"]
        print(f"{result['symbol']} {result.get('company_name', '')} {analysis.get('stance')} conf={analysis.get('confidence')} cache={result.get('cache_hit')}")


def main() -> None:
    load_dotenv(PROJECT_ROOT / ".env")
    args = parse_args()
    os.environ["LLM_PROVIDER"] = args.llm_provider

    if args.mode != "analysis":
        legacy.main()
        return

    records = load_symbol_pool(args)
    output_dir = Path(args.output_dir)
    try:
        results = analyze_symbol_pool_concurrent(records, args)
    except AIAPIUnavailableError as exc:
        print(str(exc))
        raise SystemExit(1)

    if len(results) == 1:
        save_analysis_output(output_dir, results[0])
        print_analysis_result(results[0], output_dir)
        return

    save_analysis_pool_outputs(output_dir, results)
    print_analysis_pool_result(results, output_dir)


if __name__ == "__main__":
    main()

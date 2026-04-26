from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Dict, Optional


def normalize_symbol(symbol: str) -> str:
    value = str(symbol or "").strip().upper().replace(".SH", "").replace(".SZ", "")
    if value.isdigit():
        return value.zfill(6)
    return value


def make_symbol_record(symbol: str, name: str = "", industry: str = "") -> Dict[str, str]:
    return {
        "symbol": normalize_symbol(symbol),
        "name": str(name or "").strip(),
        "industry": str(industry or "").strip(),
    }


def safe_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    try:
        return float(value)
    except Exception:
        return None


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


def write_json_file(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8-sig")

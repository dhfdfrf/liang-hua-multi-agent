from __future__ import annotations

import os
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_PATH = PROJECT_ROOT / "data" / "a_share_all_pool.csv"
TUSHARE_HTTP_URL = "http://124.222.60.121:8020/"


def load_dotenv(path: Path) -> None:
    if not path.exists():
        return
    for raw in path.read_text(encoding="utf-8-sig").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def fetch_from_tushare() -> pd.DataFrame:
    import tushare as ts

    token = os.environ.get("TUSHARE_TOKEN", "")
    if not token:
        raise RuntimeError("missing TUSHARE_TOKEN")

    pro = ts.pro_api(token)
    pro._DataApi__http_url = os.environ.get("TUSHARE_HTTP_URL", TUSHARE_HTTP_URL)
    fields = "ts_code,symbol,name,area,industry,market,list_date"
    df = pro.stock_basic(exchange="", list_status="L", fields=fields)
    if df is None or df.empty:
        raise RuntimeError("tushare stock_basic returned empty data")
    return df


def normalize_stock_pool(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy().fillna("")
    out["symbol"] = out["symbol"].astype(str).str.replace(r"\D", "", regex=True).str.zfill(6)
    out["name"] = out["name"].astype(str).str.strip()
    out["industry"] = out["industry"].astype(str).str.strip()
    out["market"] = out.get("market", "").astype(str).str.strip()
    out["area"] = out.get("area", "").astype(str).str.strip()
    out["list_date"] = out.get("list_date", "").astype(str).str.strip()
    out["ts_code"] = out.get("ts_code", "").astype(str).str.strip()

    out = out[out["symbol"].str.fullmatch(r"\d{6}")]
    out = out.drop_duplicates(subset=["symbol"], keep="first")
    out = out.sort_values("symbol").reset_index(drop=True)

    columns = ["symbol", "name", "industry", "market", "area", "list_date", "ts_code"]
    return out[columns]


def main() -> None:
    load_dotenv(PROJECT_ROOT / ".env")
    df = normalize_stock_pool(fetch_from_tushare())
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_PATH, index=False, encoding="utf-8-sig")

    market_counts = df["market"].value_counts().to_dict()
    print(f"saved={OUTPUT_PATH}")
    print(f"rows={len(df)}")
    print(f"markets={market_counts}")
    print(df.head(10).to_string(index=False))


if __name__ == "__main__":
    main()

"""Daily prices in date-locked Parquet files, queried with DuckDB."""
import json
from datetime import datetime, timezone

import duckdb
import pandas as pd

from .config import DATA, PERIODS

ORDER = ["dev", "walk", "y2022", "final"]


class LockedError(RuntimeError):
    pass


def _dir(root=None):
    return (root or DATA) / "prices"


def save_prices(df: pd.DataFrame, root=None) -> None:
    """df: date, ticker, open, high, low, close (split+dividend adjusted), raw_close (split only), volume."""
    out = _dir(root)
    out.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.register("df", df)
    for name, (lo, hi) in PERIODS.items():
        con.execute(
            f"COPY (SELECT * FROM df WHERE date BETWEEN '{lo}' AND '{hi}' ORDER BY ticker, date) "
            f"TO '{out / (name + '.parquet')}' (FORMAT PARQUET, COMPRESSION ZSTD)"
        )


def load_prices(through: str = "dev", unlock_reason: str | None = None, root=None) -> pd.DataFrame:
    """All prices up to the end of a period. Later periods need a reason, which is logged."""
    if through != "dev":
        if not unlock_reason:
            raise LockedError(f"'{through}' prices are locked; pass unlock_reason to open them")
        with open((root or DATA) / "lock_log.jsonl", "a") as f:
            stamp = datetime.now(timezone.utc).isoformat()
            f.write(json.dumps({"time": stamp, "through": through, "reason": unlock_reason}) + "\n")
    names = ORDER[: ORDER.index(through) + 1]
    files = [str(_dir(root) / f"{n}.parquet") for n in names]
    return duckdb.connect().execute("SELECT * FROM read_parquet(?) ORDER BY ticker, date", [files]).df()

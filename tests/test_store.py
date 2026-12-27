import pandas as pd
import pytest

from couples.store import LockedError, load_prices, save_prices


def test_lock(tmp_path):
    d = pd.to_datetime(["2009-12-31", "2010-01-04", "2022-01-03"])
    df = pd.DataFrame({"date": d, "ticker": "X", "open": 1.0, "high": 1.0, "low": 1.0,
                       "close": 1.0, "raw_close": 1.0, "volume": 1.0})
    save_prices(df, tmp_path)
    assert load_prices("dev", root=tmp_path).date.max() == d[0]
    for p in ("walk", "final"):
        with pytest.raises(LockedError):
            load_prices(p, root=tmp_path)
    assert not (tmp_path / "lock_log.jsonl").exists()
    assert len(load_prices("walk", "official run", root=tmp_path)) == 2
    assert len((tmp_path / "lock_log.jsonl").read_text().splitlines()) == 1

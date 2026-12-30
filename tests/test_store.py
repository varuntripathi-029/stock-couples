import pandas as pd
import pytest

from couples.store import LockedError, load_prices, save_prices


def test_lock(tmp_path):
    d = pd.to_datetime(["2009-12-31", "2010-01-04", "2022-12-30", "2023-01-03"])
    df = pd.DataFrame({"date": d, "ticker": "X", "open": 1.0, "high": 1.0, "low": 1.0,
                       "close": 1.0, "raw_close": 1.0, "volume": 1.0})
    save_prices(df, tmp_path)
    assert load_prices("dev", root=tmp_path).date.max() == d[0]
    for p in ("walk", "y2022", "final"):
        with pytest.raises(LockedError):
            load_prices(p, root=tmp_path)
    assert not (tmp_path / "lock_log.jsonl").exists()
    assert len(load_prices("walk", "official run", root=tmp_path)) == 2
    assert load_prices("y2022", "final test", root=tmp_path).date.max() == d[2]  # 2023 stays shut
    assert len((tmp_path / "lock_log.jsonl").read_text().splitlines()) == 2

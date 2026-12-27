"""Wide date x ticker price tables on the index calendar."""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import INDEX

COLUMNS = ["open", "high", "low", "close", "raw_close", "volume"]


@dataclass
class Panel:
    open: pd.DataFrame
    close: pd.DataFrame
    dollar: pd.DataFrame
    volume: pd.DataFrame

    @property
    def dates(self) -> pd.DatetimeIndex:
        return self.close.index

    @classmethod
    def from_long(cls, df: pd.DataFrame) -> "Panel":
        cal = pd.DatetimeIndex(df.loc[df.ticker == INDEX, "date"]).sort_values()
        w = {c: df.pivot(index="date", columns="ticker", values=c).reindex(cal) for c in ["open", "close", "raw_close", "volume"]}
        ok = (w["close"] > 0) & (w["raw_close"] > 0)
        return cls(open=w["open"].where(w["open"] > 0), close=w["close"].where(ok),
                   dollar=(w["raw_close"] * w["volume"]).where(ok), volume=w["volume"].where(ok))

    def until(self, last: int) -> "Panel":
        """Everything up to and including row `last`. Used to prove nothing later is read."""
        s = slice(0, last + 1)
        return Panel(self.open.iloc[s], self.close.iloc[s], self.dollar.iloc[s], self.volume.iloc[s])


def refresh_rows(dates: pd.DatetimeIndex, formation: int) -> list[int]:
    """First trading row of each January and July with a full formation window behind it."""
    half = pd.Series(dates.year * 2 + (dates.month > 6), index=range(len(dates)))
    rows = half.index[half.ne(half.shift())].tolist()
    return [r for r in rows if r >= formation and dates[r].month in (1, 7)]


def reversed_spikes(close: pd.DataFrame, size: float = 0.4) -> pd.DataFrame:
    """Large one-day jumps mostly undone the next day. Row t is only known at t+1."""
    r = np.log(close).diff()
    two = r + r.shift(-1)
    return (r.abs() > size) & (two.abs() < 0.25 * r.abs())

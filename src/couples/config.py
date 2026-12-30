"""Every fixed number in the project. Tuned values live in data/frozen.json."""
import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
REF = DATA / "ref"
REPORTS = ROOT / "reports"

PERIODS = {
    "dev": ("2000-01-01", "2009-12-31"),
    "walk": ("2010-01-01", "2021-12-31"),
    "y2022": ("2022-01-01", "2022-12-31"),  # opened once by the owner for the final test
    "final": ("2023-01-01", "2026-12-31"),
}
INDEX = "SPY"
SECTORS = ["XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY"]


@dataclass(frozen=True)
class Config:
    formation_days: int = 500  # two years; 2000-2001 had exactly 500 trading days
    min_coverage: float = 0.95
    min_dollar_volume: float = 5e6
    dollar_volume_days: int = 60
    partners: int = 20
    fdr: float = 0.10
    fdr_fallback: float = 0.20
    max_half_life: float = 20.0
    z_open: float = 2.0
    z_rearm: float = 0.5
    max_hold: int = 20
    partner_missing_days: int = 3
    cost: float = 0.002
    cost_stress: float = 0.004
    embargo_days: int = 20
    min_adjust_gaps: int = 100
    loss_nyse: float = -0.30
    loss_nasdaq: float = -0.55
    seeds: int = 5
    trials: int = 20

    def hash(self) -> str:
        return hashlib.sha256(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()[:12]

"""Seeded synthetic fallbacks, used ONLY when a real download fails.

Any column produced here is labelled ``synthetic`` in ``panel.attrs['sources']``.
The generators aim for realistic levels, seasonality and drought behaviour so
downstream code can still be exercised end to end.
"""
from __future__ import annotations

import zlib

import numpy as np
import pandas as pd

from barge import config as C


def _rng(name: str) -> np.random.Generator:
    return np.random.default_rng(C.SYNTHETIC_SEED + zlib.crc32(name.encode()) % 10_000)


def _drought_mask(idx: pd.DatetimeIndex) -> np.ndarray:
    m = np.zeros(len(idx), dtype=bool)
    for a, b in C.DROUGHT_WINDOWS.values():
        m |= (idx >= pd.Timestamp(a)) & (idx <= pd.Timestamp(b))
    return m


_STAGE_LEVEL = {"st_louis": (12.0, 9.0), "memphis": (12.0, 11.0), "cairo": (30.0, 12.0)}


def daily_stage(gauge: str, start: str, end: str) -> pd.Series:
    """Daily stage (ft): seasonal cycle (spring high, autumn low) + AR(1) + drought dips."""
    idx = pd.date_range(start, end, freq="D")
    rng = _rng(f"stage_{gauge}")
    mean, amp = _STAGE_LEVEL.get(gauge, (12.0, 9.0))
    doy = idx.dayofyear.values
    seasonal = amp * np.cos(2 * np.pi * (doy - 120) / 365.25)
    ar = np.zeros(len(idx))
    eps = rng.normal(0, 0.6, len(idx))
    for i in range(1, len(idx)):
        ar[i] = 0.985 * ar[i - 1] + eps[i]
    dip = np.where(_drought_mask(idx), -0.8 * amp, 0.0)
    dip = pd.Series(dip, index=idx).rolling(30, min_periods=1, center=True).mean().values
    return pd.Series(mean + seasonal + ar + dip, index=idx, name=gauge)


def weekly_rates(idx: pd.DatetimeIndex) -> pd.DataFrame:
    """Percent-of-tariff rates for all 7 origins with a common factor and drought spikes."""
    rng = _rng("rates")
    woy = idx.isocalendar().week.values.astype(float)
    seasonal = 0.35 * np.exp(-((woy - 42) ** 2) / (2 * 5.0 ** 2))  # autumn harvest peak
    common = np.zeros(len(idx))
    eps = rng.normal(0, 0.06, len(idx))
    for i in range(1, len(idx)):
        common[i] = 0.93 * common[i - 1] + eps[i]
    spike = pd.Series(np.where(_drought_mask(idx), 0.6, 0.0), index=idx).rolling(6, min_periods=1).mean().values
    base = {"rate_twin_cities": 560, "rate_mid_miss": 520, "rate_illinois": 500, "rate_st_louis": 420,
            "rate_cincinnati": 480, "rate_lower_ohio": 470, "rate_cairo_memphis": 380}
    out = {}
    for col, b in base.items():
        idio = rng.normal(0, 0.03, len(idx))
        out[col] = b * np.exp(common + seasonal + spike + idio)
    return pd.DataFrame(out, index=idx)


def weekly_forward(rates: pd.DataFrame, months: int) -> pd.DataFrame:
    """Forward quotes = spot pulled part-way back to its trailing-year mean, plus noise."""
    rng = _rng(f"fwd{months}")
    lr = np.log(rates[C.RATE_COLUMNS])
    anchor = lr.rolling(52, min_periods=4).mean()
    pull = 0.15 * months
    out = np.exp(lr - pull * (lr - anchor).fillna(0.0) + rng.normal(0, 0.03, lr.shape))
    out.columns = C.FWD_RATE_COLUMNS[months]
    return out


def weekly_spreads(rates: pd.DataFrame) -> pd.DataFrame:
    """Gulf-interior spread ($/bu) = fixed margin + 60% of barge freight + AR(1) noise."""
    out = {}
    for col, (_com, _org, rc, bu) in C.BRIDGE_PAIRS.items():
        rng = _rng(col)
        freight = rates[rc] / 100 * C.BENCHMARK_TARIFF_USD_TON[rc.replace("rate_", "")] / bu
        e = np.zeros(len(rates))
        eps = rng.normal(0, 0.03, len(rates))
        for i in range(1, len(rates)):
            e[i] = 0.8 * e[i - 1] + eps[i]
        out[col] = 0.25 + 0.6 * freight + e
    return pd.DataFrame(out, index=rates.index)


def weekly_tons(idx: pd.DatetimeIndex) -> pd.Series:
    rng = _rng("tons")
    woy = idx.isocalendar().week.values.astype(float)
    seasonal = 1 + 0.45 * np.exp(-((woy - 44) ** 2) / (2 * 6.0 ** 2)) - 0.3 * ((woy < 10) | (woy > 51))
    dm = np.where(_drought_mask(idx), 0.65, 1.0)
    return pd.Series(np.maximum(0, 600_000 * seasonal * dm * np.exp(rng.normal(0, 0.15, len(idx)))), index=idx)


def weekly_inspections(idx: pd.DatetimeIndex) -> pd.Series:
    rng = _rng("insp")
    woy = idx.isocalendar().week.values.astype(float)
    seasonal = 1 + 0.4 * np.exp(-((woy - 46) ** 2) / (2 * 8.0 ** 2))
    return pd.Series(2_000_000 * seasonal * np.exp(rng.normal(0, 0.12, len(idx))), index=idx)


def weekly_diesel(idx: pd.DatetimeIndex) -> pd.Series:
    rng = _rng("diesel")
    x = np.log(2.0) + np.cumsum(rng.normal(0.0008, 0.02, len(idx)))
    return pd.Series(np.exp(x), index=idx)


def weekly_empties(idx: pd.DatetimeIndex) -> pd.Series:
    rng = _rng("empties")
    woy = idx.isocalendar().week.values.astype(float)
    seasonal = 1 + 0.3 * np.exp(-((woy - 40) ** 2) / (2 * 6.0 ** 2))
    return pd.Series(np.maximum(0, 450 * seasonal * np.exp(rng.normal(0, 0.15, len(idx)))), index=idx)

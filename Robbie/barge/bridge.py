"""Pricing bridge: does barge freight forecast the Gulf-minus-interior grain price spread?

The freight forecast is only worth trading if freight moves a price someone can trade. The
closest public price is USDA's weekly *price spread*: Gulf (Louisiana) export bid minus the
interior origin bid, in $/bu. In a frictionless market that spread equals the cost of moving
a bushel to the Gulf, most of which is the barge.

    freight $/bu = rate (% of tariff) / 100 * benchmark tariff ($/short ton) / bushels per ton

For each (commodity, origin) pair in ``config.BRIDGE_PAIRS`` this module forecasts the spread
change s(t+h) - s(t) out of sample (expanding walk-forward, ridge) with three nested feature
sets:

    base      the spread's own history + seasonality              (no freight information)
    +freight  ... + spot freight level, changes and margin (spread - freight)
    +fwd      ... + forward freight (1- and 3-month quotes) minus spot

Skill is 1 - MSE / MSE(no-change). Two timings are reported, because freight is published
~4 days before the spread it is compared with:

    as_published  every series at its real publication lag. Part of the gain is a *nowcast*:
                  Tuesday's freight quote is newer than the previous Friday's spread.
    conservative  freight lagged one extra week, so it is strictly older than the spread.
                  What survives here is genuine lead.

Nothing here is a trading rule or advice: it measures whether the link exists.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from barge import backtest as bt
from barge import config as C
from barge import models as bm

HORIZONS = (1, 2, 4)
TIMINGS = {"as_published": 0, "conservative": 1}
FEATURE_SETS = ("base", "+freight", "+fwd")
START = "2012-01-01"

__all__ = ["freight_usd_bu", "bridge_features", "run_bridge", "pass_through", "pair_label",
           "HORIZONS", "TIMINGS", "FEATURE_SETS"]


def pair_label(col: str) -> str:
    com, org = C.BRIDGE_PAIRS[col][:2]
    return f"{com}, {org} to Gulf"


def _rate(panel: pd.DataFrame, rate_col: str, months: int = 0) -> pd.Series:
    """Rate (% of tariff) at ``rate_col``; where that origin has no quote (the upper river is
    closed in winter) fall back to the St. Louis quote, the nearest always-open origin."""
    col = rate_col if months == 0 else C.fwd_column(rate_col, months)
    alt = C.TARGET if months == 0 else C.fwd_column(C.TARGET, months)
    s = pd.to_numeric(panel[col], errors="coerce") if col in panel.columns else pd.Series(np.nan, index=panel.index)
    if alt in panel.columns:
        s = s.fillna(pd.to_numeric(panel[alt], errors="coerce"))
    return s


def freight_usd_bu(panel: pd.DataFrame, pair: str, months: int = 0) -> pd.Series:
    """Barge freight to the Gulf in $/bu for a BRIDGE_PAIRS column (months=0 spot, 1 or 3 forward)."""
    _com, _org, rate_col, bu_per_ton = C.BRIDGE_PAIRS[pair]
    tariff = C.BENCHMARK_TARIFF_USD_TON[rate_col.replace("rate_", "", 1)]
    return _rate(panel, rate_col, months) / 100.0 * tariff / bu_per_ton


def bridge_features(panel: pd.DataFrame, pair: str, extra_lag_weeks: int = 0) -> dict[str, pd.DataFrame]:
    """Nested feature frames {'base', '+freight', '+fwd'} for one pair. Every column at week t
    uses only data published by t (and freight a further ``extra_lag_weeks`` older)."""
    idx = pd.DatetimeIndex(panel.index)
    s = pd.to_numeric(panel[pair], errors="coerce")
    woy = idx.isocalendar().week.to_numpy().astype(float)
    base = pd.DataFrame({
        "s_dev": s - s.rolling(52, min_periods=20).mean(),
        "ds1": s.diff(), "ds2": s.diff(2), "ds4": s.diff(4),
        "sin": np.sin(2 * np.pi * woy / 52.18), "cos": np.cos(2 * np.pi * woy / 52.18),
        "sin2": np.sin(4 * np.pi * woy / 52.18), "cos2": np.cos(4 * np.pi * woy / 52.18),
    }, index=idx)
    f = freight_usd_bu(panel, pair).shift(extra_lag_weeks)
    fr = pd.DataFrame({
        "margin": s - f, "df1": f.diff(), "df2": f.diff(2), "df4": f.diff(4),
        "f_dev": f - f.rolling(52, min_periods=20).mean(),
    }, index=idx)
    fw = {}
    for k in C.FORWARD_MONTHS:
        if C.fwd_column(C.TARGET, k) in panel.columns:
            fk = freight_usd_bu(panel, pair, k).shift(extra_lag_weeks)
            fw[f"fs{k}"] = fk - f
            if k == 1:
                fw["margin_f1"] = s - fk
    out = {"base": base, "+freight": base.join(fr)}
    out["+fwd"] = out["+freight"].join(pd.DataFrame(fw, index=idx)) if fw else out["+freight"]
    return out


def _drought_mask(index: pd.DatetimeIndex) -> np.ndarray:
    m = np.zeros(len(index), dtype=bool)
    for _name, a, b in bt._normalize_windows(bt._get_drought_windows()):
        m |= (index >= a) & (index <= b)
    return m


def _skill(err2: np.ndarray, rw2: np.ndarray) -> float:
    return float(1 - err2.mean() / rw2.mean()) if len(err2) and rw2.mean() > 0 else np.nan


def run_bridge(panel: pd.DataFrame, horizons=HORIZONS, timings: dict | None = None,
               start: str = START, model_factory=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Walk-forward spread-change forecasts for every pair x timing x horizon x feature set.

    Returns (scores, preds):
      scores  one row per combination: n, skill, skill_drought, hit_rate, and for the freight
              sets the gain over base with a Diebold-Mariano p-value (negative stat = better).
      preds   long frame [pair, timing, horizon, features, week, pred, actual].
    """
    timings = TIMINGS if timings is None else timings
    factory = bm.RidgeAll if model_factory is None else model_factory
    rows, pred_rows = [], []
    for pair in C.BRIDGE_PAIRS:
        if pair not in panel.columns or panel[pair].notna().sum() < 150:
            continue
        s = pd.to_numeric(panel[pair], errors="coerce")
        for tname, lagw in timings.items():
            feats = bridge_features(panel, pair, lagw)
            for h in horizons:
                y = s.shift(-h) - s
                res = {}
                for fs in FEATURE_SETS:
                    X = feats[fs]
                    ok = y.notna() & X["s_dev"].notna()
                    r = bt.walk_forward(factory, bt._impute_point_in_time(X[ok]), y[ok], start=start, horizon=h)
                    res[fs] = r
                common = res["base"].index
                for fs in FEATURE_SETS[1:]:
                    common = common.intersection(res[fs].index)
                d = _drought_mask(common)
                e_base = (res["base"].loc[common, "pred"] - res["base"].loc[common, "actual"]).to_numpy()
                for fs in FEATURE_SETS:
                    r = res[fs].loc[common]
                    e = (r["pred"] - r["actual"]).to_numpy()
                    a = r["actual"].to_numpy()
                    nz = a != 0
                    row = {"pair": pair, "label": pair_label(pair), "timing": tname, "horizon": h, "features": fs,
                           "n": len(r), "skill": _skill(e ** 2, a ** 2),
                           "skill_drought": _skill(e[d] ** 2, a[d] ** 2) if d.any() else np.nan,
                           "hit_rate": float((np.sign(r["pred"].to_numpy()[nz]) == np.sign(a[nz])).mean()) if nz.any() else np.nan,
                           "gain_vs_base": np.nan, "dm_stat_vs_base": np.nan, "dm_p_vs_base": np.nan}
                    if fs != "base":
                        row["gain_vs_base"] = row["skill"] - _skill(e_base ** 2, a ** 2)
                        dm = bt.diebold_mariano(e, e_base, h=h)
                        row["dm_stat_vs_base"], row["dm_p_vs_base"] = dm.get("stat", np.nan), dm.get("pvalue", np.nan)
                    rows.append(row)
                    pred_rows.append(r[["pred", "actual"]].assign(pair=pair, timing=tname, horizon=h, features=fs)
                                     .reset_index())
    scores = pd.DataFrame(rows)
    preds = pd.concat(pred_rows, ignore_index=True) if pred_rows else pd.DataFrame()
    return scores, preds


def pass_through(panel: pd.DataFrame, window: int = 13, start: str | None = None) -> pd.DataFrame:
    """How much of a freight move shows up in the spread: OLS slope of the ``window``-week change
    in the spread on the same-window change in freight ($/bu on both sides; 1.0 = full pass-through).
    Descriptive and in-sample; overlapping windows, so no standard errors are reported."""
    rows = []
    for pair in C.BRIDGE_PAIRS:
        if pair not in panel.columns:
            continue
        s = pd.to_numeric(panel[pair], errors="coerce")
        f = freight_usd_bu(panel, pair)
        df = pd.DataFrame({"ds": s.diff(window), "df": f.diff(window), "s": s, "f": f}).dropna()
        if start is not None:
            df = df.loc[start:]
        if len(df) < 60 or df["df"].var() == 0:
            continue
        beta = float(np.cov(df["ds"], df["df"])[0, 1] / df["df"].var())
        rows.append({"pair": pair, "label": pair_label(pair), "n_weeks": len(df),
                     "first_week": df.index[0].date(), "mean_spread_usd_bu": float(df["s"].mean()),
                     "mean_freight_usd_bu": float(df["f"].mean()),
                     "freight_share_of_spread": float(df["f"].mean() / df["s"].mean()) if df["s"].mean() else np.nan,
                     "pass_through": beta, "corr_changes": float(df["ds"].corr(df["df"])),
                     "corr_levels": float(df["s"].corr(df["f"]))})
    return pd.DataFrame(rows)

"""Tests for barge.config and barge.data (point-in-time panel)."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
import requests

from barge import config as C
from barge.data import CONTRACT_COLUMNS, align_weekly, available_friday, build_panel, load_panel
from barge.data import panel as P


# ---------------------------------------------------------------------------
# Config contract
# ---------------------------------------------------------------------------
def test_config_contract():
    assert set(C.GAUGES) == {"st_louis", "memphis", "cairo"}
    assert len(C.ORIGINS) == 7 and C.TARGET == "rate_st_louis"
    assert set(C.DROUGHT_WINDOWS) == {"2012", "2022", "2023", "2024"}
    assert C.DROUGHT_WINDOWS["2022"] == ("2022-09-01", "2022-11-30")
    for o in C.ORIGINS.values():
        assert {"lon", "lat", "column"} <= set(o)


# ---------------------------------------------------------------------------
# Point-in-time helpers
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("obs, lag, expected", [
    ("2022-10-11", 2, "2022-10-14"),  # Tue barge rate -> published Thu -> Fri same week
    ("2022-10-08", 5, "2022-10-14"),  # Sat lock week -> published Thu -> Fri
    ("2022-10-06", 4, "2022-10-14"),  # Thu inspections week -> published Mon -> next Fri
    ("2022-10-10", 1, "2022-10-14"),  # Mon diesel
    ("2022-10-14", 0, "2022-10-14"),  # Fri stage, same day
    ("2022-10-15", 0, "2022-10-21"),  # Sat stage -> next Fri
    ("2022-10-13", 2, "2022-10-21"),  # Thu + 2 = Sat -> next Fri
])
def test_available_friday(obs, lag, expected):
    assert available_friday([obs], lag)[0] == pd.Timestamp(expected)


def test_align_weekly_never_uses_unpublished_values():
    rng = np.random.default_rng(0)
    dates = pd.to_datetime("2020-01-01") + pd.to_timedelta(np.sort(rng.choice(700, 80, replace=False)), unit="D")
    s = pd.Series(np.arange(len(dates), dtype=float), index=dates, name="x")
    idx = pd.date_range("2020-01-03", "2021-12-31", freq="W-FRI")
    out = align_weekly(s, 4, idx, ffill_limit=100)["x"]
    for week, v in out.dropna().items():
        obs_date = dates[int(v)]
        assert obs_date + pd.Timedelta(days=4) <= week, (week, obs_date)
        # and it is the latest such observation
        avail = dates[dates + pd.Timedelta(days=4) <= week]
        assert obs_date == avail.max()


def test_align_weekly_ffill_limit():
    s = pd.Series([1.0], index=pd.to_datetime(["2021-01-05"]), name="x")
    idx = pd.date_range("2021-01-01", "2021-03-05", freq="W-FRI")
    out = align_weekly(s, 2, idx, ffill_limit=2)["x"]
    assert out.notna().sum() == 3  # release week + 2 carried weeks
    assert out.first_valid_index() == pd.Timestamp("2021-01-08")


def test_stage_features_and_proxy_are_backward_looking():
    days = pd.date_range("2021-01-01", "2021-06-30", freq="D")
    daily = pd.Series(np.linspace(20, -5, len(days)), index=days)
    idx = pd.date_range("2021-02-05", "2021-05-28", freq="W-FRI")
    sf = P.stage_features(daily, "st_louis", idx)
    t = idx[5]
    assert sf.loc[t, "stage_fri_st_louis"] == pytest.approx(daily[t])
    assert sf.loc[t, "stage_chg_7d_st_louis"] == pytest.approx(daily[t] - daily[t - pd.Timedelta(days=7)])
    assert sf.loc[t, "stage_st_louis"] == pytest.approx(daily[t - pd.Timedelta(days=6):t].mean())
    # Changing the future must not change features at t.
    daily2 = daily.copy()
    daily2[daily2.index > t] = 99.0
    sf2 = P.stage_features(daily2, "st_louis", idx)
    pd.testing.assert_series_equal(sf.loc[:t].iloc[:, 0], sf2.loc[:t].iloc[:, 0])
    p1, p2 = P.proxy_forecast_min(daily, idx), P.proxy_forecast_min(daily2, idx)
    assert p1[t] == p2[t]
    # Falling river -> forecast min below the current stage.
    assert p1[t] < daily[t]


def test_nws_forecast_min_respects_issue_time():
    t = pd.Timestamp("2022-10-14")  # Friday
    rows = []
    # Issued Friday 12Z (known): falls to 1.0 within horizon.
    for h in range(0, 15 * 24, 6):
        rows.append((t + pd.Timedelta(hours=12), t + pd.Timedelta(hours=12 + h), 5.0 - h / 24 * 0.25))
    # Issued Saturday 12Z (NOT known at end of Friday): predicts -20.
    for h in range(0, 15 * 24, 6):
        rows.append((t + pd.Timedelta(hours=36), t + pd.Timedelta(hours=36 + h), -20.0))
    fc = pd.DataFrame(rows, columns=["issued", "valid", "stage_ft"])
    out = P.nws_forecast_min(fc, pd.DatetimeIndex([t]))
    assert out[t] > -1.0  # did not use Saturday's issuance
    assert out[t] == pytest.approx(5.0 - 0.25 * 14, abs=0.3)


def test_nws_forecast_min_stale_issue_is_nan():
    t = pd.Timestamp("2022-10-14")
    fc = pd.DataFrame({"issued": [t - pd.Timedelta(days=8)] * 2,
                       "valid": [t + pd.Timedelta(days=1), t + pd.Timedelta(days=2)], "stage_ft": [1.0, 0.5]})
    assert np.isnan(P.nws_forecast_min(fc, pd.DatetimeIndex([t]))[t])


def test_restriction_and_ice_flags():
    idx = pd.date_range("2022-01-07", periods=4, freq="W-FRI")
    sf = pd.DataFrame({"stage_min7_st_louis": [5, -3, 5, 5], "stage_max7_st_louis": [10, 10, 31, 10]}, index=idx)
    r = P.restriction_flags(sf)
    assert r["restriction"].tolist() == [0, 1, 1, 0]
    assert r["restriction_low"].tolist() == [0, 1, 0, 0]
    ice = P.ice_closure_flag(pd.DatetimeIndex(["2022-01-07", "2022-03-11", "2022-03-18", "2022-07-01", "2022-12-16"]))
    assert ice.tolist() == [1, 1, 0, 0, 1]


# ---------------------------------------------------------------------------
# Synthetic (offline) build
# ---------------------------------------------------------------------------
def test_synthetic_panel_offline(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("network used in synthetic mode")
    monkeypatch.setattr(requests, "get", boom)
    p = build_panel(start="2010-01-01", end="2013-12-31", synthetic=True, save=False)
    assert p.index.name == "week" and p.index.freqstr == "W-FRI"
    assert (p.index.dayofweek == 4).all()
    assert list(p.columns[: len(CONTRACT_COLUMNS)]) == CONTRACT_COLUMNS
    for c in CONTRACT_COLUMNS:
        assert p[c].notna().mean() > 0.9, c
        assert c in p.attrs["sources"]
        assert not p.attrs["sources"][c].startswith("real"), c
    assert p["rate_st_louis"].gt(0).all()
    assert set(p["restriction"].unique()) <= {0, 1}
    # drought weeks look stressed
    dro = p.loc["2012-08-01":"2012-12-31", "rate_st_louis"].mean()
    assert dro > p.loc["2010-01-01":"2011-12-31", "rate_st_louis"].mean()


# ---------------------------------------------------------------------------
# Real cached panel (skipped if it has not been built)
# ---------------------------------------------------------------------------
real = pytest.mark.skipif(not C.PANEL_PATH.exists(), reason="run `python -m barge.data` first")


@real
def test_real_panel_contract():
    p = build_panel()  # loads cache
    assert p.index.name == "week" and p.index.freqstr == "W-FRI"
    assert p.index.is_monotonic_increasing and not p.index.has_duplicates
    for c in CONTRACT_COLUMNS:
        assert c in p.columns, c
        assert c in p.attrs["sources"], c
    assert p.attrs["sources"]["rate_st_louis"].startswith("real:")
    # Post-2010 core columns are populated.
    core = ["rate_st_louis", "stage_st_louis", "fcst_min_stage_st_louis", "barge_grain_tons",
            "export_inspections", "diesel"]
    assert p.loc["2010":, core].notna().mean().min() > 0.97
    assert set(p["restriction"].unique()) <= {0, 1} and set(p["ice_closure"].unique()) <= {0, 1}
    meta = json.loads(C.SOURCES_PATH.read_text())
    assert set(CONTRACT_COLUMNS) <= set(meta["sources"])
    # Known history: 2022 low-water spike at St. Louis.
    assert p.loc["2022-10", "rate_st_louis"].max() > 1500
    assert p.loc["2022-10", "restriction"].max() == 1


@real
def test_real_rates_point_in_time():
    raw = pd.read_csv(C.RAW_DIR / "ams_barge_rates.csv", parse_dates=["date"])
    raw = raw[raw["location"] == "St. Louis"].set_index("date")["rate"].astype(float).sort_index()
    p = load_panel()
    wk = available_friday(raw.index, C.PUB_LAG_DAYS["barge_rates"])
    checked = 0
    for d, w in zip(raw.index[-300:], wk[-300:]):
        if w in p.index and (wk == w).sum() == 1:
            assert p.at[w, "rate_st_louis"] == pytest.approx(raw[d]), (d, w)
            # not visible the week before publication
            prev = w - pd.Timedelta(days=7)
            known = raw[wk <= prev]
            if prev in p.index and len(known):
                assert p.at[prev, "rate_st_louis"] == pytest.approx(known.iloc[-1])
            checked += 1
    assert checked > 200


@real
def test_real_inspections_point_in_time():
    p = load_panel()
    w = pd.Timestamp("2024-10-11")  # Friday
    raw = pd.read_csv(C.RAW_DIR / "ams_export_inspections.csv", parse_dates=["date"])
    wk_thu = pd.Timestamp("2024-10-03")  # released Mon 2024-10-07 -> first usable Fri 2024-10-11
    expected = raw.loc[raw["date"] == wk_thu, "mt"].sum()
    assert p.at[w, "export_inspections"] == pytest.approx(expected)


# ---------------------------------------------------------------------------
# Per-column publication-lag checks against the raw files (PIT safety rests on this,
# not on the correlation canary in barge.backtest.assert_point_in_time).
# ---------------------------------------------------------------------------
def _check_pub_lag(raw: pd.Series, col: str, lag_key: str, n_last: int = 300, min_checked: int = 150):
    p = load_panel()
    raw = raw.dropna().sort_index()
    wk = available_friday(raw.index, C.PUB_LAG_DAYS[lag_key])
    checked = 0
    for d, w in zip(raw.index[-n_last:], wk[-n_last:]):
        if w not in p.index or (wk == w).sum() != 1:
            continue
        # value at Friday w = the latest raw observation dated <= w - lag
        assert p.at[w, col] == pytest.approx(raw[d], rel=1e-9), (col, d, w)
        assert d + pd.Timedelta(days=C.PUB_LAG_DAYS[lag_key]) <= w
        prev = w - pd.Timedelta(days=7)
        if prev in p.index and np.isfinite(p.at[prev, col]):
            assert p.at[prev, col] != pytest.approx(raw[d]) or (raw[wk <= prev].iloc[-1] == raw[d]), (col, prev)
        checked += 1
    assert checked >= min_checked, (col, checked)


@real
def test_real_grain_tons_point_in_time():
    raw = pd.read_csv(C.RAW_DIR / "ams_grain_barge_tons.csv", parse_dates=["date"])
    raw = raw[raw["lock"].isin(C.GRAIN_LOCKS)]
    s = raw.groupby("date")["tons"].sum(min_count=1).astype(float)
    _check_pub_lag(s, "barge_grain_tons", "grain_tons")


@real
def test_real_diesel_point_in_time():
    raw = pd.read_csv(C.RAW_DIR / "ams_diesel_midwest.csv", parse_dates=["date"])
    s = raw.groupby("date")["diesel_price"].mean().astype(float)
    _check_pub_lag(s, "diesel", "diesel")


def test_proxy_floor_caps_extrapolated_falls():
    days = pd.date_range("2021-01-01", "2021-03-31", freq="D")
    v = np.full(len(days), 10.0)
    v[-8:] = np.linspace(10.0, -6.0, 8)  # 16 ft fall in a week
    daily = pd.Series(v, index=days)
    idx = pd.DatetimeIndex([pd.Timestamp("2021-03-26")])
    fc = P.proxy_forecast_min(daily, idx)
    s_t = daily[idx[0]]
    assert fc.iloc[0] <= s_t  # never above current stage
    assert fc.iloc[0] >= max(s_t - C.PROXY_MAX_DROP_FT, daily[:idx[0]].min() - C.PROXY_RECORD_MARGIN_FT) - 1e-9


def test_forecast_calibration_is_point_in_time():
    idx = pd.date_range("2015-01-02", periods=200, freq="W-FRI")
    rng = np.random.default_rng(1)
    realized = pd.Series(rng.normal(5, 3, len(idx)), index=idx)
    fcst = realized + 2.0 + rng.normal(0, 0.5, len(idx))  # biased +2 ft
    src = pd.Series((idx >= idx[100]).astype(int), index=idx)
    fcst[src == 1] -= 5.0  # second source biased -3 ft
    cal, bias = P.pit_bias_correct(fcst, realized, src)
    # biases removed within each regime once enough resolved pairs exist
    assert abs((cal - realized)[30:100].mean()) < 0.3
    assert abs((cal - realized)[130:].mean()) < 0.3
    # changing outcomes at/after t never changes the calibrated value at t
    t = 150
    r2 = realized.copy()
    r2.iloc[t - C.FCST_CALIB_LAG_WEEKS + 1:] += 50.0
    cal2, _ = P.pit_bias_correct(fcst, r2, src)
    pd.testing.assert_series_equal(cal.iloc[:t + 1], cal2.iloc[:t + 1])


@real
def test_real_panel_future_perturbation_leaves_features_unchanged():
    from barge import models as bm
    p = load_panel()
    t = pd.Timestamp("2022-09-30")
    X1, _ = bm.make_features(p, horizon=1)
    p2 = p.copy()
    num = p2.select_dtypes("number").columns
    p2.loc[p2.index > t, num] = p2.loc[p2.index > t, num] * 3.0 + 7.0
    X2, _ = bm.make_features(p2, horizon=1)
    pd.testing.assert_frame_equal(X1.loc[:t], X2.loc[:t])

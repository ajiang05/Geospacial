"""Point-in-time weekly panel builder.

Row ``t`` (a week-ending Friday) contains only values that were publicly
available by the end of Friday ``t``. Each raw series is mapped from its
observation date to the first Friday on/after ``observation_date + pub_lag``
(see ``config.PUB_LAG_DAYS``); stale values are carried forward at most
``config.FFILL_LIMIT_WEEKS`` weeks when a release is skipped.
"""
from __future__ import annotations

import logging
from datetime import date, datetime, timezone

import numpy as np
import pandas as pd

from barge import config as C
from barge.data import fetch as F
from barge.data import synthetic as S

log = logging.getLogger(__name__)

STAGE_GAUGES = list(C.GAUGES)

CONTRACT_COLUMNS = (
    C.RATE_COLUMNS
    + [f"stage_{g}" for g in STAGE_GAUGES]
    + [f"stage_chg_7d_{g}" for g in STAGE_GAUGES]
    + [f"fcst_min_stage_{g}" for g in STAGE_GAUGES]
    + ["barge_grain_tons", "export_inspections", "diesel", "restriction", "ice_closure", "empty_barge_proxy"]
)

UNITS = {
    **{c: "percent of 1976 benchmark tariff" for c in C.RATE_COLUMNS},
    **{f"stage_{g}": "ft (weekly mean of daily stage, Sat-Fri)" for g in STAGE_GAUGES},
    **{f"stage_fri_{g}": "ft (Friday daily stage)" for g in STAGE_GAUGES},
    **{f"stage_min7_{g}": "ft (min daily stage over Sat-Fri)" for g in STAGE_GAUGES},
    **{f"stage_chg_7d_{g}": "ft (Friday stage minus previous Friday stage)" for g in STAGE_GAUGES},
    **{f"fcst_min_stage_{g}": "ft (min forecast stage over next 14 days as known at t)" for g in STAGE_GAUGES},
    **{f"fcst_proxy_min_stage_{g}": "ft (persistence + damped-trend proxy, always available)" for g in STAGE_GAUGES},
    **{f"fcst_is_nws_{g}": "0/1 (1 = fcst_min_stage from archived NWS forecast)" for g in STAGE_GAUGES},
    "barge_grain_tons": "short tons per week (Miss L27 + Ohio Olmsted/L52-53 + Ark L1)",
    "export_inspections": "metric tons per week (corn+soybeans+wheat, all ports)",
    "export_inspections_miss_gulf": "metric tons per week (corn+soybeans+wheat, Mississippi Gulf ports)",
    "diesel": "USD per gallon",
    "restriction": "0/1",
    "restriction_low": "0/1",
    "restriction_high": "0/1",
    "ice_closure": "0/1",
    "empty_barge_proxy": "barges per week (upbound empties)",
    **{c: f"percent of 1976 benchmark tariff ({k}-month forward quote)"
       for k in C.FORWARD_MONTHS for c in C.FWD_RATE_COLUMNS[k]},
    **{f"fwd{k}_slope": "log ratio (forward / spot, St. Louis)" for k in C.FORWARD_MONTHS},
    **{c: "USD per bushel (Gulf bid minus interior bid)" for c in C.BRIDGE_PAIRS},
}


# ---------------------------------------------------------------------------
# Point-in-time helpers
# ---------------------------------------------------------------------------
def available_friday(obs_dates, lag_days: int) -> pd.DatetimeIndex:
    """First Friday on/after obs_date + lag_days (normalized to midnight)."""
    d = pd.DatetimeIndex(pd.to_datetime(obs_dates)).normalize() + pd.Timedelta(days=lag_days)
    shift = (4 - d.weekday) % 7
    return d + pd.to_timedelta(shift, unit="D")


def align_weekly(df: pd.DataFrame | pd.Series, lag_days: int, index: pd.DatetimeIndex,
                 ffill_limit: int = C.FFILL_LIMIT_WEEKS) -> pd.DataFrame:
    """Map an observation-dated frame onto the weekly Friday index, point-in-time."""
    if isinstance(df, pd.Series):
        df = df.to_frame()
    df = df.sort_index()
    wk = available_friday(df.index, lag_days)
    out = df.copy()
    out.index = wk
    out = out.groupby(level=0).last()  # most recent observation released by that Friday
    out = out.reindex(index.union(out.index)).sort_index().ffill(limit=ffill_limit).reindex(index)
    return out


def last_friday(today: date | None = None) -> pd.Timestamp:
    t = pd.Timestamp(today or date.today()).normalize()
    return t - pd.Timedelta(days=(t.weekday() - 4) % 7)


def weekly_index(start: str, end: str | None) -> pd.DatetimeIndex:
    s = pd.Timestamp(start)
    s = s + pd.Timedelta(days=(4 - s.weekday()) % 7)
    e = last_friday() if end is None else last_friday(pd.Timestamp(end).date())
    idx = pd.date_range(s, e, freq=C.WEEK_FREQ, name="week")
    return idx


def ice_closure_flag(index: pd.DatetimeIndex) -> pd.Series:
    md = index.month * 100 + index.day
    a = C.ICE_CLOSURE_START[0] * 100 + C.ICE_CLOSURE_START[1]
    b = C.ICE_CLOSURE_END[0] * 100 + C.ICE_CLOSURE_END[1]
    return pd.Series(((md >= a) | (md <= b)).astype(int), index=index)


# ---------------------------------------------------------------------------
# Stage features
# ---------------------------------------------------------------------------
def daily_calendar(s: pd.Series, max_gap_days: int = 3) -> pd.Series:
    s = s.sort_index()
    s = s[~s.index.duplicated()]
    full = pd.date_range(s.index.min(), s.index.max(), freq="D")
    return s.reindex(full).ffill(limit=max_gap_days)


def stage_features(daily: pd.Series, gauge: str, index: pd.DatetimeIndex) -> pd.DataFrame:
    """Weekly stage stats from a daily series; all use data through Friday t only."""
    d = daily_calendar(daily)
    wk = d.resample(C.WEEK_FREQ, label="right", closed="right")
    out = pd.DataFrame({
        f"stage_{gauge}": wk.mean(),
        f"stage_min7_{gauge}": wk.min(),
        f"stage_max7_{gauge}": wk.max(),
    })
    fri = d.reindex(out.index)
    out[f"stage_fri_{gauge}"] = fri
    out[f"stage_chg_7d_{gauge}"] = fri - d.reindex(out.index - pd.Timedelta(days=7)).values
    return out.reindex(index)


def proxy_forecast_min(daily: pd.Series, index: pd.DatetimeIndex,
                       horizon: int = C.FORECAST_HORIZON_DAYS,
                       phi: float = C.PROXY_TREND_DAMPING) -> pd.Series:
    """Persistence + damped-trend proxy for the min stage over the next ``horizon`` days.

    fcst_min = min_{h=1..H} [ s_t + phi * slope7 * h ],  slope7 = (s_t - s_{t-7}) / 7.
    Uses only daily stage observed on or before Friday t.
    """
    d = daily_calendar(daily)
    s_t = d.reindex(index)
    s_l = d.reindex(index - pd.Timedelta(days=7)).values
    slope = (s_t - s_l) / 7.0
    b = s_t + phi * slope * horizon
    fc = np.minimum(s_t, b)  # never above the current stage
    # Floors (point-in-time): capped 14-day fall, and not far below the record low to date.
    rec_low = d.expanding().min().reindex(index)
    floor = np.maximum(s_t - C.PROXY_MAX_DROP_FT, rec_low - C.PROXY_RECORD_MARGIN_FT)
    return np.maximum(fc, floor.where(floor.notna(), fc))


def realized_min_stage(daily: pd.Series, index: pd.DatetimeIndex,
                       horizon: int = C.FORECAST_HORIZON_DAYS, min_obs: int = 10) -> pd.Series:
    """Realised min daily stage over days t+1..t+horizon (NOT point-in-time; only used lagged)."""
    d = daily_calendar(daily)
    fwd = pd.concat([d.shift(-k) for k in range(1, horizon + 1)], axis=1)
    out = fwd.min(axis=1).where(fwd.notna().sum(axis=1) >= min_obs)
    return out.reindex(index)


def pit_bias_correct(fcst: pd.Series, realized: pd.Series, source: pd.Series,
                     window: int = C.FCST_CALIB_WINDOW_WEEKS, lag: int = C.FCST_CALIB_LAG_WEEKS,
                     min_pairs: int = C.FCST_CALIB_MIN_PAIRS) -> tuple[pd.Series, pd.Series]:
    """Subtract the trailing same-source mean forecast error, using only resolved weeks.

    Row t uses errors of weeks <= t - lag (a 14-day outcome is fully observed 2 weeks later,
    lag=3 adds a margin). Returns (corrected, bias_applied). Bias is 0 until min_pairs exist.
    """
    err = fcst - realized
    bias = pd.Series(0.0, index=fcst.index)
    for v in pd.unique(source.dropna()):
        e = err.where(source == v)
        b = e.shift(lag).rolling(window, min_periods=min_pairs).mean()
        m = source == v
        bias[m] = b[m].fillna(0.0)
    return fcst - bias, bias


def nws_forecast_min(fc: pd.DataFrame, index: pd.DatetimeIndex,
                     horizon: int = C.FORECAST_HORIZON_DAYS,
                     max_age_days: float = 4.0) -> pd.Series:
    """Min NWS-forecast stage over (t, t+horizon] from the latest issuance known by end of Friday t.

    ``fc`` has UTC-naive columns issued, valid, stage_ft. End of Friday (US Central)
    is taken as Saturday 05:00 UTC. If an issuance's horizon stops short of
    t+horizon, the remainder is extended from its last value with half its final
    1-day falling slope (rising tails are held flat). Weeks without a fresh
    issuance (<= max_age_days old) are NaN.
    """
    fc = fc.sort_values(["issued", "valid"])
    issues = fc["issued"].drop_duplicates().sort_values().values
    groups = {k: g for k, g in fc.groupby("issued")}
    out = pd.Series(np.nan, index=index)
    for t in index:
        cutoff = t + pd.Timedelta(hours=29)
        k = np.searchsorted(issues, np.datetime64(cutoff), side="right") - 1
        if k < 0:
            continue
        iss = pd.Timestamp(issues[k])
        if cutoff - iss > pd.Timedelta(days=max_age_days):
            continue
        g = groups[iss]
        end = cutoff + pd.Timedelta(days=horizon)
        win = g[(g["valid"] > cutoff) & (g["valid"] <= end)]
        if win.empty:
            continue
        vals = win["stage_ft"].values
        m = float(vals.min())
        last_valid = win["valid"].iloc[-1]
        remaining = (end - last_valid) / pd.Timedelta(days=1)
        if remaining > 1 and len(win) >= 2:
            dt = (win["valid"].iloc[-1] - win["valid"].iloc[0]) / pd.Timedelta(days=1)
            tail = win[win["valid"] >= last_valid - pd.Timedelta(days=1)]
            span = (tail["valid"].iloc[-1] - tail["valid"].iloc[0]) / pd.Timedelta(days=1)
            slope = (tail["stage_ft"].iloc[-1] - tail["stage_ft"].iloc[0]) / span if span > 0 else 0.0
            if dt > 0 and slope < 0:
                m = min(m, vals[-1] + 0.5 * slope * remaining)
        out[t] = m
    return out


def restriction_flags(stage_feats: pd.DataFrame) -> pd.DataFrame:
    """Navigation restriction proxy from stage thresholds in ``config.GAUGES``."""
    low = pd.Series(False, index=stage_feats.index)
    high = pd.Series(False, index=stage_feats.index)
    for g, meta in C.GAUGES.items():
        mn, mx = stage_feats.get(f"stage_min7_{g}"), stage_feats.get(f"stage_max7_{g}")
        if mn is not None:
            low |= (mn <= meta["low_ft"]).fillna(False)
        if mx is not None:
            high |= (mx >= meta["high_ft"]).fillna(False)
    return pd.DataFrame({"restriction_low": low.astype(int), "restriction_high": high.astype(int),
                         "restriction": (low | high).astype(int)})


# ---------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------
def _try(label: str, fn, errors: dict):
    try:
        return fn()
    except Exception as e:
        log.warning("fetch failed for %s: %s", label, e)
        errors[label] = f"{type(e).__name__}: {e}"
        return None


def _build(start: str, end: str | None, refresh: bool, synthetic: bool) -> pd.DataFrame:
    idx = weekly_index(start, end)
    raw_start = (pd.Timestamp(start) - pd.Timedelta(days=60)).strftime("%Y-%m-%d")
    errors: dict[str, str] = {}
    src: dict[str, str] = {}
    lag = C.PUB_LAG_DAYS
    parts = []
    get = (lambda label, fn: None) if synthetic else (lambda label, fn: _try(label, lambda: fn(refresh=refresh), errors))

    # --- barge rates --------------------------------------------------------
    rates = get("barge_rates", F.fetch_barge_rates)
    if rates is not None:
        parts.append(align_weekly(rates, lag["barge_rates"], idx))
        for c in C.RATE_COLUMNS:
            src[c] = f"real:{F.socrata_url('barge_rates')} (location={_ams_name(c)}; pub lag {lag['barge_rates']}d)"
    else:
        parts.append(S.weekly_rates(idx))
        src.update({c: "synthetic" for c in C.RATE_COLUMNS})
    spot = parts[-1]

    # --- forward barge rates (the market's own 1- and 3-month view) ---------
    for k in C.FORWARD_MONTHS:
        fw = get(f"fwd{k}_rates", lambda refresh=False, k=k: F.fetch_forward_rates(k, refresh=refresh))
        if fw is not None:
            parts.append(align_weekly(fw, lag["barge_rates"], idx))
            for c in C.FWD_RATE_COLUMNS[k]:
                src[c] = (f"real:{F.socrata_url(f'fwd{k}_rates')} ({k}-month forward quote, same Tuesday quote date "
                          f"as spot; pub lag {lag['barge_rates']}d)")
        else:
            parts.append(S.weekly_forward(spot, k))
            src.update({c: "synthetic" for c in C.FWD_RATE_COLUMNS[k]})

    # --- Gulf-interior grain price spreads (pricing bridge) -----------------
    sprd = get("price_spreads", F.fetch_price_spreads)
    if sprd is not None:
        parts.append(align_weekly(sprd, lag["price_spreads"], idx))
        for c, (com, org, _rc, _bu) in C.BRIDGE_PAIRS.items():
            src[c] = (f"real:{F.socrata_url('price_spreads')} ({com}, {C.SPREAD_DESTINATION} bid minus {org} bid, "
                      f"$/bu; Friday quote, pub lag {lag['price_spreads']}d)")
    else:
        parts.append(S.weekly_spreads(spot))
        src.update({c: "synthetic" for c in C.BRIDGE_PAIRS})

    # --- grain barge tons ---------------------------------------------------
    tons = get("grain_tons", F.fetch_grain_tons)
    if tons is not None:
        parts.append(align_weekly(tons[["barge_grain_tons"]], lag["grain_tons"], idx))
        src["barge_grain_tons"] = (f"real:{F.socrata_url('grain_tons')} (sum over {C.GRAIN_LOCKS}, all grains; "
                                   f"week ending Sat, pub lag {lag['grain_tons']}d)")
    else:
        parts.append(S.weekly_tons(idx).rename("barge_grain_tons").to_frame())
        src["barge_grain_tons"] = "synthetic"

    # --- export inspections -------------------------------------------------
    insp = get("inspections", F.fetch_inspections)
    if insp is not None:
        parts.append(align_weekly(insp, lag["inspections"], idx))
        src["export_inspections"] = (f"real:{F.socrata_url('inspections')} (corn+soybeans+wheat, all ports, metric tons; "
                                     f"week ending Thu, pub lag {lag['inspections']}d)")
        src["export_inspections_miss_gulf"] = f"real:{F.socrata_url('inspections')} (port=MISSISSIPPI R.)"
    else:
        parts.append(S.weekly_inspections(idx).rename("export_inspections").to_frame())
        src["export_inspections"] = "synthetic"

    # --- diesel ---------------------------------------------------------------
    dsl = get("diesel", F.fetch_diesel)
    if dsl is not None:
        parts.append(align_weekly(dsl, lag["diesel"], idx))
        src["diesel"] = (f"real:{F.socrata_url('diesel')} (region=Midwest = EIA PADD2 No.2 on-highway retail; "
                         f"Monday price, pub lag {lag['diesel']}d)")
    else:
        parts.append(S.weekly_diesel(idx).rename("diesel").to_frame())
        src["diesel"] = "synthetic"

    # --- empties --------------------------------------------------------------
    emp = get("barge_counts", F.fetch_empty_barges)
    if emp is not None:
        a = align_weekly(emp, lag["barge_counts"], idx)["empty_barges_upbound"]
        parts.append(a.rename("empty_barge_proxy").to_frame())
        src["empty_barge_proxy"] = (f"real:{F.socrata_url('barge_counts')} (upbound EMPTY barge count at {C.EMPTY_LOCKS}; "
                                    f"coverage starts 2005-08, NaN before; pub lag {lag['barge_counts']}d)")
    else:
        parts.append(S.weekly_empties(idx).rename("empty_barge_proxy").to_frame())
        src["empty_barge_proxy"] = "synthetic"

    # --- stage + forecasts -------------------------------------------------------
    stage_parts = []
    for g, meta in C.GAUGES.items():
        res = None if synthetic else _try(f"stage_{g}", lambda: F.fetch_stage(g, raw_start, refresh), errors)
        if res is not None:
            daily, s_src = res
            daily = daily[daily.index >= raw_start]
        else:
            daily, s_src = S.daily_stage(g, raw_start, str(idx[-1].date())), "synthetic"
        sf = stage_features(daily, g, idx)
        for c in sf.columns:
            src[c] = s_src
        proxy = proxy_forecast_min(daily, idx)
        sf[f"fcst_proxy_min_stage_{g}"] = proxy
        proxy_desc = (f"proxy:persistence+damped trend on {'synthetic' if s_src == 'synthetic' else 'observed'} daily stage, "
                      f"min_h(s_t + {C.PROXY_TREND_DAMPING}*slope7*h), h=1..{C.FORECAST_HORIZON_DAYS}")
        src[f"fcst_proxy_min_stage_{g}"] = proxy_desc
        nws = None
        if not synthetic:
            fc = _try(f"nws_fcst_{g}", lambda: F.fetch_nws_forecasts(meta["nws"], refresh=refresh), errors)
            if fc is not None:
                nws = nws_forecast_min(fc, idx)
        calib_desc = (f"; PIT bias-calibrated: minus trailing same-source mean error vs realised 14-day min "
                      f"({C.FCST_CALIB_WINDOW_WEEKS}w window, resolved weeks <= t-{C.FCST_CALIB_LAG_WEEKS}w). "
                      f"Uncalibrated values in fcst_raw_min_stage_{g}")
        realized = realized_min_stage(daily, idx)
        if nws is not None and nws.notna().any():
            raw = nws.combine_first(proxy)
            is_nws = nws.notna().astype(int)
            first = nws.first_valid_index().date()
            src[f"fcst_min_stage_{g}"] = (
                f"real:{C.IEM_HML_URL}?station={meta['nws']}&kind=forecasts (archived NWS HML forecasts, latest "
                f"issuance <= Fri 23:59 CT, min over next {C.FORECAST_HORIZON_DAYS}d) where fcst_is_nws_{g}=1 "
                f"(from {first}, {nws.notna().mean():.0%} of rows); otherwise {proxy_desc}{calib_desc}")
            src[f"fcst_is_nws_{g}"] = (f"derived:1 if the archived NWS forecast was available that week "
                                       f"(real forecasts start {first}), else 0 (proxy used)")
        else:
            raw = proxy
            is_nws = pd.Series(0, index=idx)
            src[f"fcst_min_stage_{g}"] = proxy_desc + calib_desc
            src[f"fcst_is_nws_{g}"] = "derived:always 0 (NWS archive unavailable; proxy used)"
        cal, _bias = pit_bias_correct(raw, realized, is_nws)
        sf[f"fcst_raw_min_stage_{g}"] = raw
        sf[f"fcst_min_stage_{g}"] = cal
        sf[f"fcst_is_nws_{g}"] = is_nws
        src[f"fcst_raw_min_stage_{g}"] = ("real:archived NWS forecast (fcst_is_nws=1) / " if nws is not None else "") + \
            f"{proxy_desc}; uncalibrated (level break at the NWS switch)"
        stage_parts.append(sf)
    stage_df = pd.concat(stage_parts, axis=1)
    parts.append(stage_df)

    panel = pd.concat(parts, axis=1).reindex(idx)
    panel.index.name = "week"

    rf = restriction_flags(stage_df)
    panel = panel.join(rf)
    any_syn_stage = any(src.get(f"stage_{g}") == "synthetic" for g in STAGE_GAUGES)
    thr = {g: (m["low_ft"], m["high_ft"]) for g, m in C.GAUGES.items()}
    desc = (f"proxy:stage thresholds (no USACE restriction feed): 1 if weekly min stage <= low or weekly max >= high "
            f"at any gauge; (low, high) ft = {thr}")
    for c in ("restriction", "restriction_low", "restriction_high"):
        src[c] = desc + (" [on synthetic stage]" if any_syn_stage else "")
    # Network supply reference: trailing 52-week 75th percentile of (already lagged) lock
    # grain tonnage = the "normal busy-week" volume the system must move.  Using the
    # realised weekly tonnage instead makes supply collapse exactly when droughts cut
    # capacity (tonnage is capacity-constrained), hiding congestion.
    panel["barge_supply_ref"] = panel["barge_grain_tons"].rolling(
        C.SUPPLY_REF_WINDOW_WEEKS, min_periods=8).quantile(C.SUPPLY_REF_QUANTILE)
    src["barge_supply_ref"] = (f"derived:trailing {C.SUPPLY_REF_WINDOW_WEEKS}-week "
                               f"{C.SUPPLY_REF_QUANTILE:.0%} quantile of barge_grain_tons (point-in-time; "
                               f"network supply input)")
    panel["ice_closure"] = ice_closure_flag(idx)
    src["ice_closure"] = (f"proxy:calendar ({C.ICE_CLOSURE_START[0]}/{C.ICE_CLOSURE_START[1]} - "
                          f"{C.ICE_CLOSURE_END[0]}/{C.ICE_CLOSURE_END[1]}, Upper Mississippi seasonal lock closure)")

    # Own-origin forward slope: log(forward / spot) at the target origin. Positive = the market
    # already quotes next month above today (a plain market feature, not a network output).
    for k in C.FORWARD_MONTHS:
        f_, s_ = panel[C.fwd_column(C.TARGET, k)], panel[C.TARGET]
        panel[f"fwd{k}_slope"] = np.log(f_.where(f_ > 0) / s_.where(s_ > 0))
        src[f"fwd{k}_slope"] = f"derived:log({C.fwd_column(C.TARGET, k)} / {C.TARGET})"

    # column order: contract first, then extras
    extras = [c for c in panel.columns if c not in CONTRACT_COLUMNS]
    panel = panel[CONTRACT_COLUMNS + sorted(extras)].astype(float)
    for c in ("restriction", "restriction_low", "restriction_high", "ice_closure") + tuple(
            f"fcst_is_nws_{g}" for g in STAGE_GAUGES):
        panel[c] = panel[c].fillna(0).astype(int)

    panel.attrs["sources"] = {c: src.get(c, "derived") for c in panel.columns}
    panel.attrs["units"] = {c: UNITS.get(c, "") for c in panel.columns}
    panel.attrs["pub_lag_days"] = dict(C.PUB_LAG_DAYS)
    panel.attrs["fetch_errors"] = errors
    panel.attrs["built_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    panel.attrs["notes"] = [
        "Row t = week ending Friday t; every value was public by end of Friday t (publication lags in pub_lag_days).",
        "Values are mapped to the first Friday on/after observation_date + lag and carried forward at most "
        f"{C.FFILL_LIMIT_WEEKS} weeks when a release is missing.",
        "Series are latest-vintage downloads (no revision history); AMS/EIA revisions are small but not modelled.",
        "Rates start 2004-01; empties start 2005-08; NWS forecast archive starts ~2013 (proxy before).",
        "Memphis/Cairo stage come from USACE CWMS (USGS publishes no 00065 series there).",
    ]
    return panel


def _ams_name(col: str) -> str:
    for o in C.ORIGINS.values():
        if o["column"] == col:
            return o["ams"]
    return col


def _save(panel: pd.DataFrame) -> None:
    C.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    panel.to_parquet(C.PANEL_PATH)
    meta = {k: panel.attrs.get(k) for k in ("sources", "units", "pub_lag_days", "fetch_errors", "built_at", "notes")}
    meta["coverage"] = coverage_table(panel).reset_index().to_dict(orient="records")
    F.write_json(C.SOURCES_PATH, meta)


def load_panel() -> pd.DataFrame:
    """Load the cached panel with attrs restored from sources.json."""
    import json
    panel = pd.read_parquet(C.PANEL_PATH)
    if C.SOURCES_PATH.exists():
        meta = json.loads(C.SOURCES_PATH.read_text())
        for k in ("sources", "units", "pub_lag_days", "fetch_errors", "built_at", "notes"):
            if k in meta:
                panel.attrs[k] = meta[k]
    panel.index = pd.DatetimeIndex(panel.index, freq=C.WEEK_FREQ, name="week")
    return panel


def build_panel(start: str = C.DEFAULT_START, end: str | None = None, refresh: bool = False,
                synthetic: bool = False, save: bool = True, verbose: bool = True,
                rebuild: bool = False) -> pd.DataFrame:
    """Build (or load cached) point-in-time weekly panel.

    Parameters
    ----------
    start, end : date strings; the panel covers week-ending Fridays in [start, end]
        (end defaults to the last Friday on or before today).
    refresh : re-download raw data (otherwise data/raw/ caches are reused) and rebuild.
    rebuild : rebuild panel.parquet from the data/raw/ caches without re-downloading.
    synthetic : force all-synthetic data (offline tests); never cached.
    save : write data/processed/panel.parquet and sources.json.
    """
    if not (refresh or rebuild) and not synthetic and C.PANEL_PATH.exists():
        panel = load_panel()
        want = weekly_index(start, end)
        if panel.index.min() <= want.min() and panel.index.max() >= want.max():
            out = panel.loc[want.min():want.max()].copy()
            out.attrs = panel.attrs
            out.index = pd.DatetimeIndex(out.index, freq=C.WEEK_FREQ, name="week")
            return out
    panel = _build(C.DEFAULT_START if not synthetic else start, None if not synthetic else end, refresh, synthetic)
    if save and not synthetic:
        _save(panel)
        if verbose:
            print_summary(panel)
    want = weekly_index(start, end)
    out = panel.loc[want.min():want.max()].copy()
    out.attrs = panel.attrs
    out.index = pd.DatetimeIndex(out.index, freq=C.WEEK_FREQ, name="week")
    return out


def coverage_table(panel: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for c in panel.columns:
        s = panel[c]
        fv, lv = s.first_valid_index(), s.last_valid_index()
        src = panel.attrs.get("sources", {}).get(c, "")
        kind = src.split(":")[0] if src else ""
        rows.append({"column": c, "kind": kind, "first": None if fv is None else str(fv.date()),
                     "last": None if lv is None else str(lv.date()), "non_null_pct": round(100 * s.notna().mean(), 1),
                     "mean": round(float(s.mean()), 3) if s.notna().any() else None})
    return pd.DataFrame(rows).set_index("column")


def print_summary(panel: pd.DataFrame) -> None:
    print(f"Panel: {len(panel)} weeks {panel.index.min().date()} .. {panel.index.max().date()}, "
          f"{panel.shape[1]} columns -> {C.PANEL_PATH}")
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        print(coverage_table(panel).to_string())
    errs = panel.attrs.get("fetch_errors") or {}
    if errs:
        print("Fetch errors (synthetic/proxy substituted):")
        for k, v in errs.items():
            print(f"  {k}: {v}")

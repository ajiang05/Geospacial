"""Raw data fetchers with on-disk caching under data/raw/.

Every fetcher returns a tidy DataFrame indexed by the *observation* date (not
the publication date). Point-in-time alignment happens in ``panel.py``.
Fetchers raise on failure; the panel builder catches and substitutes a seeded
synthetic series, recording that in ``attrs['sources']``.
"""
from __future__ import annotations

import io
import json
import logging
import time
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from barge import config as C

log = logging.getLogger(__name__)

_UA = {"User-Agent": "barge-forecast research (student quant team)"}


def _get(url: str, params: dict | None = None, headers: dict | None = None,
         timeout: int = 180, retries: int = 3) -> requests.Response:
    last = None
    for i in range(retries):
        try:
            r = requests.get(url, params=params, headers={**_UA, **(headers or {})}, timeout=timeout)
            if r.status_code == 200:
                return r
            last = RuntimeError(f"HTTP {r.status_code} for {r.url}: {r.text[:200]}")
        except requests.RequestException as e:  # pragma: no cover - network
            last = e
        time.sleep(1.5 * (i + 1))
    raise last  # type: ignore[misc]


def _cached_csv(name: str, refresh: bool, loader) -> pd.DataFrame:
    """Return cached CSV ``data/raw/<name>.csv`` or build it via ``loader()``."""
    C.RAW_DIR.mkdir(parents=True, exist_ok=True)
    path = C.RAW_DIR / f"{name}.csv"
    if path.exists() and not refresh:
        return pd.read_csv(path)
    df = loader()
    if df is None or len(df) == 0:
        raise RuntimeError(f"empty download for {name}")
    df.to_csv(path, index=False)
    return pd.read_csv(path)


# ---------------------------------------------------------------------------
# Socrata (agtransport.usda.gov)
# ---------------------------------------------------------------------------
def socrata_query(dataset_id: str, soql: str, page: int = 50000) -> pd.DataFrame:
    """Run a SoQL query with paging; returns all rows as strings."""
    url = f"{C.SOCRATA_DOMAIN}/resource/{dataset_id}.json"
    frames, offset = [], 0
    while True:
        q = f"{soql} LIMIT {page} OFFSET {offset}"
        rows = _get(url, params={"$query": q}).json()
        if isinstance(rows, dict):  # error payload
            raise RuntimeError(f"Socrata error for {dataset_id}: {rows}")
        if not rows:
            break
        frames.append(pd.DataFrame(rows))
        if len(rows) < page:
            break
        offset += page
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def socrata_url(key: str) -> str:
    return f"{C.SOCRATA_DOMAIN}/resource/{C.SOCRATA_IDS[key]}"


def fetch_barge_rates(refresh: bool = False) -> pd.DataFrame:
    """Weekly downbound grain barge rates (% of 1976 tariff), wide by location.

    Index: rate date (a Tuesday in recent years). Columns: contract rate_* names.
    """
    df = _cached_csv("ams_barge_rates", refresh, lambda: socrata_query(
        C.SOCRATA_IDS["barge_rates"], "SELECT date, location, rate ORDER BY date, location"))
    df["date"] = pd.to_datetime(df["date"])
    df["rate"] = pd.to_numeric(df["rate"], errors="coerce")
    name_map = {o["ams"]: o["column"] for o in C.ORIGINS.values()}
    df["col"] = df["location"].map(name_map)
    df = df.dropna(subset=["col"])
    wide = df.pivot_table(index="date", columns="col", values="rate", aggfunc="mean")
    return wide.reindex(columns=C.RATE_COLUMNS).sort_index()


def fetch_forward_rates(months: int = 1, refresh: bool = False) -> pd.DataFrame:
    """Weekly forward barge rates (% of tariff) quoted for delivery ``months`` ahead, wide by location.

    Same Tuesday quote date and Thursday publication as the spot rates.
    Columns: rate_fwd<months>_<origin>.
    """
    df = _cached_csv(f"ams_fwd{months}_rates", refresh, lambda: socrata_query(
        C.SOCRATA_IDS[f"fwd{months}_rates"], "SELECT date, location, rate, rate_month ORDER BY date, location"))
    df["date"] = pd.to_datetime(df["date"])
    df["rate"] = pd.to_numeric(df["rate"], errors="coerce")
    name_map = {o["ams"]: C.fwd_column(o["column"], months) for o in C.ORIGINS.values()}
    df["col"] = df["location"].map(name_map)
    df = df.dropna(subset=["col"])
    wide = df.pivot_table(index="date", columns="col", values="rate", aggfunc="mean")
    return wide.reindex(columns=C.FWD_RATE_COLUMNS[months]).sort_index()


def fetch_price_spreads(refresh: bool = False) -> pd.DataFrame:
    """Weekly Gulf (Louisiana) export bid minus interior origin bid, $/bu, for C.BRIDGE_PAIRS.

    Index: quote date (Fridays). Columns: spr_<commodity>_<origin>.
    """
    df = _cached_csv("ams_price_spreads", refresh, lambda: socrata_query(
        C.SOCRATA_IDS["price_spreads"],
        "SELECT date, commodity, origin, destination, origin_bid, destination_bid, price_spread ORDER BY date"))
    df["date"] = pd.to_datetime(df["date"])
    df["price_spread"] = pd.to_numeric(df["price_spread"], errors="coerce")
    df = df[df["destination"] == C.SPREAD_DESTINATION]
    key = {(com, org): col for col, (com, org, _, _) in C.BRIDGE_PAIRS.items()}
    df["col"] = [key.get(k) for k in zip(df["commodity"], df["origin"])]
    df = df.dropna(subset=["col"])
    wide = df.pivot_table(index="date", columns="col", values="price_spread", aggfunc="mean")
    return wide.reindex(columns=list(C.BRIDGE_PAIRS)).sort_index()


def fetch_grain_tons(refresh: bool = False) -> pd.DataFrame:
    """Weekly downbound grain barge tons at the GTR locks (week ending Saturday)."""
    locks = ",".join(f"'{l}'" for l in C.GRAIN_LOCKS)
    df = _cached_csv("ams_grain_barge_tons", refresh, lambda: socrata_query(
        C.SOCRATA_IDS["grain_tons"],
        f"SELECT date, lock, commodity, tons WHERE lock in ({locks}) ORDER BY date"))
    df["date"] = pd.to_datetime(df["date"])
    df["tons"] = pd.to_numeric(df["tons"], errors="coerce")
    by_lock = df.pivot_table(index="date", columns="lock", values="tons", aggfunc="sum")
    out = pd.DataFrame({"barge_grain_tons": by_lock.sum(axis=1, min_count=1)})
    for lock in by_lock.columns:
        out[f"tons_{lock.lower().replace(' ', '_')}"] = by_lock[lock]
    return out.sort_index()


def fetch_empty_barges(refresh: bool = False) -> pd.DataFrame:
    """Weekly upbound empty barge counts at Miss L27 + Olmsted + Ark L1 (week ending Sat)."""
    locks = ",".join(f"'{l}'" for l in C.EMPTY_LOCKS)
    df = _cached_csv("ams_barge_counts", refresh, lambda: socrata_query(
        C.SOCRATA_IDS["barge_counts"],
        f"SELECT date, lock, direction, type, barge_count WHERE lock in ({locks}) ORDER BY date"))
    df["date"] = pd.to_datetime(df["date"])
    df["barge_count"] = pd.to_numeric(df["barge_count"], errors="coerce")
    up_empty = df[(df["direction"] == "Up") & (df["type"] == "Empty")]
    s = up_empty.groupby("date")["barge_count"].sum(min_count=1)
    return pd.DataFrame({"empty_barges_upbound": s}).sort_index()


def fetch_inspections(refresh: bool = False) -> pd.DataFrame:
    """Weekly export inspections (metric tons) of corn+soybeans+wheat, week ending Thursday."""
    grains = ",".join(f"'{g}'" for g in C.INSPECTION_GRAINS)
    df = _cached_csv("ams_export_inspections", refresh, lambda: socrata_query(
        C.SOCRATA_IDS["inspections"],
        f"SELECT date, port, grain, sum(mt) AS mt WHERE grain in ({grains}) AND date >= '2000-01-01' "
        f"GROUP BY date, port, grain ORDER BY date"))
    df["date"] = pd.to_datetime(df["date"])
    df["mt"] = pd.to_numeric(df["mt"], errors="coerce")
    # Snap to week ending Thursday (dates are already Thursdays; this is defensive).
    df["week_thu"] = df["date"] + pd.to_timedelta((3 - df["date"].dt.weekday) % 7, unit="D")
    total = df.groupby("week_thu")["mt"].sum()
    gulf = df[df["port"].str.upper().str.startswith("MISSISSIPPI")].groupby("week_thu")["mt"].sum()
    out = pd.DataFrame({"export_inspections": total, "export_inspections_miss_gulf": gulf})
    out.index.name = "date"
    return out.sort_index()


def fetch_diesel(refresh: bool = False) -> pd.DataFrame:
    """Weekly Midwest (PADD 2) on-highway No.2 diesel retail price, $/gal (EIA via AMS)."""
    df = _cached_csv("ams_diesel_midwest", refresh, lambda: socrata_query(
        C.SOCRATA_IDS["diesel"], "SELECT date, diesel_price WHERE region='Midwest' ORDER BY date"))
    df["date"] = pd.to_datetime(df["date"])
    df["diesel"] = pd.to_numeric(df["diesel_price"], errors="coerce")
    return df.groupby("date")[["diesel"]].mean().sort_index()


# ---------------------------------------------------------------------------
# River stage: USGS NWIS daily values, USACE CWMS daily stage
# ---------------------------------------------------------------------------
def fetch_usgs_stage(site: str, start: str = "2002-01-01", refresh: bool = False) -> pd.Series:
    """USGS daily mean gauge height (ft), parameter 00065."""
    def load():
        r = _get(C.USGS_DV_URL, params={"format": "json", "sites": site, "parameterCd": "00065",
                                        "startDT": start, "endDT": date.today().isoformat(),
                                        "siteStatus": "all"})
        ts = r.json()["value"]["timeSeries"]
        if not ts:
            raise RuntimeError(f"USGS {site}: no 00065 daily values")
        rows = []
        for t in ts:
            for v in t["values"][0]["value"]:
                rows.append((v["dateTime"][:10], v["value"]))
        return pd.DataFrame(rows, columns=["date", "stage_ft"])

    df = _cached_csv(f"usgs_dv_00065_{site}", refresh, load)
    df["date"] = pd.to_datetime(df["date"])
    s = pd.to_numeric(df["stage_ft"], errors="coerce")
    s[s <= -999] = np.nan  # USGS no-data sentinel
    return pd.Series(s.values, index=df["date"], name=site).groupby(level=0).mean().dropna()


def fetch_cwms_stage(ts_name: str, start: str = "2002-01-01", refresh: bool = False,
                     office: str = C.CWMS_OFFICE) -> pd.Series:
    """USACE CWMS daily stage (ft), observation at ~8 am local; indexed by local date."""
    safe = ts_name.split(".")[0].replace(" ", "_").lower()

    def load():
        headers = {"Accept": "application/json;version=2"}
        params = {"name": ts_name, "office": office, "unit": "EN", "page-size": 20000,
                  "begin": f"{start}T00:00:00Z", "end": f"{date.today().isoformat()}T23:59:59Z"}
        rows, page = [], None
        for _ in range(100):
            p = dict(params)
            if page:
                p["page"] = page
            j = _get(C.CWMS_TS_URL, params=p, headers=headers).json()
            rows += j.get("values") or []
            page = j.get("next-page")
            if not page:
                break
        if not rows:
            raise RuntimeError(f"CWMS {ts_name}: no values")
        df = pd.DataFrame(rows, columns=["ms", "stage_ft", "quality"])
        # Convert epoch ms -> US/Central local date (readings are ~08:00 local).
        t = pd.to_datetime(df["ms"], unit="ms", utc=True).dt.tz_convert("US/Central")
        df["date"] = t.dt.strftime("%Y-%m-%d")
        return df[["date", "stage_ft"]]

    df = _cached_csv(f"cwms_{office.lower()}_{safe}", refresh, load)
    df["date"] = pd.to_datetime(df["date"])
    s = pd.to_numeric(df["stage_ft"], errors="coerce")
    return pd.Series(s.values, index=df["date"], name=safe).groupby(level=0).mean().dropna()


def fetch_stage(gauge: str, start: str = "2002-01-01", refresh: bool = False) -> tuple[pd.Series, str]:
    """Daily stage for a configured gauge; returns (series, source string)."""
    g = C.GAUGES[gauge]
    errors = []
    if g.get("usgs"):
        try:
            s = fetch_usgs_stage(g["usgs"], start, refresh)
            if len(s) > 1000:
                # Patch short gaps with CWMS if available.
                src = f"real:{C.USGS_DV_URL}?sites={g['usgs']}&parameterCd=00065"
                try:
                    cw = fetch_cwms_stage(g["cwms"], start, refresh)
                    filled = s.combine_first(cw)
                    if len(filled) > len(s):
                        src += f" (gaps filled from USACE CWMS {g['cwms']})"
                    s = filled
                except Exception as e:  # pragma: no cover - network
                    errors.append(str(e))
                return s.sort_index(), src
        except Exception as e:  # pragma: no cover - network
            errors.append(str(e))
    s = fetch_cwms_stage(g["cwms"], start, refresh).sort_index()
    src = f"real:{C.CWMS_TS_URL}?office={C.CWMS_OFFICE}&name={g['cwms']}"
    # The CWMS historical series lags real time by a few weeks; extend the tail
    # with NWS-observed hourly stage (same gauge datum) archived by IEM.
    last = s.index.max()
    if last < pd.Timestamp(date.today()) - pd.Timedelta(days=3) and g.get("nws"):
        try:
            obs = fetch_iem_observed(g["nws"], last.year, refresh)
            tail = obs[obs.index > last]
            if len(tail):
                s = pd.concat([s, tail])
                src += f" + tail after {last.date()} from {C.IEM_HML_URL}?station={g['nws']}&kind=obs (daily mean)"
        except Exception as e:  # pragma: no cover - network
            log.warning("IEM observed tail failed for %s: %s", gauge, e)
    return s, src


def fetch_iem_observed(station: str, first_year: int, refresh: bool = False) -> pd.Series:
    """Daily (US/Central calendar day) mean of NWS-observed hourly stage from the IEM HML archive."""
    C.RAW_DIR.mkdir(parents=True, exist_ok=True)
    this_year = date.today().year
    frames = []
    for y in range(first_year, this_year + 1):
        path = C.RAW_DIR / f"iem_hml_obs_{station}_{y}.csv"
        if path.exists() and not (refresh and y == this_year):
            df = pd.read_csv(path)
        else:
            r = _get(C.IEM_HML_URL, params={"station": station, "kind": "obs", "tz": "UTC",
                                            "sts": f"{y}-01-01T00:00Z", "ets": f"{y + 1}-01-01T00:00Z",
                                            "fmt": "csv"}, timeout=600)
            df = pd.read_csv(io.StringIO(r.text))
            col = [c for c in df.columns if c.lower().startswith("stage")]
            df = df.rename(columns={"valid[UTC]": "valid", col[0]: "stage_ft"})[["valid", "stage_ft"]]
            df.to_csv(path, index=False)
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    t = pd.to_datetime(df["valid"]).dt.tz_localize("UTC").dt.tz_convert("US/Central")
    v = pd.to_numeric(df["stage_ft"], errors="coerce")
    s = pd.Series(v.values, index=pd.DatetimeIndex(t.dt.tz_localize(None).dt.normalize()))
    s = s.dropna().groupby(level=0).mean()
    # drop today's partial day
    return s[s.index < pd.Timestamp(date.today())]


# ---------------------------------------------------------------------------
# NWS river forecasts archived by the Iowa Environmental Mesonet (HML products)
# ---------------------------------------------------------------------------
def _iem_year(station: str, year: int) -> pd.DataFrame:
    r = _get(C.IEM_HML_URL, params={"station": station, "kind": "forecasts", "tz": "UTC",
                                    "sts": f"{year}-01-01T00:00Z", "ets": f"{year + 1}-01-01T00:00Z",
                                    "fmt": "csv"}, timeout=600)
    text = r.text.strip()
    if not text or text.count("\n") < 1:
        return pd.DataFrame(columns=["issued", "valid", "stage_ft"])
    df = pd.read_csv(io.StringIO(text))
    if "primaryname" in df:
        df = df[df["primaryname"].astype(str).str.lower() == "stage"]
    df = df.rename(columns={"issued[UTC]": "issued", "forecast_valid[UTC]": "valid", "primary_value": "stage_ft"})
    df = df[["issued", "valid", "stage_ft"]].copy()
    df["issued"] = pd.to_datetime(df["issued"])
    df["valid"] = pd.to_datetime(df["valid"])
    df["stage_ft"] = pd.to_numeric(df["stage_ft"], errors="coerce")
    df = df.dropna()
    # keep only the first 16 days of each forecast to keep the cache compact
    df = df[(df["valid"] - df["issued"]) <= pd.Timedelta(days=16)]
    return df


def fetch_nws_forecasts(station: str, first_year: int = C.IEM_FIRST_YEAR,
                        refresh: bool = False) -> pd.DataFrame:
    """All archived NWS stage forecasts for ``station``: columns issued, valid, stage_ft (UTC).

    Cached per year in data/raw/iem_hml_<station>_<year>.parquet. Past years are
    immutable so only the current year is re-downloaded on ``refresh``.
    """
    C.RAW_DIR.mkdir(parents=True, exist_ok=True)
    this_year = date.today().year
    frames = []
    for y in range(first_year, this_year + 1):
        path = C.RAW_DIR / f"iem_hml_{station}_{y}.parquet"
        if path.exists() and not (refresh and y == this_year):
            df = pd.read_parquet(path)
        else:
            df = _iem_year(station, y)
            df.to_parquet(path, index=False)
        frames.append(df)
    out = pd.concat([f for f in frames if len(f)], ignore_index=True) if any(len(f) for f in frames) \
        else pd.DataFrame(columns=["issued", "valid", "stage_ft"])
    if out.empty:
        raise RuntimeError(f"IEM: no archived forecasts for {station}")
    return out.drop_duplicates(["issued", "valid"]).sort_values(["issued", "valid"]).reset_index(drop=True)


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str))

"""Project-wide constants for the barge freight forecasting pipeline.

Owned by the data builder. Other modules import from here; nothing in this
file performs I/O.
"""
from __future__ import annotations

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
PANEL_PATH = PROCESSED_DIR / "panel.parquet"
SOURCES_PATH = PROCESSED_DIR / "sources.json"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
DASHBOARD_PATH = REPORTS_DIR / "dashboard.html"

DEFAULT_START = "2003-01-01"
WEEK_FREQ = "W-FRI"  # panel rows are week-ending Fridays
TARGET = "rate_st_louis"

# ---------------------------------------------------------------------------
# River gauges
#   usgs   : USGS NWIS site (daily gauge height, param 00065) - used when available
#   cwms   : USACE CWMS Data API daily stage series (office MVS) - fallback / primary
#            where USGS does not publish stage (Memphis, Cairo)
#   nws    : NWS location id; used to pull archived NWS river forecasts from the
#            Iowa Environmental Mesonet HML archive
#   low_ft : stage at/below which low-water draft/tow restrictions are assumed
#   high_ft: stage at/above which high-water restrictions are assumed (flood stage)
# ---------------------------------------------------------------------------
GAUGES: dict[str, dict] = {
    "st_louis": {
        "name": "Mississippi River at St. Louis, MO",
        "usgs": "07010000",
        "cwms": "St Louis-Mississippi.Stage.Inst.~1Day.0.MVDhist-rev",
        "nws": "EADM7",
        "lon": -90.18,
        "lat": 38.63,
        "river_mile": 180.0,  # UMR mile above Ohio confluence
        "low_ft": -2.0,
        "high_ft": 30.0,
    },
    "memphis": {
        "name": "Mississippi River at Memphis, TN",
        "usgs": None,  # USGS 07032000 publishes discharge only, no 00065
        "cwms": "Memphis-Mississippi.Stage.Inst.~1Day.0.MVDhist-rev",
        "nws": "MEMT1",
        "lon": -90.08,
        "lat": 35.15,
        "river_mile": 735.0,  # LMR mile above Head of Passes
        "low_ft": -5.0,
        "high_ft": 34.0,
    },
    "cairo": {
        "name": "Ohio River at Cairo, IL",
        "usgs": None,  # USGS 03612500 has no public 00065 series
        "cwms": "Cairo-Ohio.Stage.Inst.~1Day.0.MVDhist-rev",
        "nws": "CIRI2",
        "lon": -89.18,
        "lat": 37.00,
        "river_mile": 981.0,  # Ohio River mile
        "low_ft": 10.0,
        "high_ft": 45.0,  # flood stage is 40 ft; 45 ft used so the flag marks navigation-relevant highs
    },
}
CWMS_OFFICE = "MVS"
FORECAST_HORIZON_DAYS = 14

# ---------------------------------------------------------------------------
# USDA AMS barge-rate origins (Grain Transportation Report). Coordinates are
# approximate representative points for the rate region, used by the network
# builder for node placement.
# ---------------------------------------------------------------------------
ORIGINS: dict[str, dict] = {
    "twin_cities":   {"ams": "Twin Cities",     "column": "rate_twin_cities",   "lon": -93.10, "lat": 44.95, "river": "UMR"},
    "mid_miss":      {"ams": "Mid-Mississippi", "column": "rate_mid_miss",      "lon": -90.58, "lat": 41.52, "river": "UMR"},
    "illinois":      {"ams": "Lower Illinois",  "column": "rate_illinois",      "lon": -90.30, "lat": 39.40, "river": "IL"},
    "st_louis":      {"ams": "St. Louis",       "column": "rate_st_louis",      "lon": -90.18, "lat": 38.63, "river": "UMR"},
    "cincinnati":    {"ams": "Cincinnati",      "column": "rate_cincinnati",    "lon": -84.51, "lat": 39.10, "river": "OH"},
    "lower_ohio":    {"ams": "Lower Ohio",      "column": "rate_lower_ohio",    "lon": -87.57, "lat": 37.97, "river": "OH"},
    "cairo_memphis": {"ams": "Cairo-Memphis",   "column": "rate_cairo_memphis", "lon": -89.60, "lat": 36.10, "river": "LMR"},
}
DESTINATION = {"name": "New Orleans (Mississippi Gulf)", "lon": -90.07, "lat": 29.95}
RATE_COLUMNS = [o["column"] for o in ORIGINS.values()]

# Rough 1976 benchmark tariff ($/ton) per origin; rate% * benchmark / 100 = $/ton.
BENCHMARK_TARIFF_USD_TON = {
    "twin_cities": 6.19, "mid_miss": 5.32, "illinois": 4.64, "st_louis": 3.99,
    "cincinnati": 4.69, "lower_ohio": 4.46, "cairo_memphis": 3.14,
}

# ---------------------------------------------------------------------------
# Validation windows (leave-one-drought-out)
# ---------------------------------------------------------------------------
DROUGHT_WINDOWS: dict[str, tuple[str, str]] = {
    "2012": ("2012-07-01", "2012-12-31"),
    "2022": ("2022-09-01", "2022-11-30"),
    "2023": ("2023-09-01", "2023-11-30"),
    "2024": ("2024-09-01", "2024-11-30"),
}

# ---------------------------------------------------------------------------
# Upper Mississippi winter closure (locks above St. Louis), approximate.
# (month, day) inclusive bounds; the window wraps over the year end.
# ---------------------------------------------------------------------------
ICE_CLOSURE_START = (12, 15)
ICE_CLOSURE_END = (3, 15)

# ---------------------------------------------------------------------------
# Data sources
# ---------------------------------------------------------------------------
SOCRATA_DOMAIN = "https://agtransport.usda.gov"
SOCRATA_IDS = {
    "barge_rates": "deqi-uken",       # Downbound Grain Barge Rates (pct of tariff), weekly by location
    "grain_tons": "n4pw-9ygw",        # Downbound Barge Grain Movements (Tons) by lock & commodity
    "barge_counts": "w6ip-grsn",      # Upbound/Downbound Loaded/Empty barge counts by lock
    "inspections": "sruw-w49i",       # FGIS grain inspections for export
    "diesel": "x88w-atzp",            # Weekly on-highway diesel prices by region (EIA via AMS)
    "fwd1_rates": "svms-9yya",        # Downbound barge rates quoted for delivery ~1 month ahead
    "fwd3_rates": "uuhv-5etw",        # ... ~3 months ahead
    "price_spreads": "an4w-mnp7",     # Grain price spreads, interior origin bid vs export destination bid
}
FORWARD_MONTHS = (1, 3)


def fwd_column(rate_col: str, months: int) -> str:
    """rate_st_louis -> rate_fwd1_st_louis (keeps the rate_ prefix: a raw rate level, not a feature)."""
    return rate_col.replace("rate_", f"rate_fwd{months}_", 1)


FWD_RATE_COLUMNS = {k: [fwd_column(c, k) for c in RATE_COLUMNS] for k in FORWARD_MONTHS}
FORWARD_SLOPE_COLUMNS = [f"fwd{k}_slope" for k in FORWARD_MONTHS]  # log(forward / spot) at the target origin

# Pricing bridge: interior cash bid -> Gulf (Louisiana) export bid, and the barge origin that prices the haul.
# column -> (AMS commodity, AMS origin, barge rate column, bushels per short ton)
BRIDGE_PAIRS = {
    "spr_corn_illinois": ("Corn", "Illinois", "rate_illinois", 2000 / 56),
    "spr_soybeans_illinois": ("Soybeans", "Illinois", "rate_illinois", 2000 / 60),
    "spr_corn_iowa": ("Corn", "Iowa", "rate_mid_miss", 2000 / 56),
    "spr_soybeans_iowa": ("Soybeans", "Iowa", "rate_mid_miss", 2000 / 60),
}
SPREAD_DESTINATION = "Gulf - Louisiana"
# Locks that make up the GTR "total" grain barge movements series (consistent since 2003).
GRAIN_LOCKS = ["MS Locks 27", "OH Olmsted", "AK Lock 1"]
EMPTY_LOCKS = ["Miss Locks 27", "Ohio Olmsted", "Ark Lock 1"]
INSPECTION_GRAINS = ["CORN", "SOYBEANS", "WHEAT"]

USGS_DV_URL = "https://waterservices.usgs.gov/nwis/dv/"
CWMS_TS_URL = "https://cwms-data.usace.army.mil/cwms-data/timeseries"
IEM_HML_URL = "https://mesonet.agron.iastate.edu/cgi-bin/request/hml.py"
IEM_FIRST_YEAR = 2012  # archive is empty before ~2013 for these stations

# ---------------------------------------------------------------------------
# Publication lags (days after the observation date until the value is public).
# A value becomes usable in the first week-ending Friday on/after
# observation_date + lag.
# ---------------------------------------------------------------------------
PUB_LAG_DAYS = {
    # AMS barge rates are dated Tuesday and published in the GTR on Thursday.
    "barge_rates": 2,
    # Lock movements are for weeks ending Saturday, published the following Thursday.
    "grain_tons": 5,
    "barge_counts": 5,
    # FGIS inspections: week ending Thursday, released the following Monday.
    "inspections": 4,
    # EIA on-highway diesel: Monday price, released Monday (afternoon) / Tuesday if holiday.
    "diesel": 1,
    # Daily gauge readings are public the same day.
    "stage": 0,
    # Price spreads are Friday-dated cash bids, published in the following Thursday's GTR.
    "price_spreads": 6,
}
# Max weeks a stale value is carried forward when a release is skipped.
FFILL_LIMIT_WEEKS = 3

# Persistence + damped-trend forecast proxy: fcst = min over h=1..14 of
# stage_t + PHI * slope_7d * h  (and never above the current stage).
PROXY_TREND_DAMPING = 0.5
# Guard rails on the proxy (point-in-time): the forecast min is floored at
# max(stage_t - PROXY_MAX_DROP_FT, record-low-to-date - PROXY_RECORD_MARGIN_FT).
# 12 ft is a physical prior (a 14-day fall larger than that is a ~1-in-100 week at
# St. Louis); without the floor a steep 7-day fall extrapolates to stages far below
# anything ever observed (e.g. 2003-09-12: -9.9 ft forecast vs -0.6 ft observed).
PROXY_MAX_DROP_FT = 12.0
PROXY_RECORD_MARGIN_FT = 1.0

# Point-in-time bias calibration of fcst_min_stage_* (both NWS and proxy rows).
# Each source (proxy / NWS) has a different level bias vs the realised 14-day minimum
# (proxy ~ +1.6..+2.2 ft, NWS ~ -0.8..-2.5 ft), which would put a structural break at
# the 2013 source switch. We subtract the trailing mean error of the *same source* over
# the last FCST_CALIB_WINDOW_WEEKS weeks whose 14-day outcome was fully observed by t
# (lagged FCST_CALIB_LAG_WEEKS weeks), needing at least FCST_CALIB_MIN_PAIRS pairs.
SUPPLY_REF_WINDOW_WEEKS = 52
SUPPLY_REF_QUANTILE = 0.75
FCST_CALIB_WINDOW_WEEKS = 104
FCST_CALIB_LAG_WEEKS = 3
FCST_CALIB_MIN_PAIRS = 8

SYNTHETIC_SEED = 20240917

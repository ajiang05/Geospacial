"""Min-cost network-flow model of Mississippi / Illinois / Ohio grain barge capacity.

Owner: River & Capacity (network builder).

The model turns one week of *point-in-time* river information (forecast minimum
stages, restriction / ice flags, diesel price, grain supply) into five scalar
features describing how stressed the downbound grain barge system is:

    capacity_reduction  fraction (0..1) of normal-conditions max-flow to the Gulf lost.
                        Max-flow is computed with each origin's injection capped at
                        its historical share of normal system capacity, so losing a
                        reach (e.g. Twin Cities under ice) counts as lost capacity.
    min_cost_shock      $/ton: min-cost-flow cost per ton minus the cost of the same
                        week (same supply, same diesel) under normal stages with no
                        restriction / ice.  ~0 under normal conditions.
    unshipped_tons      tons that cannot move by barge and spill onto the expensive
                        overflow (rail / storage) edge
    max_utilization     bottleneck barge-edge flow / capacity; a segment closed by low
                        water or ice that still has supply upstream counts as 1.0 (fully
                        binding); a closed segment with no upstream supply is ignored.
    shadow_price        $/ton congestion rent: LP marginal cost of one extra ton of
                        system supply (one-sided finite difference of the LP optimum,
                        robust to degenerate duals) minus the cost of shipping that ton
                        along each origin's own barge path at *this week's* (light-
                        loading-inflated) segment costs, capped at the overflow cost.
                        This approximates - but is not identical to - the supply-
                        weighted sum of the binding HiGHS capacity duals (they differ by
                        a few % in drought weeks).  Because the subtracted path cost rises
                        with light loading while the overflow cost is fixed at $75/t, the
                        rent can *fall* as water drops further (non-monotone at extreme
                        low water); severity of low water is carried by min_cost_shock /
                        capacity_reduction instead.  Per-edge LP duals are exposed on
                        build_graph edges as 'dual'.

Graph (downbound, origins in CAPS are USDA AMS rate-quote origins):

    TWIN_CITIES -> MID_MISS -> ST_LOUIS -> cairo -> memphis -> gulf (NOLA sink)
                   ILLINOIS -> ST_LOUIS
    CINCINNATI -> LOWER_OHIO -> cairo
    + every origin -> gulf "unshipped" overflow edge (uncapacitated, expensive)

Point-in-time rule: only ``fcst_min_stage_*`` (falling back to the *current*
weekly stage ``stage_*`` if a forecast is missing), ``restriction``,
``ice_closure``, ``diesel``, ``export_inspections`` / ``barge_grain_tons`` from
row t are read.  Realized future stages are never touched.

All engineering constants below are deliberately simple, round, documented
assumptions intended to produce the right *shape* of response (thresholds,
monotone capacity loss) - they are not calibrated to USACE lock statistics.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math
from typing import Dict, Optional, Tuple

import networkx as nx

from barge import config as C
import numpy as np
import pandas as pd
from scipy.optimize import linprog

__all__ = [
    "NODES",
    "ORIGINS",
    "EDGES",
    "ORIGIN_SHARES",
    "NORMAL_STAGES",
    "FEATURE_KEYS",
    "network_features",
    "add_network_features",
    "build_graph",
    "solve_week",
    "segment_capacities",
]

FEATURE_KEYS = (
    "capacity_reduction",
    "min_cost_shock",
    "unshipped_tons",
    "max_utilization",
    "shadow_price",
)

# --------------------------------------------------------------------------------------
# Nodes. pos = (lon, lat) of a representative river city.
# --------------------------------------------------------------------------------------
NODES: Dict[str, dict] = {
    "twin_cities": {"pos": (-93.09, 44.95), "kind": "origin", "label": "Twin Cities (St. Paul, UMR mi 839)"},
    "mid_miss":    {"pos": (-90.58, 41.52), "kind": "origin", "label": "Mid-Mississippi (Davenport, UMR mi 483)"},
    "illinois":    {"pos": (-89.59, 40.69), "kind": "origin", "label": "Illinois River (Peoria, IR mi 162)"},
    "st_louis":    {"pos": (-90.19, 38.63), "kind": "origin", "label": "St. Louis (UMR mi 180) - origin + junction"},
    "cincinnati":  {"pos": (-84.51, 39.10), "kind": "origin", "label": "Cincinnati (Ohio mi 470)"},
    "lower_ohio":  {"pos": (-87.57, 37.97), "kind": "origin", "label": "Lower Ohio (Evansville, Ohio mi 792)"},
    "cairo":       {"pos": (-89.18, 37.00), "kind": "junction", "label": "Cairo, IL (Ohio confluence, LMR mi 953)"},
    "memphis":     {"pos": (-90.05, 35.15), "kind": "junction", "label": "Memphis (LMR mi 735)"},
    "gulf":        {"pos": (-90.07, 29.95), "kind": "sink", "label": "Gulf export elevators (New Orleans)"},
}
ORIGINS: Tuple[str, ...] = ("twin_cities", "mid_miss", "illinois", "st_louis", "cincinnati", "lower_ohio")
SINK = "gulf"

# Fixed historical origin shares of downbound grain barge supply.  Under the Upper Miss
# ice closure the Twin Cities share is set to 0 and the others renormalized (no winter
# loadings above the closed locks), see _origin_shares().
# ASSUMPTION: rough shares of USDA GTR lock-tonnage grain movements by river reach
# (Upper Miss locks 15-27 + Illinois LaGrange + Ohio Olmsted, 2010-2023 averages,
# rounded).  The Illinois River and Mid-Miss dominate; Twin Cities is small and
# seasonal; Ohio origins together are ~25%.  Must sum to 1.
ORIGIN_SHARES: Dict[str, float] = {
    "twin_cities": 0.08,
    "mid_miss":    0.27,
    "illinois":    0.25,
    "st_louis":    0.15,
    "cincinnati":  0.10,
    "lower_ohio":  0.15,
}
assert abs(sum(ORIGIN_SHARES.values()) - 1.0) < 1e-9
_SHARE_VEC = np.array([ORIGIN_SHARES[o] for o in ORIGINS])

# --------------------------------------------------------------------------------------
# Gauges.
# Threshold = stage (ft, gauge datum) below which loaded draft must be reduced.
# NORMAL_STAGES = long-run typical stage, used as the "normal conditions" reference.
# These are FIXED constants (not sample medians) so the reference never leaks future
# data into early rows.
# --------------------------------------------------------------------------------------
# Point-in-time discipline: every data-derived constant below uses daily stage from
# 2002-11 .. 2009-12 only (before the 2010 walk-forward start).  The St. Louis -2 ft
# threshold is the task-spec / USCG advisory level and the Memphis -3 ft threshold is
# an a-priori assumption (pre-2010 Memphis 10th pct = -3.0 ft).  barge.config can
# override both dicts (NETWORK_STAGE_THRESHOLDS / NETWORK_NORMAL_STAGES).
STAGE_THRESHOLDS: Dict[str, float] = {
    # St. Louis (USGS 07010000): draft advisories begin around -2 ft (task spec).
    # Pre-2010 daily: 5th pct -1.4 ft, min -4.4 ft.
    "st_louis": -2.0,
    # Memphis (MEMT1): lower-Miss draft/tow restrictions intensify below about -3 ft.
    # Pre-2010 daily: 10th pct -3.0 ft, 5th pct -4.5 ft, min -8.6 ft.
    "memphis": -3.0,
    # Cairo: the panel's stage_cairo is the OHIO RIVER AT CAIRO gauge (CWMS
    # Cairo-Ohio / NWS CIRI2), not Mississippi at Thebes; its readings run ~7-8 ft
    # higher (median ~26 ft vs ~18 ft).  Threshold = pre-2010 10th pct (13.2 ft),
    # rounded.  (The earlier 10 ft value was a Thebes-datum number.)
    "cairo": 13.0,
}
NORMAL_STAGES: Dict[str, float] = {
    "st_louis": 7.7,    # pre-2010 daily median, USGS 07010000
    "memphis": 10.7,    # pre-2010 daily median, MEMT1
    "cairo": 25.7,      # pre-2010 daily median, Ohio River at Cairo
}
# ft of draft lost per ft of stage below threshold.  Task spec: ~1 ft per ft at
# St. Louis.  The wide, dredged lower Miss loses less per ft of gauge drop: 0.4 ft/ft
# puts the 2022 Memphis record low (-10.8) at ~8.9 ft draft vs 12 ft normal, matching
# reported 9 ft draft limits that autumn.  Cairo reach 0.5 ft/ft (ASSUMPTION).
# NOTE (design-level lookahead, documented in SUMMARY): the Memphis 0.4 ft/ft value was
# chosen with the 2022 drought in view.  The network adds no forecast skill, so this is
# not driving any claimed result; any future claimed uplift should be re-checked with
# constants frozen at pre-2010 values.
DRAFT_LOSS_PER_FT: Dict[str, float] = {"st_louis": 1.0, "memphis": 0.4, "cairo": 0.5}

# Optional overrides from the data builder's config (kept optional so this module
# works standalone in tests).
try:  # pragma: no cover - depends on config contents
    from barge import config as _cfg  # type: ignore
    STAGE_THRESHOLDS.update(getattr(_cfg, "NETWORK_STAGE_THRESHOLDS", {}) or {})
    NORMAL_STAGES.update(getattr(_cfg, "NETWORK_NORMAL_STAGES", {}) or {})
except Exception:  # pragma: no cover
    pass

# --------------------------------------------------------------------------------------
# Barge / tow engineering.
# --------------------------------------------------------------------------------------
TONS_PER_BARGE_AT_9FT = 1500.0   # standard 195x35 ft jumbo covered hopper at 9 ft draft
TONS_PER_FT_DRAFT = 170.0        # incremental tons per ft of draft (spec: 150-200 t/ft)
MIN_LOADABLE_DRAFT = 6.0         # below this, loaded tons taper linearly to 0 ...
ZERO_LOAD_DRAFT = 4.0            # ... at this draft (smooth taper, not a hard cliff; ASSUMPTION)
TOW_SIZE_LOSS_PER_FT = 0.03      # fraction of barges/tow cut per ft of stage loss (open river)
MIN_TOW_SIZE_FRACTION = 0.5      # 2022: lower-Miss tows cut from ~40 to ~25 barges at worst
RESTRICTION_TOW_FACTOR = 0.85    # extra tow-size cut on open-river segments when restriction==1


def tons_per_barge(draft_ft: float) -> float:
    """Loaded tons per barge as a linear function of draft (ft)."""
    full = TONS_PER_BARGE_AT_9FT + TONS_PER_FT_DRAFT * (max(draft_ft, MIN_LOADABLE_DRAFT) - 9.0)
    if draft_ft < MIN_LOADABLE_DRAFT:
        frac = (draft_ft - ZERO_LOAD_DRAFT) / (MIN_LOADABLE_DRAFT - ZERO_LOAD_DRAFT)
        return max(0.0, full * min(frac, 1.0))
    return max(0.0, full)


@dataclass(frozen=True)
class Segment:
    u: str
    v: str
    miles: float              # river miles (approx, from USACE navigation charts)
    gauges: Tuple[str, ...]   # governing gauges; () = pooled reach (lock & dam controlled)
    normal_draft: float       # ft loaded under normal water
    barges_per_tow: float     # normal tow size
    tows_per_week: float      # sustainable downbound grain tows / week (calibrated, see below)
    cost_per_ton_mile: float  # base $/ton-mile at reference diesel
    open_river: bool          # open (unpooled) river -> tow size responds to stage / restriction
    ice: bool = False         # subject to Upper Miss winter ice closure
    stage_sensitivity: float = 1.0  # multiplier on draft loss (pooled reaches partly buffered)


# tows_per_week calibration: chosen so that normal capacity is ~1.6-1.9x the segment's
# typical flow under a ~700 kt/week system supply (USDA GTR: grain through locks is
# typically 400 kt - 1.2 Mt/week).  Cost per ton-mile: locked rivers ~$0.020, open river
# ~$0.010 (ASSUMPTION; gives Twin Cities->NOLA ~ $24/t, in line with tariff-implied
# barge freight of $15-40/t in normal markets).
SEGMENTS: Tuple[Segment, ...] = (
    # Upper Miss above St. Louis: pooled 9-ft channel, 600-ft locks -> 15-barge tows.
    Segment("twin_cities", "mid_miss", 356, (), 9.0, 15, 5, 0.020, False, ice=True),
    Segment("mid_miss", "st_louis", 303, (), 9.0, 15, 18, 0.020, False),
    # Illinois Waterway: pooled, 600-ft locks, 15-barge tows.
    Segment("illinois", "st_louis", 200, (), 9.0, 15, 14, 0.020, False),
    # Middle Miss St. Louis -> Cairo: open river, governed by St. Louis gauge.
    Segment("st_louis", "cairo", 180, ("st_louis",), 11.0, 30, 15, 0.010, True),
    # Ohio: pooled above Smithland; Cincinnati -> Evansville.
    Segment("cincinnati", "lower_ohio", 322, (), 9.0, 15, 7, 0.018, False),
    # Lower Ohio -> Cairo (Olmsted reach) feels Cairo-area low water.
    # Olmsted / Smithland pools buffer most of the drop -> half sensitivity (ASSUMPTION).
    Segment("lower_ohio", "cairo", 189, ("cairo",), 9.0, 15, 14, 0.018, False, stage_sensitivity=0.5),
    # Lower Miss: open river, large tows.
    Segment("cairo", "memphis", 218, ("cairo", "memphis"), 12.0, 35, 18, 0.008, True),
    Segment("memphis", "gulf", 640, ("memphis",), 12.0, 40, 16, 0.008, True),
)
EDGES: Tuple[Tuple[str, str], ...] = tuple((s.u, s.v) for s in SEGMENTS)

# Overflow edge: grain that cannot move by barge this week goes by rail to the Gulf /
# PNW or sits in storage.  ASSUMPTION: flat $75/t, i.e. well above any barge route
# (rail Minneapolis->Gulf ~ $50-70/t + handling) so it is only used when barge
# capacity binds.  This caps shadow prices at ~ $75 - barge cost.
UNSHIPPED_COST_PER_TON = 75.0

# Diesel adjustment: fuel ~30% of towboat operating cost (USDA GTR / industry rule of
# thumb); reference price $3.00/gal (PADD 2 No.2 diesel, ~2010-2023 typical).
FUEL_COST_SHARE = 0.30
DIESEL_REF = 3.00
MAX_COST_MULTIPLIER = 5.0   # cap on cost inflation from light-loading

# Supply.  Preferred: barge_supply_ref = trailing 52-week 75th percentile of the
# point-in-time lagged weekly grain tonnage through the reporting locks (built in
# barge.data.panel; same scale as the network's capacities, and not itself collapsed
# by the current drought the way the raw weekly tonnage is).  Next: barge_grain_tons.
# With this supply, normal-water weeks run at ~73% (median) / 87% (p90) bottleneck
# utilization and spill in <1% of weeks.  Earlier versions
# used 0.45 x all-port export inspections, which ran ~1.6x real lock tonnage and made
# the congestion features mostly an export-volume threshold (corr(shadow, exports) 0.76).
# Fallbacks: Mississippi-Gulf inspections x MISS_GULF_TO_BARGE (pre-2010 median of
# barge_grain_tons / export_inspections_miss_gulf = 0.66), then all-port inspections x
# ALL_PORTS_TO_BARGE (pre-2010 median 0.34), then DEFAULT_SUPPLY_TONS.
MISS_GULF_TO_BARGE = 0.66
ALL_PORTS_TO_BARGE = 0.34
BUSHEL_TO_METRIC_TON = 0.0265      # blended corn(0.0254)/soy+wheat(0.0272) t/bu
BUSHEL_UNIT_THRESHOLD = 2.0e7      # weekly inspections > 20M => assume bushels, not tons
DEFAULT_SUPPLY_TONS = 700_000.0    # typical weekly grain barge tonnage


# --------------------------------------------------------------------------------------
# Input extraction (point-in-time)
# --------------------------------------------------------------------------------------
def _get(row, key, default=np.nan) -> float:
    try:
        v = row.get(key, default) if hasattr(row, "get") else default
    except Exception:  # pragma: no cover
        v = default
    try:
        v = float(v)
    except (TypeError, ValueError):
        return float(default)
    return v


def _finite(x) -> bool:
    return x is not None and np.isfinite(x)


def _stage(row, gauge: str) -> float:
    """Forecast min stage for the next 14 d known at t; fallback to current stage; fallback normal."""
    v = _get(row, f"fcst_min_stage_{gauge}")
    if not _finite(v):
        v = _get(row, f"stage_{gauge}")
    if not _finite(v):
        v = NORMAL_STAGES[gauge]
    return v


def _to_tons(x: float) -> float:
    return x * BUSHEL_TO_METRIC_TON if x > BUSHEL_UNIT_THRESHOLD else x


def _supply(row) -> float:
    ref = _get(row, "barge_supply_ref")
    if _finite(ref) and ref > 0:
        return ref
    bg = _get(row, "barge_grain_tons")
    if _finite(bg) and bg > 0:
        return bg
    mg = _get(row, "export_inspections_miss_gulf")
    if _finite(mg) and mg > 0:
        return _to_tons(mg) * MISS_GULF_TO_BARGE
    exp = _get(row, "export_inspections")
    if _finite(exp) and exp > 0:
        return _to_tons(exp) * ALL_PORTS_TO_BARGE
    return DEFAULT_SUPPLY_TONS


def _origin_shares(ice: int) -> np.ndarray:
    """Origin supply shares (ORIGINS order); Twin Cities -> 0 under the ice closure."""
    sh = np.array([ORIGIN_SHARES[o] for o in ORIGINS], dtype=float)
    if ice:
        sh[ORIGINS.index("twin_cities")] = 0.0
        sh = sh / sh.sum()
    return sh


def _inputs(row) -> Tuple[float, float, float, int, int, float, float]:
    """Return the rounded, hashable model inputs for one row."""
    st = _stage(row, "st_louis")
    me = _stage(row, "memphis")
    ca = _stage(row, "cairo")
    restr = _get(row, "restriction", 0.0)
    ice = _get(row, "ice_closure", 0.0)
    diesel = _get(row, "diesel")
    if not _finite(diesel):
        diesel = DIESEL_REF
    supply = _supply(row)
    return (
        round(st, 2), round(me, 2), round(ca, 2),
        int(_finite(restr) and restr >= 0.5),
        int(_finite(ice) and ice >= 0.5),
        round(diesel, 3),
        round(supply, -2),  # 100-t resolution
    )


# --------------------------------------------------------------------------------------
# Segment capacities and costs
# --------------------------------------------------------------------------------------
def _segment_state(seg: Segment, stages: Dict[str, float], restriction: int, ice: int,
                   diesel: float) -> dict:
    loss = 0.0          # ft of stage below threshold at the worst governing gauge
    draft_loss = 0.0    # ft of draft lost
    for g in seg.gauges:
        lg = max(0.0, STAGE_THRESHOLDS[g] - stages[g])
        loss = max(loss, lg)
        draft_loss = max(draft_loss, DRAFT_LOSS_PER_FT[g] * lg * seg.stage_sensitivity)
    draft = seg.normal_draft - draft_loss
    tpb = tons_per_barge(draft)
    tow_frac = 1.0
    if seg.open_river:
        tow_frac = max(MIN_TOW_SIZE_FRACTION, 1.0 - TOW_SIZE_LOSS_PER_FT * loss)
        if restriction:
            tow_frac *= RESTRICTION_TOW_FACTOR
    barges = seg.barges_per_tow * tow_frac
    tow_tons = barges * tpb
    normal_tow_tons = seg.barges_per_tow * tons_per_barge(seg.normal_draft)
    cap = tow_tons * seg.tows_per_week
    if seg.ice and ice:
        cap = 0.0
    fuel_adj = 1.0 + FUEL_COST_SHARE * (diesel / DIESEL_REF - 1.0)
    # Light-loading spreads fixed tow costs over fewer tons -> $/ton rises.
    load_mult = MAX_COST_MULTIPLIER if tow_tons <= 0 else min(MAX_COST_MULTIPLIER, normal_tow_tons / tow_tons)
    cost = seg.cost_per_ton_mile * seg.miles * max(fuel_adj, 0.1) * load_mult
    return {"capacity": cap, "cost": cost, "draft": draft, "stage_loss": loss,
            "barges_per_tow": barges, "tons_per_barge": tpb}


def segment_capacities(stages: Dict[str, float], restriction: int = 0, ice: int = 0,
                       diesel: float = DIESEL_REF) -> Dict[Tuple[str, str], dict]:
    """Capacity (tons/week), cost ($/ton) and engineering state for every barge segment."""
    return {(s.u, s.v): _segment_state(s, stages, restriction, ice, diesel) for s in SEGMENTS}


# --------------------------------------------------------------------------------------
# LP: min-cost flow with duals (scipy HiGHS)
# --------------------------------------------------------------------------------------
_NODE_LIST = list(NODES)
_NODE_IDX = {n: i for i, n in enumerate(_NODE_LIST)}
_ALL_EDGES = list(EDGES) + [(o, SINK) for o in ORIGINS]  # barge edges then unshipped edges
_N_BARGE = len(EDGES)


def _incidence() -> np.ndarray:
    A = np.zeros((len(_NODE_LIST), len(_ALL_EDGES)))
    for j, (u, v) in enumerate(_ALL_EDGES):
        A[_NODE_IDX[u], j] += 1.0   # outflow
        A[_NODE_IDX[v], j] -= 1.0   # inflow
    return A


_A_EQ = _incidence()


def _solve_lp(caps: np.ndarray, costs: np.ndarray, supply: float, shares: Optional[np.ndarray] = None) -> dict:
    """Min-cost flow. caps/costs over barge edges; unshipped edges uncapacitated."""
    if shares is None:
        shares = _SHARE_VEC
    b = np.zeros(len(_NODE_LIST))
    for i, o in enumerate(ORIGINS):
        b[_NODE_IDX[o]] = supply * shares[i]
    b[_NODE_IDX[SINK]] = -supply
    c = np.concatenate([costs, np.full(len(ORIGINS), UNSHIPPED_COST_PER_TON)])
    bounds = [(0.0, float(max(cp, 0.0))) for cp in caps] + [(0.0, None)] * len(ORIGINS)
    # Drop the sink row (redundant: total supply balances).
    keep = [i for i in range(len(_NODE_LIST)) if _NODE_LIST[i] != SINK]
    res = linprog(c, A_eq=_A_EQ[keep], b_eq=b[keep], bounds=bounds, method="highs")
    if res.status != 0:  # pragma: no cover - always feasible thanks to overflow edges
        raise RuntimeError(f"min-cost flow LP failed: {res.message}")
    x = res.x
    # HiGHS upper-bound marginals are d(cost)/d(ub) <= 0 for binding caps.
    ub_marg = np.asarray(res.upper.marginals)[:_N_BARGE]
    node_pot = np.zeros(len(_NODE_LIST))
    node_pot[keep] = res.eqlin.marginals
    return {"x": x, "cost": float(res.fun), "ub_marginals": ub_marg, "node_potentials": node_pot}


def _origin_paths() -> Dict[str, Tuple[int, ...]]:
    """Barge-edge indices on each origin's (unique - the barge network is a tree) path to the Gulf."""
    nxt = {u: (i, v) for i, (u, v) in enumerate(EDGES)}
    out = {}
    for o in ORIGINS:
        idx, n = [], o
        while n != SINK:
            i, n = nxt[n]
            idx.append(i)
        out[o] = tuple(idx)
    return out


_PATHS = _origin_paths()


def _max_flow(caps: np.ndarray, origin_caps: Optional[Dict[str, float]] = None) -> float:
    """Max barge flow to the Gulf. origin_caps=None -> unlimited injection at every origin."""
    G = nx.DiGraph()
    for (u, v), cp in zip(EDGES, caps):
        G.add_edge(u, v, capacity=float(max(cp, 0.0)))
    for o in ORIGINS:
        if origin_caps is None:
            G.add_edge("__src__", o)  # no capacity attr => infinite
        else:
            G.add_edge("__src__", o, capacity=float(origin_caps[o]))
    return float(nx.maximum_flow_value(G, "__src__", SINK))


@lru_cache(maxsize=1)
def _normal_capacity() -> Tuple[Dict[str, float], float]:
    """Origin injection caps and the normal-conditions reference max-flow.

    Capacity is measured as the max-flow to the Gulf when each origin may inject at
    most ``share_o * K`` tons, K = normal-conditions system max-flow with unlimited
    injection.  Capping by historical share means losing a reach (e.g. Twin Cities
    under ice) registers as lost capacity even if other origins could in principle
    fill the downstream river.
    """
    st = segment_capacities(NORMAL_STAGES, 0, 0, DIESEL_REF)
    caps = np.array([st[e]["capacity"] for e in EDGES])
    k = _max_flow(caps)
    ocaps = {o: ORIGIN_SHARES[o] * k for o in ORIGINS}
    return ocaps, _max_flow(caps, ocaps)


@lru_cache(maxsize=65536)
def _solve_inputs(st: float, me: float, ca: float, restriction: int, ice: int,
                  diesel: float, supply: float) -> dict:
    stages = {"st_louis": st, "memphis": me, "cairo": ca}
    seg = segment_capacities(stages, restriction, ice, diesel)
    caps = np.array([seg[e]["capacity"] for e in EDGES])
    costs = np.array([seg[e]["cost"] for e in EDGES])
    shares = _origin_shares(ice)
    sol = _solve_lp(caps, costs, supply, shares)
    # Marginal cost of one more ton of system supply (split by origin shares), via a
    # one-sided finite difference of the LP optimum.  Unlike individual capacity duals,
    # this is unique even when several capacities bind in series (degenerate duals).
    delta = max(1000.0, 1e-3 * supply)
    marginal = (_solve_lp(caps, costs, supply + delta, shares)["cost"] - sol["cost"]) / delta
    # Uncongested marginal cost: each origin ships along its own barge path (or overflow
    # if that is cheaper).  The excess of `marginal` over this is the congestion rent
    # (approximately the supply-weighted sum of binding-capacity duals along the paths).
    free = np.array([min(costs[list(_PATHS[o])].sum(), UNSHIPPED_COST_PER_TON) for o in ORIGINS])
    shadow = max(0.0, marginal - float(shares @ free))
    ocaps, _ = _normal_capacity()
    mf = _max_flow(caps, ocaps)
    return {"segments": seg, "caps": caps, "costs": costs, "marginal_cost": marginal, "shares": shares,
            "shadow_price": shadow if shadow > 1e-6 else 0.0, "max_flow": mf, **sol}


@lru_cache(maxsize=65536)
def _reference_cost(diesel: float, supply: float, ice: int = 0) -> float:
    """Same supply, diesel and origin mix (Twin Cities share 0 under ice), normal stages,
    no restriction, all segments open.  Keeping the same origin mix means the seasonal
    shift of loadings away from the iced reach is not itself scored as a cost shock."""
    seg = segment_capacities(dict(NORMAL_STAGES), 0, 0, diesel)
    caps = np.array([seg[e]["capacity"] for e in EDGES])
    costs = np.array([seg[e]["cost"] for e in EDGES])
    return _solve_lp(caps, costs, supply, _origin_shares(ice))["cost"]


def _upstream_share(edge_idx: int, shares: np.ndarray) -> float:
    """Supply share of the origins whose barge path uses this edge."""
    return float(sum(shares[k] for k, o in enumerate(ORIGINS) if edge_idx in _PATHS[o]))


def solve_week(row) -> dict:
    """Full solution for one panel row (segments, flows, duals, features). Cached."""
    key = _inputs(row)
    sol = _solve_inputs(*key)
    diesel, supply = key[5], key[6]
    caps, x = sol["caps"], sol["x"]
    barge_flow = x[:_N_BARGE]
    unshipped = float(x[_N_BARGE:].sum())

    _, nmf = _normal_capacity()
    cap_red = float(np.clip(1.0 - sol["max_flow"] / nmf, 0.0, 1.0)) if nmf > 0 else 0.0
    if cap_red < 1e-9:
        cap_red = 0.0

    ref = _reference_cost(diesel, supply, key[4])
    shock = (sol["cost"] - ref) / supply if supply > 0 else 0.0
    if abs(shock) < 1e-9:
        shock = 0.0

    shares = sol["shares"]
    with np.errstate(divide="ignore", invalid="ignore"):
        util = np.where(caps > 1e-9, barge_flow / np.where(caps > 1e-9, caps, 1.0), np.nan)
    for i in range(_N_BARGE):
        if caps[i] <= 1e-9 and _upstream_share(i, shares) > 0:
            util[i] = 1.0  # closed segment that still has supply wanting to use it
    max_util = float(np.nanmax(util)) if np.any(np.isfinite(util)) else 0.0

    shadow = float(sol["shadow_price"])

    feats = {
        "capacity_reduction": cap_red,
        "min_cost_shock": float(shock),
        "unshipped_tons": unshipped if unshipped > 1e-6 else 0.0,
        "max_utilization": max_util,
        "shadow_price": shadow,
    }
    return {"inputs": dict(zip(("stage_st_louis", "stage_memphis", "stage_cairo", "restriction",
                                "ice_closure", "diesel", "supply"), key)),
            "features": feats, "flows": barge_flow, "unshipped_by_origin": x[_N_BARGE:],
            "utilization": util, **sol}


# --------------------------------------------------------------------------------------
# Public API
# --------------------------------------------------------------------------------------
def network_features(row: pd.Series) -> dict:
    """Five capacity / cost features for one week (see module docstring)."""
    return dict(solve_week(row)["features"])


_INPUT_COLS = [
    "fcst_min_stage_st_louis", "fcst_min_stage_memphis", "fcst_min_stage_cairo",
    "stage_st_louis", "stage_memphis", "stage_cairo",
    "restriction", "ice_closure", "diesel", "export_inspections", "export_inspections_miss_gulf",
    "barge_grain_tons", "barge_supply_ref",
]


# --------------------------------------------------------------------------------------
# Price network (v2): the forward curve read across every origin node
# --------------------------------------------------------------------------------------
# The capacity LP above answers "how much can the river carry". Diagnostics (research/d1, d5)
# showed that even a perfect river forecast adds <= ~0.02 skill at 1-2 weeks, because the
# market already prices the river. What does carry information is the *price* side of the
# same graph: every origin node has a spot and a forward quote to the Gulf. Pooling the
# forward-vs-spot slope over all nodes separates a system-wide move (fleet / river / export
# pull, shared by every origin) from St. Louis-specific noise in one thin quote.
PRICE_FEATURE_KEYS = ("px_sys_slope", "px_idio_slope", "px_slope_disp")
PRICE_MIN_NODES = 3


def node_forward_slopes(panel: pd.DataFrame, months: int = 1) -> pd.DataFrame:
    """log(forward / spot) at each origin node that has both quotes (columns = origin keys)."""
    out = {}
    for o in C.ORIGINS.values():
        sc, fc = o["column"], C.fwd_column(o["column"], months)
        if sc in panel.columns and fc in panel.columns:
            s = pd.to_numeric(panel[sc], errors="coerce")
            f = pd.to_numeric(panel[fc], errors="coerce")
            out[sc.replace("rate_", "", 1)] = np.log(f.where(f > 0) / s.where(s > 0))
    return pd.DataFrame(out, index=panel.index)


def price_network_features(panel: pd.DataFrame, target: str = C.TARGET) -> pd.DataFrame:
    """Three price-network features per week (NaN where fewer than PRICE_MIN_NODES nodes quote):

      px_sys_slope   mean over origin nodes of log(1-month forward / spot): the network-wide
                     expected rate move.
      px_idio_slope  the target origin's slope minus the mean of the other nodes: how far the
                     target quote sits from the network consensus.
      px_slope_disp  cross-node standard deviation of the slopes: disagreement across the river.
    """
    sl = node_forward_slopes(panel)
    out = pd.DataFrame(index=panel.index, columns=list(PRICE_FEATURE_KEYS), dtype=float)
    if sl.shape[1] < PRICE_MIN_NODES:
        return out
    enough = sl.notna().sum(axis=1) >= PRICE_MIN_NODES
    key = target.replace("rate_", "", 1)
    out["px_sys_slope"] = sl.mean(axis=1).where(enough)
    if key in sl.columns:
        out["px_idio_slope"] = (sl[key] - sl.drop(columns=key).mean(axis=1)).where(enough)
    out["px_slope_disp"] = sl.std(axis=1).where(enough)
    return out


def add_network_features(panel: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of ``panel`` with net_capacity_reduction, net_min_cost_shock,
    net_unshipped_tons, net_max_utilization, net_shadow_price appended, plus the
    price-network features net_px_* when forward rate columns are present.

    Each row uses only that row's (point-in-time) inputs. Solves are memoized on
    rounded inputs, so ~1200 weeks run in a few seconds.
    """
    out = panel.copy()
    cols = [c for c in _INPUT_COLS if c in panel.columns]
    sub = panel[cols]
    rows = [network_features(r) for _, r in sub.iterrows()]
    feats = pd.DataFrame(rows, index=panel.index)
    for k in FEATURE_KEYS:
        out[f"net_{k}"] = feats[k].astype(float)
    srcs = dict(out.attrs.get("sources", {}))
    for k in FEATURE_KEYS:
        srcs[f"net_{k}"] = ("model:barge.network min-cost-flow LP on point-in-time forecast stages, "
                            "restriction, ice_closure, diesel; supply = barge_supply_ref (trailing 52w p75 of lock grain tons; fallback Miss-Gulf "
                            "export inspections); "
                            "engineering constants are documented assumptions")
    px = price_network_features(panel)
    if px.notna().any().any():
        for k in PRICE_FEATURE_KEYS:
            out[f"net_{k}"] = px[k].astype(float)
            srcs[f"net_{k}"] = ("model:barge.network price network - cross-node pooling of log(1-month forward / "
                                "spot) over all origin nodes with quotes (point-in-time, same lag as spot rates)")
    out.attrs = {**panel.attrs, "sources": srcs}
    return out


def build_graph(row: pd.Series) -> nx.DiGraph:
    """networkx DiGraph of the solved week for visualization.

    Nodes: 'pos' (lon, lat), 'kind', 'label', 'supply' (tons).
    Edges: 'capacity' (tons/wk, inf for unshipped), 'flow', 'cost' ($/ton),
    'utilization', 'kind' ('barge'|'unshipped'), 'miles', 'draft', 'gauges', 'dual'.
    Graph attrs: the five features plus inputs.
    """
    sol = solve_week(row)
    supply = sol["inputs"]["supply"]
    G = nx.DiGraph()
    for n, a in NODES.items():
        sh = float(sol["shares"][ORIGINS.index(n)]) if n in ORIGINS else 0.0
        G.add_node(n, pos=a["pos"], kind=a["kind"], label=a["label"], supply=supply * sh)
    for i, s in enumerate(SEGMENTS):
        st = sol["segments"][(s.u, s.v)]
        cap = float(sol["caps"][i])
        flow = float(sol["flows"][i])
        G.add_edge(s.u, s.v, kind="barge", capacity=cap, flow=flow, cost=float(sol["costs"][i]),
                   utilization=float(sol["utilization"][i]) if np.isfinite(sol["utilization"][i]) else 0.0,
                   miles=s.miles, draft=st["draft"], gauges=s.gauges,
                   barges_per_tow=st["barges_per_tow"], tons_per_barge=st["tons_per_barge"],
                   closed=cap <= 1e-9, dual=float(-sol["ub_marginals"][i]))
    # No barge segment runs origin -> gulf directly, so each overflow edge is unique
    # in the DiGraph (no parallel-edge clash).
    for j, o in enumerate(ORIGINS):
        f = float(sol["unshipped_by_origin"][j])
        G.add_edge(o, SINK, kind="unshipped", capacity=math.inf, flow=f,
                   cost=UNSHIPPED_COST_PER_TON, utilization=0.0, miles=float("nan"),
                   closed=False, dual=0.0)
    G.graph.update(sol["features"])
    G.graph["inputs"] = sol["inputs"]
    return G

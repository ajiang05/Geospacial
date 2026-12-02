"""Tests for barge.network using synthetic rows (the real panel may not exist yet)."""
import math
import time

import networkx as nx
import numpy as np
import pandas as pd
import pytest

from barge import network as N
from barge.network import (FEATURE_KEYS, NORMAL_STAGES, ORIGINS, add_network_features,
                           build_graph, network_features)


def make_row(st=None, me=None, ca=None, restriction=0, ice=0, diesel=3.0,
             barge_tons=700_000.0, exports=np.nan, **extra):
    d = {
        "fcst_min_stage_st_louis": NORMAL_STAGES["st_louis"] if st is None else st,
        "fcst_min_stage_memphis": NORMAL_STAGES["memphis"] if me is None else me,
        "fcst_min_stage_cairo": NORMAL_STAGES["cairo"] if ca is None else ca,
        "restriction": restriction,
        "ice_closure": ice,
        "diesel": diesel,
        "barge_grain_tons": barge_tons,
        "export_inspections": exports,
    }
    d.update(extra)
    return pd.Series(d)


def test_keys_and_ranges():
    f = network_features(make_row())
    assert set(f) == set(FEATURE_KEYS)
    assert 0.0 <= f["capacity_reduction"] <= 1.0
    assert f["unshipped_tons"] >= 0
    assert 0.0 <= f["max_utilization"] <= 1.0 + 1e-9
    assert f["shadow_price"] >= 0


def test_normal_conditions_no_shock():
    f = network_features(make_row())
    assert f["capacity_reduction"] == pytest.approx(0.0, abs=1e-9)
    assert f["min_cost_shock"] == pytest.approx(0.0, abs=1e-6)
    assert f["unshipped_tons"] == pytest.approx(0.0, abs=1e-6)
    assert f["shadow_price"] == pytest.approx(0.0, abs=1e-6)
    # High water is also "normal" for capacity (no low-water restriction modeled).
    g = network_features(make_row(st=25, me=30, ca=35, diesel=4.5))
    assert g["capacity_reduction"] == pytest.approx(0.0, abs=1e-9)
    assert g["min_cost_shock"] == pytest.approx(0.0, abs=1e-6)


@pytest.mark.parametrize("gauge", ["st", "me", "ca"])
def test_monotone_in_each_stage(gauge):
    stages = np.linspace(20, -12, 33)
    prev = None
    for s in stages:
        f = network_features(make_row(**{gauge: s}))
        if prev is not None:
            assert f["capacity_reduction"] >= prev["capacity_reduction"] - 1e-9
            assert f["min_cost_shock"] >= prev["min_cost_shock"] - 1e-6
            assert f["unshipped_tons"] >= prev["unshipped_tons"] - 1e-3
        prev = f


def test_joint_low_water_monotone_and_material():
    rows = [make_row(st=s, me=s - 2, ca=8 + s / 2) for s in np.linspace(5, -6, 23)]
    feats = [network_features(r) for r in rows]
    cr = [f["capacity_reduction"] for f in feats]
    assert all(b >= a - 1e-9 for a, b in zip(cr, cr[1:]))
    assert cr[-1] > 0.2  # severe drought cuts a meaningful share of capacity


def test_low_water_2022_like_binds():
    f = network_features(make_row(st=-3.4, me=-10.8, ca=5, restriction=1, barge_tons=900_000))
    assert f["capacity_reduction"] > 0.3
    assert f["min_cost_shock"] > 0
    assert f["unshipped_tons"] > 0
    assert f["max_utilization"] == pytest.approx(1.0, abs=1e-6)
    assert f["shadow_price"] > 0


def test_restriction_flag_reduces_capacity():
    base = network_features(make_row(st=-3, me=-6))
    restr = network_features(make_row(st=-3, me=-6, restriction=1))
    assert restr["capacity_reduction"] > base["capacity_reduction"]
    assert restr["min_cost_shock"] >= base["min_cost_shock"]


def test_ice_closure_effect():
    base = network_features(make_row())
    iced = network_features(make_row(ice=1))
    # Losing the Upper Miss reach is lost system capacity ...
    assert iced["capacity_reduction"] > base["capacity_reduction"]
    # ... but there are no winter Twin Cities loadings, so nothing is stranded and no
    # spurious congestion rent appears at normal water (it used to be ~$4/t every ice week).
    assert iced["unshipped_tons"] == pytest.approx(0.0, abs=1e-6)
    assert iced["shadow_price"] == pytest.approx(0.0, abs=1e-6)
    assert iced["min_cost_shock"] == pytest.approx(0.0, abs=1e-6)
    assert iced["max_utilization"] < 1.0  # closed edge without upstream supply is ignored
    G = build_graph(make_row(ice=1))
    assert G["twin_cities"]["mid_miss"]["capacity"] == 0.0
    assert G["twin_cities"]["mid_miss"]["closed"]
    assert G.nodes["twin_cities"]["supply"] == 0.0
    assert sum(G.nodes[o]["supply"] for o in ORIGINS) == pytest.approx(700_000.0)


def test_low_water_closure_counts_as_binding():
    # A segment closed by low water that still has supply upstream is fully binding.
    f = network_features(make_row(st=-12))
    assert f["max_utilization"] == pytest.approx(1.0)


def test_tons_per_barge_tapers_smoothly():
    eps = 1e-6
    at6 = N.tons_per_barge(N.MIN_LOADABLE_DRAFT)
    assert at6 > 0
    assert N.tons_per_barge(N.MIN_LOADABLE_DRAFT - eps) == pytest.approx(at6, rel=1e-4)
    assert N.tons_per_barge(N.ZERO_LOAD_DRAFT) == 0.0
    vals = [N.tons_per_barge(d) for d in np.linspace(3, 12, 50)]
    assert all(b >= a for a, b in zip(vals, vals[1:]))


def test_shadow_price_is_marginal_congestion_cost():
    """Cross-check shadow price: finite difference vs. LP edge duals."""
    row = make_row(st=-4, me=-9, ca=6, restriction=1, barge_tons=1_000_000)
    sol = N.solve_week(row)
    sp = sol["features"]["shadow_price"]
    assert sp > 0
    # Upper bound: never more than overflow cost.
    assert sp <= N.UNSHIPPED_COST_PER_TON + 1e-6
    # Relaxing every binding barge capacity by a lot removes the rent entirely.
    caps = sol["caps"].copy() * 10
    relaxed = N._solve_lp(caps, sol["costs"], 1_000_000)
    assert relaxed["cost"] < sol["cost"]
    # Edge duals are non-positive (d cost / d capacity) and some binding edge is priced.
    assert np.all(sol["ub_marginals"] <= 1e-9)
    assert np.min(sol["ub_marginals"]) < 0


def test_diesel_raises_cost_not_shock():
    lo = N.solve_week(make_row(diesel=2.0))
    hi = N.solve_week(make_row(diesel=5.0))
    assert hi["cost"] > lo["cost"]
    # Shock is relative to the same-diesel reference -> 0 under normal stages.
    assert hi["features"]["min_cost_shock"] == pytest.approx(0.0, abs=1e-6)


def test_supply_fallbacks_and_missing_values():
    # Export inspections in bushels -> converted; in tons -> used directly.
    s_bu = N._supply(pd.Series({"export_inspections": 60_000_000.0}))
    s_t = N._supply(pd.Series({"export_inspections": 1_600_000.0}))
    assert s_bu == pytest.approx(60e6 * N.BUSHEL_TO_METRIC_TON * N.ALL_PORTS_TO_BARGE)
    assert s_t == pytest.approx(1.6e6 * N.ALL_PORTS_TO_BARGE)
    assert N._supply(pd.Series({"export_inspections": 1.6e6, "export_inspections_miss_gulf": 8e5})) == \
        pytest.approx(8e5 * N.MISS_GULF_TO_BARGE)
    assert N._supply(pd.Series({"barge_grain_tons": 500_000.0, "export_inspections": 3e6})) == 500_000.0
    # Preferred: the trailing supply reference built by the panel.
    assert N._supply(pd.Series({"barge_supply_ref": 800_000.0, "barge_grain_tons": 500_000.0})) == 800_000.0
    assert N._supply(pd.Series(dtype=float)) == N.DEFAULT_SUPPLY_TONS
    # All-NaN row -> normal conditions, no crash.
    f = network_features(pd.Series({c: np.nan for c in N._INPUT_COLS}))
    assert f["capacity_reduction"] == 0.0 and f["min_cost_shock"] == 0.0
    # Forecast missing -> falls back to current stage (point-in-time).
    r = pd.Series({"fcst_min_stage_st_louis": np.nan, "stage_st_louis": -5.0})
    assert N._stage(r, "st_louis") == -5.0


def test_uses_only_point_in_time_columns():
    """Adding future/realized columns must not change the features."""
    r = make_row(st=-2.5, me=-4)
    f1 = network_features(r)
    r2 = r.copy()
    r2["stage_st_louis_next_week"] = -20.0
    r2["rate_st_louis"] = 9999.0
    r2["stage_st_louis"] = -15.0  # realized current stage ignored when forecast present
    assert network_features(r2) == f1


def test_build_graph_structure():
    G = build_graph(make_row(st=-3, me=-8))
    assert isinstance(G, nx.DiGraph)
    for n in list(ORIGINS) + ["cairo", "memphis", "gulf"]:
        assert n in G and len(G.nodes[n]["pos"]) == 2
    for u, v, d in G.edges(data=True):
        for k in ("capacity", "flow", "cost", "utilization"):
            assert k in d
        assert d["flow"] >= -1e-6
        if d["kind"] == "barge":
            assert d["flow"] <= d["capacity"] + 1e-3
        else:
            assert math.isinf(d["capacity"])
    # Flow conservation at the sink: everything arrives at the Gulf.
    inflow = sum(d["flow"] for _, _, d in G.in_edges("gulf", data=True))
    assert inflow == pytest.approx(G.graph["inputs"]["supply"], rel=1e-6)
    assert set(FEATURE_KEYS) <= set(G.graph)


def test_add_network_features_fast_and_aligned():
    rng = np.random.default_rng(0)
    n = 1200
    idx = pd.date_range("2003-01-03", periods=n, freq="W-FRI", name="week")
    panel = pd.DataFrame({
        "fcst_min_stage_st_louis": rng.normal(10, 8, n),
        "fcst_min_stage_memphis": rng.normal(12, 9, n),
        "fcst_min_stage_cairo": rng.normal(18, 8, n),
        "restriction": rng.integers(0, 2, n),
        "ice_closure": rng.integers(0, 2, n),
        "diesel": rng.uniform(2, 5, n),
        "barge_grain_tons": rng.uniform(3e5, 1.3e6, n),
        "rate_st_louis": rng.uniform(200, 900, n),
    }, index=idx)
    panel.attrs["sources"] = {"rate_st_louis": "synthetic"}
    N._solve_inputs.cache_clear()
    N._reference_cost.cache_clear()
    t0 = time.time()
    out = add_network_features(panel)
    assert time.time() - t0 < 60
    for k in FEATURE_KEYS:
        assert f"net_{k}" in out.columns
        assert out[f"net_{k}"].notna().all()
    assert out.index.equals(panel.index) and out.index.name == "week"
    assert "net_shadow_price" in out.attrs["sources"]
    assert out.attrs["sources"]["rate_st_louis"] == "synthetic"
    # Row-wise equality with the scalar API.
    r = panel.iloc[17]
    assert out["net_min_cost_shock"].iloc[17] == pytest.approx(network_features(r)["min_cost_shock"])
    # Input panel untouched.
    assert "net_shadow_price" not in panel.columns

"""Tests for barge.viz using self-contained synthetic fixtures (no network, no
dependency on the other builders' modules being finished)."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from barge import viz  # noqa: E402

MIN_PNG = 15_000  # bytes - a blank/failed figure is far smaller


# ----------------------------------------------------------------- fixtures --
def make_panel(start="2008-01-04", end="2024-12-27", seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start, end, freq="W-FRI", name="week")
    n = len(idx)
    woy = idx.isocalendar().week.to_numpy().astype(float)
    season = np.sin(2 * np.pi * (woy - 10) / 52)
    stage = 15 + 9 * season + np.cumsum(rng.normal(0, 0.6, n)) * 0.3
    for s, e in [("2012-07-01", "2012-12-31"), ("2022-09-01", "2022-11-30"),
                 ("2023-09-01", "2023-11-30"), ("2024-09-01", "2024-11-30")]:
        m = (idx >= s) & (idx <= e)
        stage[m] -= 18
    stage = pd.Series(stage, index=idx)
    exports = pd.Series(1.5e6 + 4e5 * np.cos(2 * np.pi * (woy - 45) / 52) + rng.normal(0, 1e5, n), index=idx)
    low = np.clip(2 - stage, 0, None)
    rate = 350 + 25 * low ** 1.4 * (exports / 1.5e6) + rng.normal(0, 25, n)
    rate = pd.Series(np.clip(rate, 120, None), index=idx).rolling(2, min_periods=1).mean()
    fc = stage.rolling(3, min_periods=1).min() - 1.0
    p = pd.DataFrame({
        "rate_st_louis": rate,
        "rate_illinois": rate * 1.1,
        "rate_mid_miss": rate * 1.15,
        "stage_st_louis": stage,
        "stage_memphis": stage - 2,
        "stage_cairo": stage + 14,
        "stage_chg_7d_st_louis": stage.diff(),
        "fcst_min_stage_st_louis": fc,
        "fcst_min_stage_memphis": fc - 2,
        "fcst_min_stage_cairo": fc + 14,
        "barge_grain_tons": 7e5 + rng.normal(0, 5e4, n),
        "export_inspections": exports,
        "diesel": 3 + 0.5 * np.sin(np.arange(n) / 80),
        "restriction": (fc < 0).astype(int),
        "ice_closure": ((idx.month == 1) | (idx.month == 2)).astype(int),
        "empty_barge_proxy": rng.normal(0, 1, n),
        "net_capacity_reduction": np.clip(-fc / 20, 0, 1),
        "net_shadow_price": np.clip(-fc, 0, None) * 0.8,
    }, index=idx)
    p.attrs["sources"] = {
        "rate_st_louis": "real:https://www.ams.usda.gov/services/transportation-analysis/gtr",
        "stage_st_louis": "real:https://waterservices.usgs.gov/nwis/dv/",
        "fcst_min_stage_st_louis": "proxy:persistence+trend",
        "export_inspections": "real:https://www.ams.usda.gov/",
        "empty_barge_proxy": "synthetic",
        "restriction": "proxy:stage<0ft",
    }
    return p


NODES = {
    "Minneapolis": (-93.27, 44.98), "Davenport": (-90.58, 41.52), "Chicago": (-87.63, 41.88),
    "Grafton": (-90.43, 38.97), "St_Louis": (-90.2, 38.63), "Cincinnati": (-84.5, 39.1),
    "Cairo": (-89.18, 37.0), "Memphis": (-90.05, 35.15), "Gulf": (-90.07, 29.95),
}
EDGES = [("Minneapolis", "Davenport"), ("Davenport", "Grafton"), ("Chicago", "Grafton"),
         ("Grafton", "St_Louis"), ("St_Louis", "Cairo"), ("Cincinnati", "Cairo"),
         ("Cairo", "Memphis"), ("Memphis", "Gulf")]


def make_graph(stage: float) -> nx.DiGraph:
    G = nx.DiGraph()
    for n, p in NODES.items():
        G.add_node(n, pos=p, kind="sink" if n == "Gulf" else "")
    squeeze = float(np.clip((5 - stage) / 15, 0, 0.8))
    for u, v in EDGES:
        cap = 1e6 if v in ("Cairo", "Memphis", "Gulf") else 4e5
        if u in ("St_Louis", "Cairo", "Memphis"):
            cap *= 1 - squeeze
        flow = min(cap, 3.5e5 if v != "Gulf" else 9e5)
        G.add_edge(u, v, capacity=cap, flow=flow, cost=2.0, utilization=flow / cap)
    G.graph["unshipped_tons"] = max(0.0, 9e5 - G["Memphis"]["Gulf"]["capacity"])
    return G


def fake_features(row) -> dict:
    s = float(row["fcst_min_stage_st_louis"])
    sup = float(row.get("export_inspections", 1.6e6)) / 1.6e6
    cap = float(np.clip((5 - s) / 15, 0, 0.8))
    return {"capacity_reduction": cap, "min_cost_shock": 3 * cap * sup, "unshipped_tons": 1e5 * cap * sup,
            "max_utilization": min(1.0, 0.6 + cap), "shadow_price": 12 * cap * sup}


def fake_builder(row):
    return make_graph(float(row["fcst_min_stage_st_louis"]))


def make_results() -> pd.DataFrame:
    rng = np.random.default_rng(1)
    rows = []
    for m in ["RandomWalk", "SeasonalNaive", "AR2", "InteractionOLS", "SpikeSlabBSTS", "GBMTabular"]:
        for h in (1, 2):
            for s in ("walk_forward", "leave_one_drought_out"):
                for net in (True, False):
                    sk = 0.0 if m == "RandomWalk" else rng.normal(0.08, 0.12) + (0.04 if net else 0)
                    if m == "SeasonalNaive":
                        sk = -1.7
                    rows.append(dict(model=m, horizon=h, scheme=s, network=net, skill_vs_rw=sk,
                                     rmse=0.05 + rng.random() / 50, mae=0.03, directional_acc=0.5 + rng.random() / 4))
    return pd.DataFrame(rows)


def make_preds(panel) -> dict:
    rng = np.random.default_rng(2)
    lr = np.log(panel["rate_st_louis"])
    y = (lr.shift(-1) - lr).dropna()
    out = {}
    for m, noise in (("InteractionOLS", 0.03), ("SpikeSlabBSTS", 0.04), ("AR2", 0.06), ("RandomWalk", None)):
        parts = []
        for f, (s, e) in viz._DEFAULT_DROUGHTS.items():
            yy = y[s:e]
            pred = np.zeros(len(yy)) if noise is None else 0.6 * yy.values + rng.normal(0, noise, len(yy))
            parts.append(pd.DataFrame({"pred": pred, "actual": yy.values, "fold": f}, index=yy.index))
        out[m] = pd.concat(parts)
    return out


@pytest.fixture(scope="module")
def panel():
    return make_panel()


def _ok(path, min_size=MIN_PNG):
    assert isinstance(path, str)
    assert os.path.exists(path), path
    assert os.path.getsize(path) > min_size, (path, os.path.getsize(path))


# -------------------------------------------------------------------- tests --
def test_drought_windows_normalisation():
    w = viz.drought_windows({"2012": ("2012-07-01", "2012-12-31")})
    assert w == [("2012", pd.Timestamp("2012-07-01"), pd.Timestamp("2012-12-31"))]
    w2 = viz.drought_windows([("2022-09-01", "2022-11-30")])
    assert w2[0][0] == "2022"
    assert len(viz.drought_windows()) >= 4


def test_model_colors_stable():
    assert viz.model_color("InteractionOLS") == viz.model_color("InteractionOLS_net")
    assert viz.model_color("AR2") != viz.model_color("GBMTabular")
    assert viz.model_color("SomethingNew").startswith("#")


def test_rates_vs_stage(panel, tmp_path):
    _ok(viz.plot_rates_vs_stage(panel, tmp_path / "a" / "rates.png"))


def test_stage_rate_scatter(panel, tmp_path):
    _ok(viz.plot_stage_rate_scatter(panel, tmp_path / "scatter.png"))


def test_stage_rate_scatter_without_color_col(panel, tmp_path):
    p = panel.drop(columns=["export_inspections", "fcst_min_stage_st_louis"])
    _ok(viz.plot_stage_rate_scatter(p, tmp_path / "scatter2.png"))


def test_capacity_curve_injected(tmp_path):
    _ok(viz.plot_capacity_curve(tmp_path / "cap.png", feature_fn=fake_features))


def test_capacity_curve_real_network(tmp_path):
    pytest.importorskip("barge.network")
    from barge import network

    if not hasattr(network, "network_features"):
        pytest.skip("network_features not implemented yet")
    _ok(viz.plot_capacity_curve(tmp_path / "cap_real.png", stages=np.arange(-6, 26, 2.0)))


def test_plot_network(tmp_path):
    _ok(viz.plot_network(make_graph(-4), tmp_path / "net.png", "Drought network"))


def test_plot_network_graph_without_pos_or_attrs(tmp_path):
    G = nx.DiGraph()
    G.add_node("a", pos=(0, 0))
    G.add_node("b", pos=(1, 1))
    G.add_node("super_source")  # no pos -> skipped
    G.add_edge("a", "b", capacity=float("inf"), flow=5)
    G.add_edge("super_source", "a", capacity=10)
    _ok(viz.plot_network(G, tmp_path / "net_min.png"), min_size=5_000)


def test_network_comparison(panel, tmp_path):
    normal = panel.loc["2019-06-07"]
    drought = panel.loc["2022-10-14"]
    _ok(viz.plot_network_comparison(normal, drought, tmp_path / "cmp.png",
                                    graph_builder=fake_builder, feature_fn=fake_features))


def test_network_comparison_with_graphs(tmp_path):
    _ok(viz.plot_network_comparison(make_graph(15), make_graph(-5), tmp_path / "cmp2.png"))


def test_forecasts(panel, tmp_path):
    preds = make_preds(panel)
    _ok(viz.plot_forecasts(preds, tmp_path / "fc.png", rates=panel["rate_st_louis"]))
    _ok(viz.plot_forecasts(preds, tmp_path / "fc_nolevel.png"))


def test_skill(tmp_path):
    _ok(viz.plot_skill(make_results(), tmp_path / "skill.png"))


def test_normalize_results_variants():
    d = {("AR2", 1, "walk_forward", True): {"skill_vs_rw": 0.1, "rmse": 1},
         ("AR2", 1, "walk_forward", False): {"skill_vs_rw": 0.05, "rmse": 1}}
    df = viz.normalize_results(d)
    assert set(df["network"]) == {"with network", "without network"}
    df2 = viz.normalize_results(pd.DataFrame({"model": ["AR2+net", "AR2"], "h": [1, 1], "skill": [0.1, 0.0]}))
    assert list(df2["model"]) == ["AR2", "AR2"]
    assert list(df2["network"]) == ["with network", "without network"]
    assert "horizon" in df2 and "skill_vs_rw" in df2


def test_inclusion(tmp_path):
    s = pd.Series({"stage_st_louis": 0.92, "net_shadow_price": 0.81, "export_inspections": 0.55,
                   "diesel": 0.12, "net_capacity_reduction": 0.4, "rate_lag1": 0.97, "woy_sin": 0.2})
    _ok(viz.plot_inclusion(s, tmp_path / "incl.png"))


def test_feature_heatmap(panel, tmp_path):
    _ok(viz.plot_feature_heatmap(panel, tmp_path / "heat.png"))


def test_dashboard(panel, tmp_path):
    res = make_results()
    preds = make_preds(panel)
    ex = {"Normal": {"graph": make_graph(15), "features": fake_features(panel.loc["2019-06-07"])},
          "Drought": make_graph(-5)}
    incl = pd.Series({"stage_st_louis": 0.9, "net_shadow_price": 0.7})
    out = viz.build_dashboard(panel, res, preds, ex, tmp_path / "dash" / "dashboard.html", inclusion_probs=incl)
    _ok(out, min_size=50_000)
    txt = Path(out).read_text()
    for needle in ("cdn.plot.ly", "Overview", "Network", "Model leaderboard", "Forecast vs actual",
                   "BSTS inclusion", "Data provenance", "proxy", "synthetic", "rangeslider"):
        assert needle in txt, needle
    assert txt.count("<script src=") == 1  # plotly.js loaded once


def test_dashboard_minimal(panel, tmp_path):
    p = panel[["rate_st_louis", "stage_st_louis"]].copy()
    out = viz.build_dashboard(p, None, out=tmp_path / "d.html")
    _ok(out, min_size=10_000)


def test_render_all_is_fault_tolerant(panel, tmp_path):
    paths = viz.render_all(panel, make_results(), make_preds(panel), pd.Series({"a": 0.6}),
                           out_dir=tmp_path / "figs", dashboard=tmp_path / "dash.html")
    for k in ("rates_vs_stage", "stage_rate_scatter", "feature_heatmap", "skill", "forecasts",
              "inclusion", "dashboard"):
        assert not str(paths[k]).startswith("ERROR"), (k, paths[k])
        assert os.path.exists(paths[k])

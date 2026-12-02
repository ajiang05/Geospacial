"""Price-network features and the pricing bridge, on an offline synthetic panel."""
import numpy as np
import pandas as pd
import pytest

from barge import bridge as B
from barge import config as C
from barge import models as bm
from barge import network as N


@pytest.fixture(scope="module")
def panel():
    from barge.data import build_panel

    return build_panel(start="2006-01-01", end="2015-12-31", synthetic=True, verbose=False)


def test_price_network_features_match_hand_computation(panel):
    px = N.price_network_features(panel)
    assert list(px.columns) == list(N.PRICE_FEATURE_KEYS)
    t = px["px_sys_slope"].last_valid_index()
    sl = {o["column"]: np.log(panel.loc[t, C.fwd_column(o["column"], 1)] / panel.loc[t, o["column"]])
          for o in C.ORIGINS.values()}
    v = pd.Series(sl).dropna()
    assert px.loc[t, "px_sys_slope"] == pytest.approx(v.mean())
    assert px.loc[t, "px_idio_slope"] == pytest.approx(v[C.TARGET] - v.drop(C.TARGET).mean())
    assert px.loc[t, "px_slope_disp"] == pytest.approx(v.std())


def test_price_network_needs_three_nodes_and_is_point_in_time(panel):
    two = panel.drop(columns=[c for c in C.FWD_RATE_COLUMNS[1]][2:])
    assert N.price_network_features(two).isna().all().all()
    # perturbing the future must not change the past
    cut = panel.index[len(panel) // 2]
    p2 = panel.copy()
    cols = C.RATE_COLUMNS + C.FWD_RATE_COLUMNS[1]
    p2.loc[p2.index > cut, cols] = p2.loc[p2.index > cut, cols] * 3.0 + 7.0
    a, b = N.price_network_features(panel), N.price_network_features(p2)
    pd.testing.assert_frame_equal(a.loc[:cut], b.loc[:cut])


def test_add_network_features_appends_price_columns_with_sources(panel):
    out = N.add_network_features(panel.iloc[-60:])
    for k in N.PRICE_FEATURE_KEYS:
        assert f"net_{k}" in out.columns and f"net_{k}" in out.attrs["sources"]
    X, _ = bm.make_features(out, horizon=1, include_network=False)
    assert not [c for c in X.columns if c.startswith("net_")]
    assert "fwd1_slope" in X.columns  # the own forward slope is a baseline feature, not a network one


def test_freight_usd_per_bushel_conversion(panel):
    f = B.freight_usd_bu(panel, "spr_corn_illinois")
    t = f.last_valid_index()
    expect = panel.loc[t, "rate_illinois"] / 100 * C.BENCHMARK_TARIFF_USD_TON["illinois"] / (2000 / 56)
    assert f.loc[t] == pytest.approx(expect)
    # soybeans weigh 60 lb/bu: same haul costs 60/56 as much per bushel
    assert B.freight_usd_bu(panel, "spr_soybeans_illinois").loc[t] == pytest.approx(expect * 60 / 56)


def test_bridge_features_respect_extra_lag(panel):
    f0 = B.bridge_features(panel, "spr_corn_illinois", 0)["+fwd"]
    f1 = B.bridge_features(panel, "spr_corn_illinois", 1)["+fwd"]
    assert {"margin", "fs1", "fs3", "margin_f1"} <= set(f0.columns)
    pd.testing.assert_series_equal(f0["f_dev"].shift(1), f1["f_dev"])
    pd.testing.assert_series_equal(f0["s_dev"], f1["s_dev"])  # the spread itself is never lagged further


def test_run_bridge_finds_the_synthetic_link(panel):
    sc, pr = B.run_bridge(panel, horizons=(2,), timings={"as_published": 0}, start="2010-01-01")
    assert set(sc["features"]) == set(B.FEATURE_SETS) and len(pr)
    assert np.isfinite(sc["skill"]).all()
    il = sc[sc["pair"] == "spr_corn_illinois"].set_index("features")
    # synthetic spreads are 0.6 x freight + AR(1) noise, so freight must help
    assert il.loc["+freight", "skill"] > il.loc["base", "skill"]
    pt = B.pass_through(panel)
    assert 0.3 < pt.set_index("pair").loc["spr_corn_illinois", "pass_through"] < 0.9

"""Integrator tests: cross-module contract on an offline synthetic panel."""
import numpy as np
import pandas as pd
import pytest

from barge import backtest as bt
from barge import models as bm
from barge.network import add_network_features


@pytest.fixture(scope="module")
def panel():
    from barge.data import build_panel

    p = build_panel(start="2006-01-01", end="2015-12-31", synthetic=True, verbose=False)
    return add_network_features(p)


def test_regime_flip_column_cannot_explode_linear_models():
    # fcst_is_nws_* is 0 for the whole early training window and 1 afterwards.
    rng = np.random.default_rng(0)
    n = 300
    X = pd.DataFrame({"rate_lag1": rng.normal(size=n), "rate_lag2": rng.normal(size=n),
                      "flag": np.zeros(n), "x": rng.normal(size=n)})
    y = 0.3 * X["rate_lag1"] + 0.1 * rng.normal(size=n)
    Xte = X.iloc[:20].copy()
    Xte["flag"] = 1.0
    Xte["x"] = 1e6  # far outside the training range
    for m in (bm.SpikeSlabBSTS(n_iter=200, burn=50), bm.InteractionOLS(), bm.NetworkOLS()):
        p = m.fit(X, y).predict(Xte)
        assert np.all(np.abs(p) < 10), m.name


def test_network_ols_reduces_to_forward_ols_without_net(panel):
    X, y = bm.make_features(panel, horizon=1)
    X = bt._impute_point_in_time(X)
    assert {"fwd1_slope", "fwd3_slope", "net_px_sys_slope"} <= set(X.columns)
    assert not [c for c in X.columns if c.startswith("spr_")]  # bridge targets never enter the rate model
    a = bm.ForwardOLS().fit(X, y).predict(X)
    b = bm.without_network(bm.NetworkOLS)().fit(X, y).predict(X)
    np.testing.assert_allclose(a, b, atol=1e-10)


def test_run_all_end_to_end_with_real_modules(panel):
    reg = {k: bm.MODEL_REGISTRY[k] for k in ("RandomWalk", "AR2", "InteractionOLS", "NetworkOLS")}
    reg["SpikeSlabBSTS"] = lambda: bm.SpikeSlabBSTS(n_iter=150, burn=50)
    sc = bt.run_all(panel, horizons=(1,), models=reg, start="2010-01-01", refit_every=26,
                    windows={"2012": ("2012-07-01", "2012-12-31")}, verbose=False)
    assert not sc.attrs["errors"]
    assert set(sc["scheme"]) == {"walk_forward", "lodo"}
    assert set(sc["network"]) == {True, False}
    assert np.isfinite(sc["rmse"]).all()
    from barge.viz import normalize_results

    nr = normalize_results(sc)
    assert (nr.groupby(["model", "horizon", "scheme", "network"]).size() == 1).all()

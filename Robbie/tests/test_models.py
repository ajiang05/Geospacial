"""Tests for barge.models on synthetic data (no network / real data needed)."""
import time

import numpy as np
import pandas as pd
import pytest

from barge.models import (
    AR2,
    HAS_PROPHET,
    MODEL_REGISTRY,
    NETWORK_ABLATION,
    DropColumns,
    GBMTabular,
    InteractionOLS,
    RandomWalk,
    SeasonalNaive,
    SpikeSlabBSTS,
    make_features,
    network_ablation,
)


def synthetic_panel(n=400, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2010-01-01", periods=n, freq="W-FRI", name="week")
    woy = idx.isocalendar().week.to_numpy()
    stage = 10 + 8 * np.sin(2 * np.pi * woy / 52) + rng.normal(0, 2, n)
    exports = 1e6 * (1 + 0.3 * np.cos(2 * np.pi * woy / 52)) + rng.normal(0, 1e5, n)
    lr = np.zeros(n)
    lr[0] = np.log(400)
    for t in range(1, n):
        lr[t] = lr[t - 1] + 0.2 * (np.log(400) - lr[t - 1]) * 0.1 - 0.01 * (stage[t - 1] - 10) / 8 + rng.normal(0, 0.05)
    panel = pd.DataFrame(
        {
            "rate_st_louis": np.exp(lr),
            "rate_illinois": np.exp(lr) * 1.1,
            "stage_st_louis": stage,
            "fcst_min_stage_st_louis": stage - 1,
            "export_inspections": exports,
            "diesel": 3 + rng.normal(0, 0.1, n),
            "restriction": (stage < 2).astype(int),
            "net_capacity_reduction": np.clip(-(stage - 10) / 20, 0, 1),
            "net_shadow_price": rng.normal(0, 1, n),
        },
        index=idx,
    )
    panel.iloc[5:9, panel.columns.get_loc("diesel")] = np.nan
    return panel


# ---------------------------------------------------------------- features
@pytest.mark.parametrize("h", [1, 2])
def test_make_features_target_and_lags(h):
    panel = synthetic_panel()
    X, y = make_features(panel, horizon=h)
    lr = np.log(panel["rate_st_louis"])
    assert len(X) == len(y) == len(panel) - h
    assert X.index.equals(y.index)
    t = X.index[50]
    i = panel.index.get_loc(t)
    assert y.loc[t] == pytest.approx(lr.iloc[i + h] - lr.iloc[i])
    assert X.loc[t, "rate_lag1"] == pytest.approx(lr.iloc[i] - lr.iloc[i - 1])
    assert X.loc[t, "rate_lag2"] == pytest.approx(lr.iloc[i - 1] - lr.iloc[i - 2])
    assert X.loc[t, "sn_chg"] == pytest.approx(lr.iloc[i + h - 52] - lr.iloc[i - 52]) if i >= 52 else True
    for c in ["ma4_ratio", "woy_sin", "woy_cos", "stage_st_louis", "export_inspections", "net_capacity_reduction"]:
        assert c in X.columns
    assert not any(c.startswith("rate_") and c not in ("rate_lag1", "rate_lag2") for c in X.columns)


def test_make_features_no_lookahead():
    """Perturbing data after t must not change X at t."""
    panel = synthetic_panel()
    X1, _ = make_features(panel.astype(float), horizon=2)
    p2 = panel.astype(float)
    cut = panel.index[200]
    p2.loc[p2.index > cut] *= 1.7
    X2, _ = make_features(p2, horizon=2)
    pd.testing.assert_frame_equal(X1.loc[:cut], X2.loc[:cut])


def test_make_features_network_toggle():
    X, _ = make_features(synthetic_panel(), include_network=False)
    assert not any(c.startswith("net_") for c in X.columns)


# ---------------------------------------------------------------- baselines
def test_baselines_shapes_and_nan_robust():
    X, y = make_features(synthetic_panel(), horizon=1)
    tr, te = slice(0, 300), slice(300, None)
    for name, factory in MODEL_REGISTRY.items():
        if name == "Prophet":
            continue  # covered separately (slow)
        m = factory()
        assert isinstance(m.name, str)
        m.fit(X.iloc[tr], y.iloc[tr])
        p = m.predict(X.iloc[te])
        assert isinstance(p, np.ndarray) and p.shape == (len(X.iloc[te]),)
        assert np.isfinite(p).all(), name
    assert np.all(RandomWalk().fit(X, y).predict(X) == 0)
    sn = SeasonalNaive().predict(X)
    assert np.allclose(sn, X["sn_chg"].fillna(0))


def test_ar2_recovers_coefficients():
    rng = np.random.default_rng(3)
    n = 3000
    X = pd.DataFrame({"rate_lag1": rng.normal(size=n), "rate_lag2": rng.normal(size=n)})
    y = 0.01 + 0.5 * X["rate_lag1"] - 0.2 * X["rate_lag2"] + rng.normal(0, 0.1, n)
    m = AR2().fit(X, y)
    assert m.coef_ == pytest.approx([0.01, 0.5, -0.2], abs=0.02)


def test_interaction_ols_recovers_interaction():
    rng = np.random.default_rng(4)
    n = 2000
    stage = rng.normal(10, 5, n)
    exports = rng.normal(1e6, 2e5, n)
    X = pd.DataFrame({"rate_lag1": rng.normal(0, 0.05, n), "rate_lag2": rng.normal(0, 0.05, n),
                      "stage_st_louis": stage, "export_inspections": exports})
    zs = (stage - stage.mean()) / stage.std()
    ze = (exports - exports.mean()) / exports.std()
    y = 0.3 * X["rate_lag1"] - 0.02 * zs + 0.01 * ze - 0.03 * zs * ze + rng.normal(0, 0.01, n)
    X.iloc[:20, 2] = np.nan  # NaN robustness
    m = InteractionOLS().fit(X, y)
    c = m.coef_named_
    assert c["stage_x_export"] == pytest.approx(-0.03, abs=0.004)
    assert c["stage_st_louis"] == pytest.approx(-0.02, abs=0.004)
    # interaction model beats a no-interaction fit out of sample
    Xte = X.iloc[1500:]
    err_int = np.mean((m.predict(Xte) - y.iloc[1500:]) ** 2)
    assert err_int < np.mean((AR2().fit(X, y).predict(Xte) - y.iloc[1500:]) ** 2)


# ---------------------------------------------------------------- spike-and-slab
def _sparse_problem(n=600, p=25, seed=1):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.standard_normal((n, p)), columns=[f"x{i}" for i in range(p)])
    beta = np.zeros(p)
    true = [j for j in (0, 5, 10) if j < p] or [0]
    beta[true] = [0.8, -0.5, 0.3][: len(true)]
    y = pd.Series(X.to_numpy() @ beta + 0.5 * rng.standard_normal(n))
    return X, y, beta


def test_spike_slab_recovers_sparse_coefficients_fast():
    X, y, beta = _sparse_problem()
    t0 = time.time()
    m = SpikeSlabBSTS(n_iter=1000, burn=300, seed=0).fit(X, y)
    assert time.time() - t0 < 10
    ip = m.inclusion_probs_
    assert isinstance(ip, pd.Series) and list(ip.index) == list(X.columns)
    assert (ip[["x0", "x5", "x10"]] > 0.95).all()
    assert ip.drop(["x0", "x5", "x10"]).max() < 0.5
    assert ip.drop(["x0", "x5", "x10"]).mean() < 0.1
    # standardized coefs ~ beta (features are ~unit variance)
    assert m.coef_mean_[["x0", "x5", "x10"]].to_numpy() == pytest.approx([0.8, -0.5, 0.3], abs=0.08)


def test_spike_slab_seeded_and_interval():
    X, y, _ = _sparse_problem(n=300, p=10)
    a = SpikeSlabBSTS(n_iter=300, burn=100, seed=7).fit(X, y).predict(X)
    b = SpikeSlabBSTS(n_iter=300, burn=100, seed=7).fit(X, y).predict(X)
    assert np.allclose(a, b)
    m = SpikeSlabBSTS(n_iter=400, burn=100, seed=1).fit(X.iloc[:250], y.iloc[:250])
    iv = m.predict_interval(X.iloc[250:], alpha=0.1)
    assert list(iv.columns) == ["mean", "lower", "upper"]
    assert (iv["lower"] < iv["mean"]).all() and (iv["mean"] < iv["upper"]).all()
    cover = ((y.iloc[250:] >= iv["lower"].values) & (y.iloc[250:] <= iv["upper"].values)).mean()
    assert 0.75 < cover <= 1.0


def test_spike_slab_forced_and_local_level():
    X, y = make_features(synthetic_panel(), horizon=1)
    m = SpikeSlabBSTS(n_iter=300, burn=100, state="local_level").fit(X, y)
    assert m.inclusion_probs_["rate_lag1"] == 1.0 and m.inclusion_probs_["rate_lag2"] == 1.0
    assert np.isfinite(m.predict(X)).all()


def test_spike_slab_handles_nan_and_constant_columns():
    X, y, _ = _sparse_problem(n=200, p=6)
    X["const"] = 1.0
    X.iloc[::7, 0] = np.nan
    m = SpikeSlabBSTS(n_iter=200, burn=50).fit(X, y)
    assert np.isfinite(m.predict(X)).all()


# ---------------------------------------------------------------- GBM / ablation
def test_gbm_learns_nonlinearity():
    rng = np.random.default_rng(5)
    n = 1500
    X = pd.DataFrame({"a": rng.uniform(-2, 2, n), "b": rng.normal(size=n)})
    y = np.where(X["a"] < 0, -0.1, 0.1) + rng.normal(0, 0.02, n)
    m = GBMTabular().fit(X.iloc[:1000], y[:1000])
    assert np.corrcoef(m.predict(X.iloc[1000:]), y[1000:])[0, 1] > 0.9


def test_network_ablation_drops_net_columns():
    X, y = make_features(synthetic_panel(), horizon=1)
    seen = {}

    class Spy(RandomWalk):
        def fit(self, X, y):
            seen["cols"] = list(X.columns)
            return self

    m = DropColumns(Spy()).fit(X, y)
    assert not any(c.startswith("net_") for c in seen["cols"])
    assert m.name.endswith("-noNet")
    fac = network_ablation(models=["SpikeSlabBSTS"])
    assert set(fac) == {("SpikeSlabBSTS", True), ("SpikeSlabBSTS", False)}
    m2 = NETWORK_ABLATION["SpikeSlabBSTS"]["without_net"]()
    m2.model.n_iter, m2.model.burn = 200, 50
    m2.fit(X, y)
    assert not any(c.startswith("net_") for c in m2.inclusion_probs_.index)


@pytest.mark.skipif(not HAS_PROPHET, reason="prophet not installed")
def test_prophet_runs():
    from barge.models import ProphetModel

    X, y = make_features(synthetic_panel(n=300), horizon=1)
    m = ProphetModel().fit(X.iloc[:250], y.iloc[:250])
    p = m.predict(X.iloc[250:])
    assert p.shape == (len(X) - 250,) and np.isfinite(p).all()


def test_spike_slab_group_inclusion():
    X, y, _ = _sparse_problem(n=300, p=10)
    X = X.rename(columns={"x0": "stage_a", "x1": "stage_b", "x2": "net_x"})
    m = SpikeSlabBSTS(n_iter=300, burn=100, seed=0).fit(X, y)
    g = m.group_inclusion_probs()
    assert "river stage / forecast" in g.index and "network (net_*)" in g.index
    # P(any member of the family) >= the largest individual member probability
    assert g["river stage / forecast"] >= m.inclusion_probs_[["stage_a", "stage_b"]].max() - 1e-12

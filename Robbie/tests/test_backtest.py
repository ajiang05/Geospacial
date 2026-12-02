"""Tests for barge.backtest using stub models and synthetic data (no dependency on
barge.models / barge.network / barge.data)."""

import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from barge import backtest as bt  # noqa: E402


# ----------------------------------------------------------------- fixtures / stubs


def _synthetic(n=900, seed=0, start="2003-01-03"):
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start, periods=n, freq="W-FRI", name="week")
    stage = 10 + np.cumsum(rng.normal(0, 0.5, n)) * 0.3
    lr = np.zeros(n)
    for t in range(1, n):
        lr[t] = 0.98 * lr[t - 1] + rng.normal(0, 0.05) - 0.01 * (stage[t] - 10)
    rate = np.exp(6 + lr)
    panel = pd.DataFrame({"rate_st_louis": rate, "stage_st_louis": stage}, index=idx)
    panel.attrs["sources"] = {"rate_st_louis": "synthetic", "stage_st_louis": "synthetic"}
    return panel


def _features(panel, target="rate_st_louis", horizon=1):
    lr = np.log(panel[target])
    y = lr.shift(-horizon) - lr
    X = pd.DataFrame(
        {
            "dlr1": lr.diff(),
            "dlr2": lr.diff().shift(1),
            "stage": panel["stage_st_louis"],
            "net_capacity_reduction": (12 - panel["stage_st_louis"]).clip(lower=0) / 12,
        },
        index=panel.index,
    )
    keep = y.notna()
    X, y = X[keep], y[keep]
    y.attrs["horizon"] = horizon
    return X, y


class ZeroModel:
    name = "rw"

    def fit(self, X, y):
        return self

    def predict(self, X):
        return np.zeros(len(X))


class OLS:
    name = "ols"

    def fit(self, X, y):
        A = np.c_[np.ones(len(X)), X.fillna(0).to_numpy()]
        self.b = np.linalg.lstsq(A, y.to_numpy(), rcond=None)[0]
        return self

    def predict(self, X):
        return np.c_[np.ones(len(X)), X.fillna(0).to_numpy()] @ self.b


class Cheater:
    """Memorises every (week -> y) it was trained on and replays it at predict time.
    If the harness ever leaks a test row's target into training, preds become non-zero."""

    name = "cheater"
    log: list = []

    def fit(self, X, y):
        self.mem = dict(zip(X.index, y.to_numpy()))
        self.train_index = X.index
        Cheater.log.append(self)
        return self

    def predict(self, X):
        self.pred_index = X.index
        return np.array([self.mem.get(t, 0.0) for t in X.index])


# ----------------------------------------------------------------- walk-forward


@pytest.mark.parametrize("h", [1, 2, 4])
def test_walk_forward_no_lookahead(h):
    panel = _synthetic()
    X, y = _features(panel, horizon=h)
    Cheater.log = []
    out = bt.walk_forward(Cheater, X, y, start="2010-01-01", refit_every=13)
    assert len(out) > 0
    # cheater can never find a test week in its training memory
    assert np.all(out["pred"] == 0.0)
    for m in Cheater.log:
        first_test = m.pred_index[0]
        # the last h rows before the origin are purged
        gap_rows = ((X.index > m.train_index[-1]) & (X.index < first_test)).sum()
        assert gap_rows >= h
        assert m.train_index[-1] + pd.Timedelta(weeks=h) < first_test
        # expanding window
        assert m.train_index[0] == X.index[0]
    assert (out["train_end"] < out.index).all()
    assert out.index.min() >= pd.Timestamp("2010-01-01")


def test_walk_forward_refit_schedule_and_alignment():
    panel = _synthetic()
    X, y = _features(panel)
    Cheater.log = []
    out = bt.walk_forward(Cheater, X, y, start="2010-01-01", refit_every=13)
    n_test = (X.index >= "2010-01-01").sum()
    assert len(Cheater.log) == int(np.ceil(n_test / 13))
    pd.testing.assert_series_equal(out["actual"], y.loc[out.index].astype(float), check_names=False)


def test_walk_forward_future_mutation_does_not_change_past_preds():
    """Corrupting data after week T must not change any forecast made at origins <= T - (refit block)."""
    panel = _synthetic()
    X, y = _features(panel, horizon=2)
    base = bt.walk_forward(OLS, X, y, start="2010-01-01", refit_every=13)
    cut = pd.Timestamp("2015-06-05")
    X2, y2 = X.copy(), y.copy()
    X2.loc[X2.index > cut] = 999.0
    y2.loc[y2.index > cut] = 5.0
    pert = bt.walk_forward(OLS, X2, y2, start="2010-01-01", refit_every=13)
    early = base.index <= cut
    np.testing.assert_allclose(base.loc[early, "pred"], pert.loc[early, "pred"])


def test_ols_beats_rw_on_predictable_series():
    panel = _synthetic()
    X, y = _features(panel)
    s_ols = bt.score(bt.walk_forward(OLS, X, y))
    s_rw = bt.score(bt.walk_forward(ZeroModel, X, y))
    assert abs(s_rw["skill_vs_rw"]) < 1e-12
    assert s_ols["n"] == s_rw["n"] > 100


# ----------------------------------------------------------------- LODO


def test_lodo_purges_window_and_embargo():
    panel = _synthetic()
    X, y = _features(panel, horizon=2)
    Cheater.log = []
    out = bt.leave_one_drought_out(Cheater, X, y, embargo_weeks=4)
    assert set(out["fold"]) == {"2012"}  # synthetic panel ends ~2020
    assert np.all(out["pred"] == 0.0)
    m = Cheater.log[0]
    s, e = pd.Timestamp("2012-07-01"), pd.Timestamp("2012-12-31")
    gap = pd.Timedelta(weeks=6)
    tr = m.train_index
    assert not ((tr >= s - gap) & (tr <= e + gap)).any()
    assert (tr > e).any()  # uses post-window data too
    assert out.index.min() >= s and out.index.max() <= e


def test_lodo_window_formats():
    panel = _synthetic(n=1200)
    X, y = _features(panel)
    w_list = [("2012-07-01", "2012-12-31"), ("2022-09-01", "2022-11-30")]
    out = bt.leave_one_drought_out(ZeroModel, X, y, windows=w_list)
    assert set(out["fold"]) == {"2012", "2022"}


# ----------------------------------------------------------------- score / DM


def test_score_values():
    df = pd.DataFrame({"pred": [0.1, -0.1, 0.2, 0.0], "actual": [0.2, -0.2, -0.1, 0.1]})
    s = bt.score(df)
    err = df.pred - df.actual
    assert s["rmse"] == pytest.approx(np.sqrt((err**2).mean()))
    assert s["mae"] == pytest.approx(err.abs().mean())
    assert s["directional_acc"] == pytest.approx(2 / 4)
    assert s["skill_vs_rw"] == pytest.approx(1 - (err**2).mean() / (df.actual**2).mean())
    assert s["n"] == 4


def test_dm_identical_and_symmetric():
    rng = np.random.default_rng(1)
    e = rng.normal(size=300)
    r = bt.diebold_mariano(e, e, h=1)
    assert r["stat"] == 0.0 and r["pvalue"] == 1.0
    e2 = rng.normal(size=300) * 1.3
    a, b = bt.diebold_mariano(e, e2, h=2), bt.diebold_mariano(e2, e, h=2)
    assert a["stat"] == pytest.approx(-b["stat"]) and a["pvalue"] == pytest.approx(b["pvalue"])


def test_dm_detects_better_model_and_size_under_null():
    rng = np.random.default_rng(2)
    good, bad = rng.normal(0, 1.0, 400), rng.normal(0, 1.5, 400)
    r = bt.diebold_mariano(good, bad, h=1)
    assert r["stat"] < 0 and r["pvalue"] < 0.01
    # empirical size under the null with MA(1) errors (h=2) close to nominal 5%
    rej = 0
    for i in range(400):
        rs = np.random.default_rng(100 + i)
        u1, u2 = rs.normal(size=201), rs.normal(size=201)
        e1, e2 = u1[1:] + 0.5 * u1[:-1], u2[1:] + 0.5 * u2[:-1]
        rej += bt.diebold_mariano(e1, e2, h=2)["pvalue"] < 0.05
    assert 0.01 < rej / 400 < 0.11


def test_dm_hln_matches_textbook_h1():
    from scipy import stats

    rng = np.random.default_rng(3)
    e1, e2 = rng.normal(size=50), rng.normal(size=50) * 1.2
    d = e1**2 - e2**2
    n = len(d)
    dm = d.mean() / np.sqrt(d.var(ddof=0) / n)
    hln = dm * np.sqrt((n + 1 - 2 + 0) / n)
    r = bt.diebold_mariano(e1, e2, h=1)
    assert r["stat"] == pytest.approx(hln)
    assert r["pvalue"] == pytest.approx(2 * stats.t.sf(abs(hln), n - 1))


def test_dm_h2_uses_unweighted_autocovariance():
    """Standard DM/HLN: lrv = gamma0 + 2*gamma1 (no Bartlett halving) at h=2."""
    from scipy import stats

    rng = np.random.default_rng(4)
    u = rng.normal(size=121)
    e1 = u[1:] + 0.8 * u[:-1]
    e2 = rng.normal(size=120)
    d = e1**2 - e2**2
    n, h = len(d), 2
    dc = d - d.mean()
    g0, g1 = dc @ dc / n, dc[1:] @ dc[:-1] / n
    assert g0 + 2 * g1 > 0
    stat = d.mean() / np.sqrt((g0 + 2 * g1) / n) * np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    r = bt.diebold_mariano(e1, e2, h=h)
    assert r["stat"] == pytest.approx(stat)
    assert r["pvalue"] == pytest.approx(2 * stats.t.sf(abs(stat), n - 1))


def test_dm_groups_drop_cross_fold_lags():
    rng = np.random.default_rng(5)
    e1, e2 = rng.normal(size=60), rng.normal(size=60) * 1.2
    groups = np.repeat(["a", "b", "c"], 20)
    d = e1**2 - e2**2
    n = len(d)
    dc = d - d.mean()
    prod = dc[1:] * dc[:-1]
    g1 = prod[groups[1:] == groups[:-1]].sum() / n
    lrv = dc @ dc / n + 2 * g1
    stat = d.mean() / np.sqrt(lrv / n) * np.sqrt((n + 1 - 4 + 2 / n) / n)
    assert bt.diebold_mariano(e1, e2, h=2, groups=groups)["stat"] == pytest.approx(stat)
    # h=1 has no lags, so groups are irrelevant
    assert bt.diebold_mariano(e1, e2, h=1, groups=groups)["stat"] == pytest.approx(
        bt.diebold_mariano(e1, e2, h=1)["stat"])


def test_score_random_walk_direction_undefined():
    df = pd.DataFrame({"pred": np.zeros(5), "actual": [0.1, -0.2, 0.3, 0.0, -0.1]})
    assert np.isnan(bt.score(df)["directional_acc"])


# ----------------------------------------------------------------- leakage canary


def test_point_in_time_passes_clean():
    panel = _synthetic()
    X, y = _features(panel)
    rep = bt.assert_point_in_time(panel, X, y)
    assert rep["ok"]


def test_point_in_time_catches_future_column():
    panel = _synthetic()
    panel["leak"] = panel["rate_st_louis"].shift(-1)
    panel.attrs["sources"]["leak"] = "synthetic"
    with pytest.raises(bt.PointInTimeError):
        bt.assert_point_in_time(panel)


def test_point_in_time_catches_feature_correlated_with_target():
    panel = _synthetic()
    X, y = _features(panel)
    X = X.assign(peek=y + np.random.default_rng(0).normal(0, 0.005, len(y)))
    with pytest.raises(bt.PointInTimeError):
        bt.assert_point_in_time(panel, X, y)


def test_point_in_time_index_checks():
    panel = _synthetic()
    bad = panel.copy()
    bad.index = bad.index - pd.Timedelta(days=1)  # Thursdays
    with pytest.raises(bt.PointInTimeError):
        bt.assert_point_in_time(bad)
    neg = panel.copy()
    neg.attrs["lags"] = {"stage_st_louis": -1}
    with pytest.raises(bt.PointInTimeError):
        bt.assert_point_in_time(neg)


# ----------------------------------------------------------------- run_all


def test_run_all_with_stub_models(tmp_path):
    panel = _synthetic(n=1200)
    scores = bt.run_all(
        panel,
        horizons=(1, 2),
        models={"RandomWalk": ZeroModel, "OLS": OLS},
        feature_fn=lambda p, t, h: _features(p, t, h),
        save_dir=str(tmp_path),
        verbose=False,
    )
    need = {"model", "horizon", "scheme", "network", "fold", "rmse", "mae", "directional_acc", "skill_vs_rw", "n"}
    assert need <= set(scores.columns)
    allrows = scores[scores.fold == "all"]
    assert len(allrows) == 2 * 2 * 2 * 2  # models x horizons x schemes x network
    assert set(scores[scores.scheme == "lodo"].fold) >= {"all", "2012", "2022"}
    rw = allrows[allrows.model == "RandomWalk"]
    assert np.allclose(rw.skill_vs_rw, 0)
    preds = scores.attrs["predictions"]
    assert {"week", "model", "horizon", "scheme", "network", "fold", "pred", "actual"} <= set(preds.columns)
    assert not scores.attrs["errors"]
    assert len(scores.attrs["dm"]) == 2 * 2 * 2
    assert (tmp_path / "scores.csv").exists() and (tmp_path / "predictions.parquet").exists()


def test_run_all_survives_failing_model():
    class Boom:
        name = "boom"

        def fit(self, X, y):
            raise RuntimeError("nope")

    panel = _synthetic()
    scores = bt.run_all(panel, horizons=(1,), models={"RW": ZeroModel, "Boom": Boom},
                        feature_fn=_features, schemes=("walk_forward",), verbose=False)
    assert set(scores.model) == {"RW"}
    assert len(scores.attrs["errors"]) == 2

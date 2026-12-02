"""Point-in-time backtest harness for the barge freight forecasting project.

Public API (see the shared contract):

    walk_forward(model_factory, X, y, start='2010-01-01', refit_every=13, horizon=None)
        -> DataFrame[pred, actual] indexed by forecast origin week
    leave_one_drought_out(model_factory, X, y, windows=DROUGHT_WINDOWS, embargo_weeks=4, horizon=None)
        -> DataFrame[pred, actual, fold]
    score(df) -> dict(rmse, mae, directional_acc, skill_vs_rw, n)
    diebold_mariano(e1, e2, h=1, loss='mse') -> dict(stat, pvalue, mean_diff, n, h)
    assert_point_in_time(panel, X=None, y=None, target='rate_st_louis', ...) -> report dict (raises on violation)
    run_all(panel, horizons=(1, 2), ...) -> tidy DataFrame of scores
        (predictions in .attrs['predictions'], DM tests in .attrs['dm'], failures in .attrs['errors'])

Timing conventions
------------------
Row t of X holds information available by Friday t. y_t = log(rate_{t+h}) - log(rate_t),
so the target of row j is only *known* at week j+h. When forecasting from origin i we may
train only on rows whose targets are realised by i. We follow the contract's conservative
rule and drop the last ``h`` rows before the origin, i.e. train on positions ``[0, i-h)``
(one week more conservative than strictly necessary, which also absorbs the USDA
publication lag of the rate series).

``barge.models`` and ``barge.network`` are imported lazily (only inside ``run_all``) so this
module can be used and tested with stub models and synthetic data.
"""

from __future__ import annotations

import math
import time
import warnings
from typing import Any, Callable, Iterable, Mapping

import numpy as np
import pandas as pd

__all__ = [
    "DEFAULT_DROUGHT_WINDOWS",
    "PointInTimeError",
    "walk_forward",
    "leave_one_drought_out",
    "score",
    "diebold_mariano",
    "assert_point_in_time",
    "run_all",
    "infer_horizon",
    "drop_network_columns",
]

# Fallback only; the canonical definition lives in barge.config.DROUGHT_WINDOWS.
DEFAULT_DROUGHT_WINDOWS: dict[str, tuple[str, str]] = {
    "2012": ("2012-07-01", "2012-12-31"),
    "2022": ("2022-09-01", "2022-11-30"),
    "2023": ("2023-09-01", "2023-11-30"),
    "2024": ("2024-09-01", "2024-11-30"),
}

TARGET_DEFAULT = "rate_st_louis"


class PointInTimeError(AssertionError):
    """Raised when a point-in-time / leakage check fails."""


# --------------------------------------------------------------------------- helpers


def _get_drought_windows() -> Any:
    try:
        from barge.config import DROUGHT_WINDOWS  # type: ignore

        return DROUGHT_WINDOWS
    except Exception:
        return DEFAULT_DROUGHT_WINDOWS


def _normalize_windows(windows: Any) -> list[tuple[str, pd.Timestamp, pd.Timestamp]]:
    """Accept dict name->(start,end) / dict name->{'start','end'} / list of (start,end) or (name,start,end)."""
    if windows is None:
        windows = _get_drought_windows()
    out: list[tuple[str, pd.Timestamp, pd.Timestamp]] = []
    if isinstance(windows, Mapping):
        items = list(windows.items())
    else:
        items = []
        for w in windows:
            if isinstance(w, Mapping):
                name = str(w.get("name", pd.Timestamp(w["start"]).year))
                items.append((name, (w["start"], w["end"])))
            elif len(w) == 3:
                items.append((str(w[0]), (w[1], w[2])))
            else:
                items.append((str(pd.Timestamp(w[0]).year), (w[0], w[1])))
    for name, val in items:
        if isinstance(val, Mapping):
            s, e = val["start"], val["end"]
        else:
            s, e = val[0], val[1]
        out.append((str(name), pd.Timestamp(s), pd.Timestamp(e)))
    return out


def infer_horizon(X: pd.DataFrame | None = None, y: pd.Series | None = None, default: int = 1) -> int:
    """Horizon from y.attrs/X.attrs['horizon'] (set by make_features if available), else default."""
    for obj in (y, X):
        if obj is not None:
            h = getattr(obj, "attrs", {}).get("horizon")
            if h is not None:
                return int(h)
    return int(default)


def _align(X: pd.DataFrame, y: pd.Series) -> tuple[pd.DataFrame, pd.Series]:
    if not isinstance(X.index, pd.DatetimeIndex):
        raise TypeError("X must have a DatetimeIndex")
    if not X.index.equals(y.index):
        common = X.index.intersection(y.index)
        X, y = X.loc[common], y.loc[common]
    if not X.index.is_monotonic_increasing:
        order = np.argsort(X.index.values, kind="stable")
        X, y = X.iloc[order], y.iloc[order]
    if X.index.has_duplicates:
        raise PointInTimeError("X index has duplicate weeks")
    mask = y.notna().to_numpy()
    return X.loc[mask], y.loc[mask]


def _predict(model, X: pd.DataFrame) -> np.ndarray:
    p = np.asarray(model.predict(X), dtype=float).reshape(-1)
    if p.shape[0] != len(X):
        raise ValueError(f"{getattr(model, 'name', model)} returned {p.shape[0]} preds for {len(X)} rows")
    return p


def drop_network_columns(X: pd.DataFrame, prefix: str = "net_") -> pd.DataFrame:
    return X.loc[:, [c for c in X.columns if not str(c).startswith(prefix)]]


def _impute_point_in_time(X: pd.DataFrame) -> pd.DataFrame:
    """Forward-fill (uses only the past), then fill leading gaps with 0. Drops all-NaN columns."""
    X = X.ffill()
    X = X.loc[:, X.notna().any()]
    return X.fillna(0.0)


# --------------------------------------------------------------------------- walk-forward


def walk_forward(
    model_factory: Callable[[], Any],
    X: pd.DataFrame,
    y: pd.Series,
    start: str | pd.Timestamp = "2010-01-01",
    refit_every: int = 13,
    horizon: int | None = None,
    min_train: int = 52,
    end: str | pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Expanding-window walk-forward forecast.

    At each refit origin i (every ``refit_every`` test weeks) a fresh model is fit on rows
    ``[0, i-h)`` and used to predict rows ``i .. i+refit_every-1``. Rows whose target overlaps
    the origin (the last ``h`` before it) are purged. Returns DataFrame[pred, actual] indexed
    by forecast-origin week, plus ``train_end`` (last training week used) for auditing.
    """
    if refit_every < 1:
        raise ValueError("refit_every must be >= 1")
    h = infer_horizon(X, y) if horizon is None else int(horizon)
    X, y = _align(X, y)
    idx = X.index
    test_pos = np.flatnonzero(idx >= pd.Timestamp(start))
    if end is not None:
        test_pos = test_pos[idx[test_pos] <= pd.Timestamp(end)]
    if len(test_pos) == 0:
        return pd.DataFrame(columns=["pred", "actual", "train_end"], index=pd.DatetimeIndex([], name="week"))

    preds = np.full(len(test_pos), np.nan)
    train_end = np.full(len(test_pos), np.datetime64("NaT", "ns"), dtype="datetime64[ns]")
    k = 0
    while k < len(test_pos):
        block = test_pos[k : k + refit_every]
        origin = block[0]
        n_train = origin - h  # positions [0, origin-h)
        if n_train >= min_train:
            model = model_factory()
            Xtr, ytr = X.iloc[:n_train], y.iloc[:n_train]
            # hard guard: every training target realised strictly before the origin
            assert Xtr.index[-1] < idx[origin] and n_train + h <= origin
            model.fit(Xtr, ytr)
            preds[k : k + len(block)] = _predict(model, X.iloc[block])
            train_end[k : k + len(block)] = np.datetime64(Xtr.index[-1])
        k += refit_every

    out = pd.DataFrame(
        {"pred": preds, "actual": y.iloc[test_pos].to_numpy(dtype=float), "train_end": train_end},
        index=pd.DatetimeIndex(idx[test_pos], name="week"),
    )
    out = out.dropna(subset=["pred"])
    out.attrs["horizon"] = h
    return out


# --------------------------------------------------------------------------- LODO (purged CV)


def leave_one_drought_out(
    model_factory: Callable[[], Any],
    X: pd.DataFrame,
    y: pd.Series,
    windows: Any = None,
    embargo_weeks: int = 4,
    horizon: int | None = None,
    min_train: int = 52,
) -> pd.DataFrame:
    """Leave-one-drought-out purged cross-validation.

    For each drought window [s, e]: test = rows with week in [s, e]; train = every row
    outside [s - (embargo+h) weeks, e + (embargo+h) weeks]. The ``h`` extra weeks before the
    window purge training rows whose *target* falls inside the test window; the extra weeks
    after it purge rows whose lagged-rate features overlap the test window.

    Note: this deliberately trains on data *after* the window as well (it measures
    out-of-regime generalisation, not tradable performance; use walk_forward for that).
    """
    h = infer_horizon(X, y) if horizon is None else int(horizon)
    X, y = _align(X, y)
    idx = X.index
    gap = pd.Timedelta(weeks=embargo_weeks + h)
    frames = []
    for name, s, e in _normalize_windows(windows):
        test = (idx >= s) & (idx <= e)
        if not test.any():
            warnings.warn(f"drought window {name} ({s.date()}..{e.date()}) has no rows; skipped")
            continue
        purge = (idx >= s - gap) & (idx <= e + gap)
        train = ~purge
        if train.sum() < min_train:
            warnings.warn(f"drought window {name}: only {train.sum()} training rows; skipped")
            continue
        model = model_factory()
        model.fit(X.loc[train], y.loc[train])
        p = _predict(model, X.loc[test])
        frames.append(
            pd.DataFrame(
                {"pred": p, "actual": y.loc[test].to_numpy(dtype=float), "fold": name},
                index=pd.DatetimeIndex(idx[test], name="week"),
            )
        )
    if not frames:
        return pd.DataFrame(columns=["pred", "actual", "fold"], index=pd.DatetimeIndex([], name="week"))
    out = pd.concat(frames)
    out.attrs["horizon"] = h
    return out


# --------------------------------------------------------------------------- scoring


def score(df: pd.DataFrame) -> dict[str, float]:
    """rmse, mae, directional_acc, skill_vs_rw (=1 - MSE/MSE_rw; RW predicts zero log change), n."""
    d = df[["pred", "actual"]].astype(float).dropna()
    n = len(d)
    if n == 0:
        return {"rmse": np.nan, "mae": np.nan, "directional_acc": np.nan, "skill_vs_rw": np.nan, "n": 0}
    err = d["pred"].to_numpy() - d["actual"].to_numpy()
    mse = float(np.mean(err**2))
    mse_rw = float(np.mean(d["actual"].to_numpy() ** 2))
    nz = d["actual"].to_numpy() != 0
    if np.all(d["pred"].to_numpy() == 0):
        dir_acc = np.nan  # a zero forecast (random walk) has no direction
    elif nz.any():
        dir_acc = float(np.mean(np.sign(d["pred"].to_numpy()[nz]) == np.sign(d["actual"].to_numpy()[nz])))
    else:
        dir_acc = np.nan
    return {
        "rmse": math.sqrt(mse),
        "mae": float(np.mean(np.abs(err))),
        "directional_acc": dir_acc,
        "skill_vs_rw": (1.0 - mse / mse_rw) if mse_rw > 0 else np.nan,
        "n": int(n),
    }


def diebold_mariano(e1, e2, h: int = 1, loss: str = "mse", groups=None) -> dict[str, float]:
    """Diebold-Mariano test of equal predictive accuracy with the Harvey-Leybourne-Newbold
    small-sample correction.

    d_t = L(e1_t) - L(e2_t). Long-run variance is the standard DM/HLN form
    gamma_0 + 2 * sum_{k=1}^{h-1} gamma_k with unit (rectangular) weights, since h-step
    forecast errors are MA(h-1) under the null; for h=1 it is the plain variance. Falls back
    to Bartlett weights only if the rectangular estimate is non-positive.

    Note: when pooled leave-one-drought-out predictions are passed, autocovariances are
    computed across fold boundaries unless ``groups`` (e.g. the LODO fold label per row) is
    given: then lag-k products are only summed over pairs inside the same group (fold-aware HAC).
    stat < 0 => model 1 more accurate. p-value is two-sided from Student t(n-1).
    """
    from scipy import stats

    e1 = np.asarray(e1, dtype=float).reshape(-1)
    e2 = np.asarray(e2, dtype=float).reshape(-1)
    if e1.shape != e2.shape:
        raise ValueError("e1 and e2 must have the same length")
    ok = np.isfinite(e1) & np.isfinite(e2)
    e1, e2 = e1[ok], e2[ok]
    g = None
    if groups is not None:
        g = np.asarray(groups).reshape(-1)
        if g.shape[0] != ok.shape[0]:
            raise ValueError("groups must have the same length as e1/e2")
        g = g[ok]
    if loss == "mse":
        d = e1**2 - e2**2
    elif loss == "mae":
        d = np.abs(e1) - np.abs(e2)
    else:
        raise ValueError("loss must be 'mse' or 'mae'")
    n = len(d)
    h = max(int(h), 1)
    res = {"stat": np.nan, "pvalue": np.nan, "mean_diff": float(d.mean()) if n else np.nan, "n": n, "h": h}
    if n < 3:
        return res
    dbar = d.mean()
    dc = d - dbar
    gammas = [float(dc @ dc) / n]
    for lag in range(1, h):
        if lag >= n:
            break
        prod = dc[lag:] * dc[:-lag]
        if g is not None:
            prod = prod[g[lag:] == g[:-lag]]  # only within-fold pairs
        gammas.append(float(prod.sum()) / n)
    # Standard DM / HLN: unweighted (rectangular) autocovariances up to lag h-1.
    lrv = gammas[0] + 2.0 * sum(gammas[1:])
    if lrv <= 0:
        # Fall back to Bartlett weights (guaranteed non-negative) only if needed.
        lrv = gammas[0] + 2.0 * sum((1.0 - k / h) * g for k, g in enumerate(gammas[1:], start=1))
    if lrv <= 0:
        if np.allclose(d, 0):
            res.update(stat=0.0, pvalue=1.0)
        return res
    dm = dbar / math.sqrt(lrv / n)
    hln = math.sqrt(max((n + 1 - 2 * h + h * (h - 1) / n) / n, 0.0))
    stat = dm * hln
    p = 2.0 * stats.t.sf(abs(stat), df=n - 1)
    res.update(stat=float(stat), pvalue=float(p))
    return res


# --------------------------------------------------------------------------- leakage guard


def assert_point_in_time(
    panel: pd.DataFrame | None = None,
    X: pd.DataFrame | None = None,
    y: pd.Series | None = None,
    target: str = TARGET_DEFAULT,
    horizon: int | None = None,
    corr_threshold: float = 0.9,
    future_lags: Iterable[int] = (1, 2, 3, 4),
    require_sources: bool = False,
    strict: bool = True,
) -> dict[str, Any]:
    """Heuristic point-in-time / leakage canary. Raises PointInTimeError (if strict) on violation.

    This is a GROSS-ERROR check only: it catches near-copies of the target, not realistic
    leaks (e.g. replacing stage with the realised future stage passes it). Point-in-time
    safety rests on the publication-lag mapping in barge/data/panel.py, which
    tests/test_data.py verifies per series against the raw files, plus future-perturbation
    tests on make_features / walk_forward.

    Checks
    1. Index: DatetimeIndex, sorted, unique, all Fridays (W-FRI).
    2. Metadata: panel.attrs['sources'] present and covers columns (warning, or error if
       require_sources); any lag metadata (attrs 'lags' / 'publication_lag_weeks') non-negative;
       sources for fcst_* columns must not claim realised stage.
    3. Canary A (panel): no column (other than the target) tracks the *future* target level
       much better than the current one: corr(x_t, target_{t+k}) > 0.99 and exceeds
       corr(x_t, target_t) by > 0.02 => looks like a shifted-future copy.
    4. Canary B (X, y): no feature has |corr(x_t, y_t)| > corr_threshold. Real weekly freight
       changes are far too noisy for any honest feature to explain >81% of variance.
    5. X never contains the raw target level of a future row (exact-match check on lead values).
    """
    problems: list[str] = []
    warns: list[str] = []
    report: dict[str, Any] = {"checks": [], "flagged": problems, "warnings": warns}

    def _check_index(obj, label):
        ix = obj.index
        if not isinstance(ix, pd.DatetimeIndex):
            problems.append(f"{label}: index is not a DatetimeIndex")
            return
        if not ix.is_monotonic_increasing:
            problems.append(f"{label}: index not sorted")
        if ix.has_duplicates:
            problems.append(f"{label}: duplicate index values")
        nonfri = int((ix.dayofweek != 4).sum())
        if nonfri:
            problems.append(f"{label}: {nonfri} index dates are not Fridays (contract: W-FRI)")
        report["checks"].append(f"{label}: index")

    if panel is not None:
        _check_index(panel, "panel")
        srcs = panel.attrs.get("sources")
        if not srcs:
            (problems if require_sources else warns).append("panel.attrs['sources'] missing")
        else:
            missing = [c for c in panel.columns if c not in srcs and not str(c).startswith("net_")]
            if missing:
                (problems if require_sources else warns).append(f"sources missing for columns: {missing}")
            for c, s in srcs.items():
                if str(c).startswith("fcst_") and "realized" in str(s).lower() and "proxy" not in str(s).lower():
                    problems.append(f"{c}: source claims realised (future) stage: {s}")
        for key in ("lags", "publication_lag_weeks", "lag_weeks"):
            lags = panel.attrs.get(key)
            if isinstance(lags, Mapping):
                neg = [c for c, v in lags.items() if v is not None and float(v) < 0]
                if neg:
                    problems.append(f"attrs['{key}'] has negative (future) lags for {neg}")
        report["checks"].append("panel: metadata")

        if target in panel.columns:
            # Compare week-over-week *changes*: an honest coincident/lagging series can share the
            # target's level trend, but its changes cannot predict the target's future changes
            # almost perfectly. A shifted-future copy has corr ~1 at some lead k.
            dl = pd.to_numeric(panel[target], errors="coerce").diff()
            num = panel.select_dtypes(include=[np.number])
            for c in num.columns:
                if c == target:
                    continue
                dx = num[c].diff()
                if dx.notna().sum() < 30 or not dx.std(skipna=True) > 0:
                    continue
                for k in future_lags:
                    ck = dx.corr(dl.shift(-k))
                    if pd.notna(ck) and abs(ck) > 0.95:
                        problems.append(
                            f"panel column {c!r}: weekly changes track {target} changes {k} week(s) ahead (corr {ck:.3f})"
                        )
                        break
            report["checks"].append("panel: future-level canary")

    if X is not None:
        _check_index(X, "X")
        if y is not None:
            Xa, ya = X.align(y, join="inner", axis=0)
            if ya.notna().sum() >= 30 and ya.std() > 0:
                num = Xa.select_dtypes(include=[np.number])
                for c in num.columns:
                    x = num[c]
                    if x.notna().sum() < 30 or x.std(skipna=True) == 0:
                        continue
                    r = x.corr(ya)
                    if pd.notna(r) and abs(r) > corr_threshold:
                        problems.append(f"feature {c!r} has |corr| {abs(r):.3f} with the future target y")
                report["checks"].append("X/y: target-correlation canary")
        if panel is not None and target in panel.columns:
            h = infer_horizon(X, y) if horizon is None else int(horizon)
            lead = pd.to_numeric(panel[target], errors="coerce").shift(-h).reindex(X.index)
            for c in X.select_dtypes(include=[np.number]).columns:
                x = X[c]
                both = x.notna() & lead.notna()
                if both.sum() >= 30 and np.allclose(x[both], lead[both]):
                    problems.append(f"feature {c!r} equals {target} at t+{h}")
            report["checks"].append("X: exact future-target copy")

    report["ok"] = not problems
    for w in warns:
        warnings.warn(f"assert_point_in_time: {w}")
    if problems and strict:
        raise PointInTimeError("point-in-time check failed:\n  - " + "\n  - ".join(problems))
    return report


# --------------------------------------------------------------------------- orchestration


def _model_registry() -> dict[str, Callable[[], Any]]:
    from barge import models as bm  # lazy

    return dict(bm.MODEL_REGISTRY)


def _make_features(panel, target, horizon):
    from barge.models import make_features  # lazy

    X, y = make_features(panel, target=target, horizon=horizon)
    y = y.copy()
    y.attrs["horizon"] = horizon
    return X, y


def run_all(
    panel: pd.DataFrame,
    horizons: Iterable[int] = (1, 2),
    models: Mapping[str, Callable[[], Any]] | Iterable[str] | None = None,
    schemes: Iterable[str] = ("walk_forward", "lodo"),
    network: Iterable[bool] = (True, False),
    target: str = TARGET_DEFAULT,
    start: str = "2010-01-01",
    refit_every: int = 13,
    windows: Any = None,
    embargo_weeks: int = 4,
    impute: bool = True,
    check_leakage: bool = True,
    feature_fn: Callable | None = None,
    save_dir: str | None = None,
    scores_name: str = "scores.csv",
    verbose: bool = True,
) -> pd.DataFrame:
    """Every model x horizon x scheme x {with, without network} -> tidy score table.

    Columns: model, horizon, scheme, network, fold, rmse, mae, directional_acc, skill_vs_rw, n
    (+ dm_stat_vs_rw, dm_p_vs_rw, seconds). For 'lodo' there is one row per drought fold plus a
    pooled fold='all'; walk_forward rows have fold='all'.

    Attached to the result:
      .attrs['predictions'] : long DataFrame [week, model, horizon, scheme, network, fold, pred, actual]
      .attrs['dm']          : DM tests, with-network vs without-network per model/horizon/scheme
      .attrs['errors']      : list of dicts for model runs that raised (run continues)
      .attrs['leakage']     : assert_point_in_time reports per horizon
    If save_dir is given, writes <scores_name> (default scores.csv), predictions.parquet, dm.csv there.

    Network ablation: the "without" arm simply drops every ``net_*`` column from X; the
    "with" arm requires net_ columns (added via barge.network.add_network_features if absent).
    If the panel has no net_ columns and the network module is unavailable, only network=False runs.
    """
    if models is None:
        registry = _model_registry()
    elif isinstance(models, Mapping):
        registry = dict(models)
    else:
        full = _model_registry()
        registry = {m: full[m] for m in models}

    network = tuple(network)
    if True in network and not any(str(c).startswith("net_") for c in panel.columns):
        try:
            from barge.network import add_network_features  # lazy

            panel = add_network_features(panel)
        except Exception as exc:  # depends on other builders
            warnings.warn(f"could not add network features ({exc!r}); network=True runs only if "
                          "the feature function itself produces net_* columns")

    feat = feature_fn or _make_features
    rows: list[dict] = []
    pred_frames: list[pd.DataFrame] = []
    errors: list[dict] = []
    leak_reports: dict[int, dict] = {}

    for h in horizons:
        X_full, y = feat(panel, target, h)
        y.attrs["horizon"] = h
        if check_leakage:
            leak_reports[h] = assert_point_in_time(panel, X_full, y, target=target, horizon=h)
        if impute:
            X_full = _impute_point_in_time(X_full)
        for net in network:
            X = X_full if net else drop_network_columns(X_full)
            if net and not any(str(c).startswith("net_") for c in X.columns):
                continue
            for name, factory in registry.items():
                for scheme in schemes:
                    t0 = time.perf_counter()
                    try:
                        if scheme == "walk_forward":
                            pr = walk_forward(factory, X, y, start=start, refit_every=refit_every, horizon=h)
                            pr = pr.assign(fold="all")
                        elif scheme == "lodo":
                            pr = leave_one_drought_out(
                                factory, X, y, windows=windows, embargo_weeks=embargo_weeks, horizon=h
                            )
                        else:
                            raise ValueError(f"unknown scheme {scheme!r}")
                    except Exception as exc:
                        errors.append({"model": name, "horizon": h, "scheme": scheme, "network": net, "error": repr(exc)})
                        if verbose:
                            print(f"[run_all] {name} h={h} {scheme} net={net} FAILED: {exc!r}")
                        continue
                    secs = time.perf_counter() - t0
                    folds = [("all", pr)]
                    if scheme == "lodo":
                        folds += [(f, g) for f, g in pr.groupby("fold", sort=False)]
                    for fold, g in folds:
                        sc = score(g)
                        dm = diebold_mariano(g["pred"] - g["actual"], -g["actual"], h=h,
                                             groups=g["fold"] if scheme == "lodo" else None)
                        rows.append(
                            {"model": name, "horizon": h, "scheme": scheme, "network": net, "fold": str(fold),
                             **sc, "dm_stat_vs_rw": dm["stat"], "dm_p_vs_rw": dm["pvalue"], "seconds": secs}
                        )
                    pf = pr[["pred", "actual", "fold"]].copy()
                    pf.index.name = "week"
                    pf = pf.reset_index().assign(model=name, horizon=h, scheme=scheme, network=net)
                    pred_frames.append(pf)
                    if verbose:
                        s_all = rows[-len(folds)]
                        print(f"[run_all] {name:>16} h={h} {scheme:<12} net={str(net):<5} "
                              f"rmse={s_all['rmse']:.4f} skill={s_all['skill_vs_rw']:+.3f} n={s_all['n']} ({secs:.1f}s)")

    cols = ["model", "horizon", "scheme", "network", "fold", "rmse", "mae", "directional_acc",
            "skill_vs_rw", "n", "dm_stat_vs_rw", "dm_p_vs_rw", "seconds"]
    scores = pd.DataFrame(rows, columns=cols)
    preds = (pd.concat(pred_frames, ignore_index=True) if pred_frames else
             pd.DataFrame(columns=["week", "pred", "actual", "fold", "model", "horizon", "scheme", "network"]))
    preds = preds[["week", "model", "horizon", "scheme", "network", "fold", "pred", "actual"]]
    dm_tab = _network_dm_table(preds)

    if save_dir is not None:
        import os

        os.makedirs(save_dir, exist_ok=True)
        scores.to_csv(os.path.join(save_dir, scores_name), index=False)
        preds.to_parquet(os.path.join(save_dir, "predictions.parquet"), index=False)
        dm_tab.to_csv(os.path.join(save_dir, "dm.csv"), index=False)

    scores.attrs["predictions"] = preds
    scores.attrs["dm"] = dm_tab
    scores.attrs["errors"] = errors
    scores.attrs["leakage"] = leak_reports
    return scores


def _network_dm_table(preds: pd.DataFrame) -> pd.DataFrame:
    """DM test (squared loss) of with-network vs without-network forecasts on matched weeks.
    stat < 0 => adding network features improved accuracy."""
    out = []
    if preds.empty:
        return pd.DataFrame(columns=["model", "horizon", "scheme", "stat", "pvalue", "mean_diff", "n"])
    for (m, h, s), g in preds.groupby(["model", "horizon", "scheme"], sort=False):
        a = g[g["network"] == True].set_index("week")  # noqa: E712
        b = g[g["network"] == False].set_index("week")  # noqa: E712
        if a.empty or b.empty:
            continue
        j = a.join(b, how="inner", lsuffix="_net", rsuffix="_base").sort_index()
        r = diebold_mariano(j["pred_net"] - j["actual_net"], j["pred_base"] - j["actual_base"], h=int(h),
                            groups=j["fold_net"] if s == "lodo" else None)
        out.append({"model": m, "horizon": h, "scheme": s, **{k: r[k] for k in ("stat", "pvalue", "mean_diff", "n")}})
    return pd.DataFrame(out, columns=["model", "horizon", "scheme", "stat", "pvalue", "mean_diff", "n"])

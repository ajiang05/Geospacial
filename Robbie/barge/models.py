"""Feature construction and forecasting models for barge freight rates.

Target convention (shared contract)
-----------------------------------
``y_t = log(rate_{t+h}) - log(rate_t)``: the h-week-ahead log change of the
target rate, known only at t+h. Every column of ``X`` at row t uses only
information in panel rows <= t (the panel itself is point-in-time by
contract), so a model trained on rows whose target is observed and
evaluated on later rows is a valid forecast.

Every model exposes ``.name``, ``.fit(X, y)`` and ``.predict(X) -> np.ndarray``
of predicted y. All models are robust to NaN in X (train-median imputation
inside ``fit``; HistGradientBoosting also sees the native NaNs).

Models
------
RandomWalk       predicts 0 (no change)                      - baseline
SeasonalNaive    last year's h-week log change at this time   - baseline
AR2              direct OLS on the last two log changes       - baseline
InteractionOLS   rate lags + stage x export interaction       - Phase 1 model
SpikeSlabBSTS    Gibbs spike-and-slab (Zellner g-prior, collapsed gamma
                 updates) + optional local level via FFBS
GBMTabular       sklearn HistGradientBoostingRegressor
TabPFNModel      TabPFN v2 regressor (registered only if usable)
ProphetModel     Prophet, flat trend + yearly seasonality + regressors
                 (registered only if importable)
"""
from __future__ import annotations

import logging
import os
import warnings
from typing import Callable, Iterable

import numpy as np
import pandas as pd

__all__ = [
    "make_features",
    "RandomWalk",
    "SeasonalNaive",
    "AR2",
    "InteractionOLS",
    "SpikeSlabBSTS",
    "GBMTabular",
    "TabPFNModel",
    "ProphetModel",
    "DropColumns",
    "without_network",
    "ForwardOLS",
    "RidgeAll",
    "MODEL_REGISTRY",
    "NETWORK_ABLATION",
    "network_ablation",
    "HAS_TABPFN",
    "HAS_PROPHET",
    "RATE_FEATURES",
]

# Columns make_features derives from the target series itself.
RATE_FEATURES = ["rate_lag1", "rate_lag2", "ma4_ratio", "log_rate", "sn_chg"]
CALENDAR_FEATURES = ["woy_sin", "woy_cos"]


# ---------------------------------------------------------------------------
# Features
# ---------------------------------------------------------------------------
def make_features(
    panel: pd.DataFrame,
    target: str = "rate_st_louis",
    horizon: int = 1,
    include_network: bool = True,
    exog: Iterable[str] | None = None,
) -> tuple[pd.DataFrame, pd.Series]:
    """Build the (X, y) design for an h-week-ahead log-change forecast.

    y_t = log(rate_{t+h}) - log(rate_t)

    X columns (all known at t):
      rate_lag1   log(rate_t) - log(rate_{t-1})
      rate_lag2   log(rate_{t-1}) - log(rate_{t-2})
      ma4_ratio   log(rate_t / mean(rate_{t-3..t}))
      log_rate    log(rate_t)                      (level, for mean reversion)
      sn_chg      log(rate_{t+h-52}) - log(rate_{t-52})  (seasonal-naive forecast;
                  uses only data at or before t because h <= 52)
      woy_sin, woy_cos   week-of-year harmonics
      every non-rate numeric panel column (exogenous) and net_* columns.

    Rows with NaN target are dropped. Other origins' rates (rate_*) are not
    included as raw levels; pass them via ``exog`` if wanted.
    """
    if target not in panel.columns:
        raise KeyError(f"target {target!r} not in panel")
    if horizon < 1 or horizon > 52:
        raise ValueError("horizon must be in 1..52")
    panel = panel.sort_index()
    rate = panel[target].astype(float)
    rate = rate.where(rate > 0)
    lr = np.log(rate)

    X = pd.DataFrame(index=panel.index)
    X["rate_lag1"] = lr - lr.shift(1)
    X["rate_lag2"] = lr.shift(1) - lr.shift(2)
    X["ma4_ratio"] = lr - np.log(rate.rolling(4, min_periods=2).mean())
    X["log_rate"] = lr
    X["sn_chg"] = lr.shift(52 - horizon) - lr.shift(52)

    idx = pd.DatetimeIndex(panel.index)
    woy = idx.isocalendar().week.to_numpy().astype(float)
    X["woy_sin"] = np.sin(2 * np.pi * woy / 52.18)
    X["woy_cos"] = np.cos(2 * np.pi * woy / 52.18)

    if exog is None:
        exog = [
            c
            for c in panel.columns
            if not c.startswith("rate_")  # raw rate levels, incl. forward quotes rate_fwd*
            and not c.startswith("spr_")  # Gulf-interior price spreads: pricing-bridge targets (barge.bridge)
            and not c.startswith("fcst_raw_")  # uncalibrated duplicate of fcst_min_stage_*
            and c != "barge_supply_ref"  # network-model input only (rolling stat of barge_grain_tons)
            and (pd.api.types.is_numeric_dtype(panel[c]) or pd.api.types.is_bool_dtype(panel[c]))
        ]
    for c in exog:
        if c == target:
            continue
        if not include_network and c.startswith("net_"):
            continue
        X[c] = pd.to_numeric(panel[c], errors="coerce").astype(float)

    y = (lr.shift(-horizon) - lr).rename(f"y_{target}_h{horizon}")
    mask = y.notna()
    X, y = X.loc[mask].copy(), y.loc[mask].copy()
    X.index.name = panel.index.name or "week"
    y.index.name = X.index.name
    X.attrs["target"] = target
    X.attrs["horizon"] = horizon
    return X, y


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------
class _Prep:
    """Train-median imputation + standardization, frozen at fit time."""

    def __init__(self, standardize: bool = True):
        self.standardize = standardize

    def fit(self, X: pd.DataFrame) -> "_Prep":
        X = X.astype(float)
        self.columns_ = list(X.columns)
        med = X.median(skipna=True)
        self.median_ = med.fillna(0.0)
        Xf = X.fillna(self.median_)
        self.mean_ = Xf.mean()
        sd = Xf.std(ddof=0)
        # Columns constant in the training window (e.g. fcst_is_nws_* = 0 before 2013) carry
        # no information the model could have learned; they are frozen at their training value
        # so a later regime switch (0 -> 1) cannot be extrapolated into a huge prediction.
        self.constant_ = sd <= 1e-12
        self.scale_ = sd.where(~self.constant_, 1.0)
        return self

    # standardized values are clipped to +-CLIP sd: guards linear models against
    # out-of-sample regime shifts far outside the training range
    CLIP = 8.0

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        X = X.reindex(columns=self.columns_).astype(float).fillna(self.median_)
        if self.constant_.any():
            const_cols = self.constant_[self.constant_].index
            X.loc[:, const_cols] = np.broadcast_to(self.mean_[const_cols].to_numpy(), (len(X), len(const_cols)))
        if self.standardize:
            X = ((X - self.mean_) / self.scale_).clip(-self.CLIP, self.CLIP)
        return X.to_numpy(dtype=float)


def _as_frame(X) -> pd.DataFrame:
    return X if isinstance(X, pd.DataFrame) else pd.DataFrame(np.asarray(X))


def _as_vec(y) -> np.ndarray:
    return np.asarray(y, dtype=float).ravel()


def _ridge(Z: np.ndarray, y: np.ndarray, lam: float) -> np.ndarray:
    """Ridge with unpenalized intercept column 0."""
    p = Z.shape[1]
    P = lam * np.eye(p)
    P[0, 0] = 0.0
    return np.linalg.solve(Z.T @ Z + P, Z.T @ y)


class BaseModel:
    name = "base"

    def __repr__(self) -> str:
        return f"{type(self).__name__}(name={self.name!r})"

    def fit(self, X, y):  # pragma: no cover - interface
        raise NotImplementedError

    def predict(self, X) -> np.ndarray:  # pragma: no cover - interface
        raise NotImplementedError


# ---------------------------------------------------------------------------
# Baselines
# ---------------------------------------------------------------------------
class RandomWalk(BaseModel):
    """No-change forecast: predicted log change = 0."""

    name = "RandomWalk"

    def fit(self, X, y):
        return self

    def predict(self, X) -> np.ndarray:
        return np.zeros(len(X))


class SeasonalNaive(BaseModel):
    """Repeat last year's h-week log change (column ``sn_chg``); 0 if missing.

    ``shrink`` in [0, 1] optionally damps the seasonal change (1 = pure
    seasonal naive, the default).
    """

    name = "SeasonalNaive"

    def __init__(self, col: str = "sn_chg", shrink: float = 1.0):
        self.col = col
        self.shrink = shrink

    def fit(self, X, y):
        return self

    def predict(self, X) -> np.ndarray:
        X = _as_frame(X)
        if self.col not in X.columns:
            return np.zeros(len(X))
        return self.shrink * X[self.col].astype(float).fillna(0.0).to_numpy()


class AR2(BaseModel):
    """Direct h-step AR(2) in log changes: y ~ c + rate_lag1 + rate_lag2 (OLS)."""

    name = "AR2"

    def __init__(self, cols: tuple[str, ...] = ("rate_lag1", "rate_lag2")):
        self.cols = list(cols)

    def fit(self, X, y):
        X = _as_frame(X)
        cols = [c for c in self.cols if c in X.columns]
        self.prep_ = _Prep(standardize=False).fit(X[cols])
        Z = np.column_stack([np.ones(len(X)), self.prep_.transform(X[cols])])
        self.coef_ = _ridge(Z, _as_vec(y), 1e-8)
        self.cols_ = cols
        return self

    def predict(self, X) -> np.ndarray:
        X = _as_frame(X)
        Z = np.column_stack([np.ones(len(X)), self.prep_.transform(X.reindex(columns=self.cols_))])
        return Z @ self.coef_


class InteractionOLS(BaseModel):
    """Phase-1 model: rate lags + stage + exports + stage x exports.

    y ~ c + rate_lag1 + rate_lag2 + z(stage) + z(exports) + z(stage)*z(exports)
    (+ optional extra columns). Main effects are standardized on the training
    window so the interaction coefficient is interpretable as "per s.d. of
    stage per s.d. of exports". A tiny ridge keeps it numerically stable.

    ``stage_col`` defaults to the first available of STAGE_CANDIDATES:
    stage_st_louis (observed current weekly mean - one real source for the whole
    sample, no proxy/NWS splice), then fcst_min_stage_st_louis, then stage_memphis.
    Pass ``stage_col="fcst_min_stage_st_louis"`` to test forecast-stage x exports.
    ``export_col`` defaults to export_inspections then barge_grain_tons.
    """

    name = "InteractionOLS"

    STAGE_CANDIDATES = ("stage_st_louis", "fcst_min_stage_st_louis", "stage_memphis")
    EXPORT_CANDIDATES = ("export_inspections", "barge_grain_tons")

    def __init__(
        self,
        stage_col: str | None = None,
        export_col: str | None = None,
        lag_cols: tuple[str, ...] = ("rate_lag1", "rate_lag2"),
        extra_cols: tuple[str, ...] = (),
        ridge: float = 1e-3,
    ):
        self.stage_col = stage_col
        self.export_col = export_col
        self.lag_cols = list(lag_cols)
        self.extra_cols = list(extra_cols)
        self.ridge = ridge

    @staticmethod
    def _pick(X: pd.DataFrame, given, candidates):
        if given is not None:
            return given if given in X.columns else None
        for c in candidates:
            if c in X.columns and X[c].notna().any():
                return c
        return None

    def _design(self, X: pd.DataFrame) -> np.ndarray:
        M = self.prep_.transform(X.reindex(columns=self.base_cols_))
        cols = [np.ones(len(X)), M]
        if self.has_inter_:
            i_s = self.base_cols_.index(self.stage_col_)
            i_e = self.base_cols_.index(self.export_col_)
            cols.append((M[:, i_s] * M[:, i_e])[:, None])
        return np.column_stack(cols)

    def fit(self, X, y):
        X = _as_frame(X)
        self.stage_col_ = self._pick(X, self.stage_col, self.STAGE_CANDIDATES)
        self.export_col_ = self._pick(X, self.export_col, self.EXPORT_CANDIDATES)
        base = [c for c in self.lag_cols if c in X.columns]
        for c in [self.stage_col_, self.export_col_, *self.extra_cols]:
            if c is not None and c in X.columns and c not in base:
                base.append(c)
        self.base_cols_ = base
        self.has_inter_ = self.stage_col_ is not None and self.export_col_ is not None
        self.prep_ = _Prep(standardize=True).fit(X[base])
        Z = self._design(X)
        self.coef_ = _ridge(Z, _as_vec(y), self.ridge)
        names = ["const", *base] + (["stage_x_export"] if self.has_inter_ else [])
        self.coef_named_ = pd.Series(self.coef_, index=names)
        return self

    def predict(self, X) -> np.ndarray:
        return self._design(_as_frame(X)) @ self.coef_


# ---------------------------------------------------------------------------
# Spike-and-slab BSTS
# ---------------------------------------------------------------------------
class SpikeSlabBSTS(BaseModel):
    """Spike-and-slab regression with a time-series component, fit by Gibbs.

    Model (on standardized features Z, centred target):
        y_t = mu_t + Z_t' beta + eps_t,      eps_t ~ N(0, sigma2)
        gamma_j ~ Bernoulli(pi)                  (spike: beta_j = 0)
        beta_g | gamma, sigma2 ~ N(0, sigma2 * Omega_g^{-1})   (slab)
        Omega = (kappa / n) * (w Z'Z + (1 - w) diag(Z'Z))      (Zellner-ish g-prior,
                                                                as in Scott & Varian BSTS)
        sigma2 ~ InvGamma(nu/2, ss/2),  ss = nu * (1 - R2_prior) * var(y)

    Time-series component (``state``):
      * "ar" (default, most robust): mu_t = const; the AR structure enters
        through the lagged-target regressors rate_lag1/rate_lag2, which are
        always included (gamma fixed to 1) - an AR(2) in log changes. The
        target is a stationary log change, so this is the natural choice.
      * "local_level": mu_t = mu_{t-1} + eta_t, eta ~ N(0, tau2), sampled each
        sweep by forward-filtering backward-sampling; tau2 ~ InvGamma with a
        tight prior (prior s.d. = 1% of s.d.(y)). Out-of-sample predictions
        hold the last filtered level mu_T.

    Gibbs sweep: (1) for each non-forced j, sample gamma_j from its full
    conditional with beta and sigma2 integrated out analytically (collapsed,
    closed-form marginal likelihood -> good mixing); (2) sigma2 | gamma ~ IG;
    (3) beta_gamma | gamma, sigma2 ~ N; (4) [local_level] mu by FFBS, tau2 ~ IG.

    Attributes after fit: inclusion_probs_ (pd.Series, posterior P(gamma_j=1)),
    coef_mean_ (posterior mean of beta on standardized scale, model averaged),
    coef_draws_, sigma2_draws_, n_selected_ (draws of model size).
    predict(X) -> posterior predictive mean; predict_interval(X, alpha).
    """

    name = "SpikeSlabBSTS"

    def __init__(
        self,
        n_iter: int = 1000,
        burn: int = 300,
        expected_model_size: float = 3.0,
        kappa: float = 1.0,
        w: float = 0.5,
        prior_r2: float = 0.5,
        prior_df: float = 0.01,
        state: str = "ar",
        forced: tuple[str, ...] = ("rate_lag1", "rate_lag2"),
        seed: int = 0,
    ):
        if state not in ("ar", "local_level"):
            raise ValueError("state must be 'ar' or 'local_level'")
        if burn >= n_iter:
            raise ValueError("burn must be < n_iter")
        self.n_iter = n_iter
        self.burn = burn
        self.expected_model_size = expected_model_size
        self.kappa = kappa
        self.w = w
        self.prior_r2 = prior_r2
        self.prior_df = prior_df
        self.state = state
        self.forced = tuple(forced)
        self.seed = seed

    # -- collapsed log marginal likelihood p(y | gamma) up to a constant ----
    def _logml(self, g: np.ndarray, yty: float, Zty: np.ndarray) -> tuple[float, tuple | None]:
        n, nu, ss = self.n_, self.prior_df, self.ss_
        k = int(g.sum())
        if k == 0:
            return -0.5 * (nu + n) * np.log(ss + yty), None
        idx = np.flatnonzero(g)
        Om = self.Omega_[np.ix_(idx, idx)]
        P = self.ZtZ_[np.ix_(idx, idx)] + Om
        try:
            Lp = np.linalg.cholesky(P)
            Lo = np.linalg.cholesky(Om)
        except np.linalg.LinAlgError:
            return -np.inf, None
        b = Zty[idx]
        v = np.linalg.solve(Lp, b)  # Lp^{-1} b ; beta_tilde = P^{-1} b
        ssr = max(yty - v @ v, 1e-300)
        logdet_o = 2.0 * np.log(np.diag(Lo)).sum()
        logdet_p = 2.0 * np.log(np.diag(Lp)).sum()
        lml = 0.5 * logdet_o - 0.5 * logdet_p - 0.5 * (nu + n) * np.log(ss + ssr)
        return lml, (idx, Lp, v, ssr)

    def _ffbs(self, r: np.ndarray, sigma2: float, tau2: float, rng) -> tuple[np.ndarray, float]:
        """FFBS for local level r_t = mu_t + e_t, mu_t = mu_{t-1} + eta_t."""
        n = len(r)
        m = np.empty(n)
        C = np.empty(n)
        a, R = 0.0, self.y_var_ * 10.0  # diffuse-ish prior on mu_1 (y is centred)
        for t in range(n):
            if t > 0:
                a, R = m[t - 1], C[t - 1] + tau2
            Q = R + sigma2
            K = R / Q
            m[t] = a + K * (r[t] - a)
            C[t] = R * (1.0 - K)
        mu = np.empty(n)
        mu[-1] = m[-1] + np.sqrt(max(C[-1], 0.0)) * rng.standard_normal()
        for t in range(n - 2, -1, -1):
            B = C[t] / (C[t] + tau2)
            h = m[t] + B * (mu[t + 1] - m[t])
            H = C[t] * (1.0 - B)
            mu[t] = h + np.sqrt(max(H, 0.0)) * rng.standard_normal()
        return mu, m[-1]

    def fit(self, X, y):
        X = _as_frame(X)
        yv = _as_vec(y)
        ok = np.isfinite(yv)
        X, yv = X.loc[ok], yv[ok]
        rng = np.random.default_rng(self.seed)

        self.prep_ = _Prep(standardize=True).fit(X)
        Z = self.prep_.transform(X)
        n, p = Z.shape
        self.n_, self.p_ = n, p
        self.columns_ = list(X.columns)
        self.y_mean_ = float(yv.mean())
        yc = yv - self.y_mean_
        self.y_var_ = float(max(yc.var(), 1e-12))

        self.ZtZ_ = Z.T @ Z
        diag = np.diag(np.diag(self.ZtZ_))
        self.Omega_ = (self.kappa / n) * (self.w * self.ZtZ_ + (1 - self.w) * diag)
        self.Omega_ += 1e-8 * np.eye(p)
        self.ss_ = self.prior_df * (1.0 - self.prior_r2) * self.y_var_

        forced = np.array([c in self.forced for c in self.columns_])
        free = np.flatnonzero(~forced)
        n_free = max(len(free), 1)
        pi = float(np.clip(self.expected_model_size / n_free, 1e-3, 0.999))
        log_odds_prior = np.log(pi) - np.log1p(-pi)

        g = forced.copy()
        mu = np.zeros(n)
        mu_last = 0.0
        tau2 = (0.01 * np.sqrt(self.y_var_)) ** 2
        sigma2 = self.y_var_
        beta = np.zeros(p)

        keep = self.n_iter - self.burn
        B = np.zeros((keep, p))
        S2 = np.zeros(keep)
        G = np.zeros((keep, p), dtype=bool)
        MU_T = np.zeros(keep)
        K = np.zeros(keep, dtype=int)

        for it in range(self.n_iter):
            r = yc - mu
            yty = float(r @ r)
            Zty = Z.T @ r
            # (1) collapsed gamma updates in random order
            cur_lml, _ = self._logml(g, yty, Zty)
            for j in rng.permutation(free):
                g_alt = g.copy()
                g_alt[j] = not g[j]
                alt_lml, _ = self._logml(g_alt, yty, Zty)
                # log odds of gamma_j = 1 vs 0
                if g[j]:
                    lo = cur_lml - alt_lml + log_odds_prior
                else:
                    lo = alt_lml - cur_lml + log_odds_prior
                p1 = 1.0 / (1.0 + np.exp(-np.clip(lo, -500, 500)))
                new = rng.random() < p1
                if new != g[j]:
                    g = g_alt
                    cur_lml = alt_lml
            # (2) sigma2 | gamma and (3) beta | gamma, sigma2
            _, info = self._logml(g, yty, Zty)
            beta = np.zeros(p)
            if info is None:
                ssr = yty
                sigma2 = 1.0 / rng.gamma((self.prior_df + n) / 2.0, 2.0 / (self.ss_ + ssr))
            else:
                idx, Lp, v, ssr = info
                sigma2 = 1.0 / rng.gamma((self.prior_df + n) / 2.0, 2.0 / (self.ss_ + ssr))
                # beta ~ N(P^{-1} b, sigma2 P^{-1}); P = Lp Lp'
                mean = np.linalg.solve(Lp.T, v)
                eps = np.linalg.solve(Lp.T, rng.standard_normal(len(idx)))
                beta[idx] = mean + np.sqrt(sigma2) * eps
            # (4) local level
            if self.state == "local_level":
                resid = yc - Z @ beta
                mu, mu_last = self._ffbs(resid, sigma2, tau2, rng)
                d = np.diff(mu)
                a0, b0 = 5.0, 5.0 * (0.01 * np.sqrt(self.y_var_)) ** 2
                tau2 = 1.0 / rng.gamma(a0 + len(d) / 2.0, 1.0 / (b0 + 0.5 * d @ d))
            if it >= self.burn:
                s = it - self.burn
                B[s], S2[s], G[s], MU_T[s], K[s] = beta, sigma2, g, mu_last, g.sum()

        self.coef_draws_ = B
        self.sigma2_draws_ = S2
        self.gamma_draws_ = G
        self.level_draws_ = MU_T
        self.n_selected_ = K
        self.inclusion_probs_ = pd.Series(G.mean(axis=0), index=self.columns_, name="inclusion_prob")
        self.coef_mean_ = pd.Series(B.mean(axis=0), index=self.columns_, name="coef_std")
        self.pi_ = pi
        return self

    # Collinear feature families (e.g. 7 St. Louis stage columns with r = 0.87-0.99) split
    # posterior mass, so per-column inclusion understates a family's signal. Group-level
    # P(any member included) is the right summary for "does stage / network matter".
    INCLUSION_GROUPS = {
        "river stage / forecast": ("stage_", "fcst_", "restriction"),
        "network (net_*)": ("net_",),
        "own forward curve": ("fwd",),
        "exports / tonnage": ("export_", "barge_grain_tons", "empty_barge"),
        "diesel": ("diesel",),
        "seasonal / ice": ("woy_", "ice_closure"),
    }

    def group_inclusion_probs(self, groups: dict | None = None) -> pd.Series:
        """Posterior P(at least one column of the group is included), per feature family."""
        groups = self.INCLUSION_GROUPS if groups is None else groups
        cols = pd.Index(self.columns_)
        out = {}
        for name, prefixes in groups.items():
            m = np.array([any(str(c).startswith(p) for p in prefixes) for c in cols])
            if m.any():
                out[name] = float(self.gamma_draws_[:, m].any(axis=1).mean())
        return pd.Series(out, name="group_inclusion_prob")

    def _draw_means(self, X) -> np.ndarray:
        Z = self.prep_.transform(_as_frame(X))
        return Z @ self.coef_draws_.T + self.y_mean_ + self.level_draws_[None, :]  # (n, draws)

    def predict(self, X) -> np.ndarray:
        Z = self.prep_.transform(_as_frame(X))
        return Z @ self.coef_mean_.to_numpy() + self.y_mean_ + float(self.level_draws_.mean())

    def predict_interval(self, X, alpha: float = 0.1, seed: int | None = None) -> pd.DataFrame:
        """Posterior predictive (1 - alpha) interval. Returns DataFrame
        [mean, lower, upper] indexed like X."""
        rng = np.random.default_rng(self.seed if seed is None else seed)
        M = self._draw_means(X)
        draws = M + np.sqrt(self.sigma2_draws_)[None, :] * rng.standard_normal(M.shape)
        idx = X.index if isinstance(X, pd.DataFrame) else None
        return pd.DataFrame(
            {
                "mean": M.mean(axis=1),
                "lower": np.quantile(draws, alpha / 2, axis=1),
                "upper": np.quantile(draws, 1 - alpha / 2, axis=1),
            },
            index=idx,
        )


# ---------------------------------------------------------------------------
# Tabular ML
# ---------------------------------------------------------------------------
class GBMTabular(BaseModel):
    """sklearn HistGradientBoostingRegressor, shallow and regularized.

    Native NaN handling is kept (HGB learns a missing-value branch); training
    medians are stored for API symmetry.
    """

    name = "GBMTabular"

    def __init__(self, max_iter=300, learning_rate=0.03, max_depth=3, min_samples_leaf=20,
                 l2_regularization=1.0, loss="squared_error", random_state=0):
        self.params = dict(
            max_iter=max_iter, learning_rate=learning_rate, max_depth=max_depth,
            min_samples_leaf=min_samples_leaf, l2_regularization=l2_regularization,
            loss=loss, random_state=random_state, early_stopping=False,
        )

    def fit(self, X, y):
        from sklearn.ensemble import HistGradientBoostingRegressor

        X = _as_frame(X).astype(float)
        self.columns_ = list(X.columns)
        yv = _as_vec(y)
        ok = np.isfinite(yv)
        self.model_ = HistGradientBoostingRegressor(**self.params)
        self.model_.fit(X.to_numpy()[ok], yv[ok])
        return self

    def predict(self, X) -> np.ndarray:
        X = _as_frame(X).reindex(columns=self.columns_).astype(float)
        return self.model_.predict(X.to_numpy())


def _tabpfn_usable() -> bool:
    """TabPFN is importable AND weights can be obtained without interaction.

    tabpfn>=2.x requires a one-time license acceptance (TABPFN_TOKEN env var or
    cached weights). Without it, fit() raises; we therefore do not register it.
    """
    try:
        import tabpfn  # noqa: F401
    except Exception:
        return False
    if os.environ.get("TABPFN_TOKEN"):
        return True
    for d in (os.environ.get("TABPFN_MODEL_CACHE_DIR"), "~/.cache/tabpfn", "~/Library/Caches/tabpfn"):
        if d:
            d = os.path.expanduser(d)
            if os.path.isdir(d) and any(f.endswith(".ckpt") for f in os.listdir(d)):
                return True
    return False


HAS_TABPFN = _tabpfn_usable()


class TabPFNModel(BaseModel):
    """TabPFN v2 foundation-model regressor (in-context learning, CPU).

    Only registered in MODEL_REGISTRY when usable (see _tabpfn_usable).
    Training rows are capped at ``max_train`` (most recent kept).
    """

    name = "TabPFN"

    def __init__(self, n_estimators: int = 4, max_train: int = 3000, random_state: int = 0):
        self.n_estimators = n_estimators
        self.max_train = max_train
        self.random_state = random_state

    def fit(self, X, y):
        from tabpfn import TabPFNRegressor

        X = _as_frame(X)
        yv = _as_vec(y)
        ok = np.isfinite(yv)
        X, yv = X.loc[ok], yv[ok]
        if len(X) > self.max_train:
            X, yv = X.iloc[-self.max_train:], yv[-self.max_train:]
        self.prep_ = _Prep(standardize=False).fit(X)
        self.model_ = TabPFNRegressor(device="cpu", n_estimators=self.n_estimators,
                                      random_state=self.random_state,
                                      ignore_pretraining_limits=True)
        self.model_.fit(self.prep_.transform(X), yv)
        return self

    def predict(self, X) -> np.ndarray:
        return np.asarray(self.model_.predict(self.prep_.transform(_as_frame(X))), dtype=float)


try:  # prophet is heavy; import lazily-ish but detect availability now
    import importlib.util as _ilu

    HAS_PROPHET = _ilu.find_spec("prophet") is not None
except Exception:  # pragma: no cover
    HAS_PROPHET = False


class ProphetModel(BaseModel):
    """Prophet on the h-step log change with flat trend, yearly seasonality and
    a handful of standardized regressors (rate lags, stage, exports, network).

    The target is a stationary log change, so growth='flat' avoids trend
    extrapolation. Requires a DatetimeIndex on X (the panel's 'week').
    """

    name = "Prophet"

    DEFAULT_REGS = (
        "rate_lag1", "rate_lag2", "ma4_ratio", "stage_st_louis", "fcst_min_stage_st_louis",
        "export_inspections", "net_capacity_reduction", "net_shadow_price",
    )

    def __init__(self, regressors: tuple[str, ...] | None = None, yearly_seasonality: int = 6):
        self.regressors = regressors
        self.yearly_seasonality = yearly_seasonality

    def _frame(self, X: pd.DataFrame) -> pd.DataFrame:
        ds = X.index if isinstance(X.index, pd.DatetimeIndex) else pd.date_range(
            "2000-01-07", periods=len(X), freq="W-FRI")
        df = pd.DataFrame(self.prep_.transform(X.reindex(columns=self.regs_)),
                          columns=self.regs_, index=range(len(X)))
        df.insert(0, "ds", pd.DatetimeIndex(ds).tz_localize(None).to_numpy())
        return df

    def fit(self, X, y):
        from prophet import Prophet

        for lg in ("cmdstanpy", "prophet"):
            logging.getLogger(lg).setLevel(logging.ERROR)
        X = _as_frame(X)
        yv = _as_vec(y)
        ok = np.isfinite(yv)
        X, yv = X.loc[ok], yv[ok]
        cand = self.regressors or self.DEFAULT_REGS
        self.regs_ = [c for c in cand if c in X.columns and X[c].notna().any()]
        self.prep_ = _Prep(standardize=True).fit(X[self.regs_]) if self.regs_ else _Prep().fit(X.iloc[:, :0])
        df = self._frame(X)
        df["y"] = yv
        m = Prophet(growth="flat", yearly_seasonality=self.yearly_seasonality,
                    weekly_seasonality=False, daily_seasonality=False)
        for c in self.regs_:
            m.add_regressor(c, standardize=False)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m.fit(df)
        self.model_ = m
        return self

    def predict(self, X) -> np.ndarray:
        X = _as_frame(X)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out = self.model_.predict(self._frame(X))
        return out["yhat"].to_numpy(dtype=float)


# ---------------------------------------------------------------------------
# Network ablation + registry
# ---------------------------------------------------------------------------
class DropColumns(BaseModel):
    """Wrap a model so it never sees columns with the given prefixes."""

    def __init__(self, model: BaseModel, prefixes: tuple[str, ...] = ("net_",), suffix: str = "-noNet"):
        self.model = model
        self.prefixes = tuple(prefixes)
        self.name = f"{model.name}{suffix}"

    def _keep(self, X: pd.DataFrame) -> pd.DataFrame:
        X = _as_frame(X)
        return X[[c for c in X.columns if not str(c).startswith(self.prefixes)]]

    def fit(self, X, y):
        self.model.fit(self._keep(X), y)
        return self

    def predict(self, X) -> np.ndarray:
        return self.model.predict(self._keep(X))

    def __getattr__(self, item):  # expose inner attributes (inclusion_probs_, ...)
        if item == "model":
            raise AttributeError(item)
        return getattr(self.model, item)


def without_network(factory: Callable[[], BaseModel]) -> Callable[[], BaseModel]:
    """Factory -> factory whose models ignore all net_* columns."""

    def _f() -> BaseModel:
        return DropColumns(factory())

    _f.__name__ = f"{getattr(factory, '__name__', 'model')}_no_net"
    return _f


FORWARD_COLS = ("fwd1_slope", "fwd3_slope")
NETWORK_OLS_COLS = ("net_px_sys_slope", "net_px_idio_slope", "net_px_slope_disp")


def ForwardOLS() -> InteractionOLS:
    """The strongest *simple* model: Phase-1 InteractionOLS plus the target origin's own forward
    slope (public market data, no network). This is the same-information bar the network has
    to clear in Phase 2."""
    m = InteractionOLS(extra_cols=FORWARD_COLS)
    m.name = "ForwardOLS"
    return m


def NetworkOLS() -> InteractionOLS:
    """Phase-2 'network beats simple model' test: ForwardOLS plus the price-network features
    (forward slope pooled over every origin node). With net_* columns dropped it collapses to
    ForwardOLS exactly (to InteractionOLS if the panel has no forward columns), so its
    with/without-network comparison isolates the network's contribution. The capacity-LP
    features (net_shadow_price, ...) are left to the selecting models (Ridge/BSTS/GBM): they
    added nothing in v1 and an oracle river forecast bounds their value near zero at 1-2 weeks."""
    m = InteractionOLS(extra_cols=FORWARD_COLS + NETWORK_OLS_COLS)
    m.name = "NetworkOLS"
    return m


class RidgeAll(BaseModel):
    """Standardized ridge regression on every column, penalty chosen by efficient LOO-CV on
    the training window. The dense linear benchmark: no selection, no interactions."""

    name = "RidgeAll"

    def __init__(self, alphas: tuple[float, ...] = tuple(np.logspace(-1, 4, 12))):
        self.alphas = alphas

    def fit(self, X, y):
        from sklearn.linear_model import RidgeCV

        X = _as_frame(X)
        self.cols_ = list(X.columns)
        self.prep_ = _Prep(standardize=True).fit(X)
        self.model_ = RidgeCV(alphas=np.asarray(self.alphas)).fit(self.prep_.transform(X), _as_vec(y))
        self.coef_named_ = pd.Series(self.model_.coef_, index=self.cols_)
        return self

    def predict(self, X) -> np.ndarray:
        return self.model_.predict(self.prep_.transform(_as_frame(X).reindex(columns=self.cols_)))


MODEL_REGISTRY: dict[str, Callable[[], BaseModel]] = {
    "RandomWalk": RandomWalk,
    "SeasonalNaive": SeasonalNaive,
    "AR2": AR2,
    "InteractionOLS": InteractionOLS,
    "ForwardOLS": ForwardOLS,
    "NetworkOLS": NetworkOLS,
    "RidgeAll": RidgeAll,
    "SpikeSlabBSTS": SpikeSlabBSTS,
    "GBMTabular": GBMTabular,
}
if HAS_TABPFN:
    MODEL_REGISTRY["TabPFN"] = TabPFNModel
if HAS_PROPHET:
    MODEL_REGISTRY["Prophet"] = ProphetModel

# Models whose forecasts can depend on net_* columns (others ignore exogenous data,
# so the with/without comparison is trivially identical for them).
NETWORK_SENSITIVE = [n for n in MODEL_REGISTRY if n not in ("RandomWalk", "SeasonalNaive", "AR2", "InteractionOLS", "ForwardOLS")]


def network_ablation(registry: dict[str, Callable[[], BaseModel]] | None = None,
                     models: Iterable[str] | None = None) -> dict[tuple[str, bool], Callable[[], BaseModel]]:
    """{(model_name, with_network): factory} for every model in ``models``.

    with_network=False wraps the model in DropColumns(prefix 'net_').
    """
    reg = MODEL_REGISTRY if registry is None else registry
    names = list(reg) if models is None else list(models)
    out = {}
    for n in names:
        out[(n, True)] = reg[n]
        out[(n, False)] = without_network(reg[n])
    return out


# name -> {"with_net": factory, "without_net": factory}
NETWORK_ABLATION: dict[str, dict[str, Callable[[], BaseModel]]] = {
    n: {"with_net": f, "without_net": without_network(f)} for n, f in MODEL_REGISTRY.items()
}

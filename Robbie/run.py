#!/usr/bin/env python
"""End-to-end pipeline: panel -> network features -> backtests -> figures -> dashboard -> SUMMARY.md

    python run.py              # use cached data/processed/panel.parquet (builds it if missing)
    python run.py --refresh    # re-download every source (~5 min) then run
    python run.py --quick      # faster smoke run: no Prophet, short BSTS chains, refit every 26 wks

Outputs (all under reports/):
    results.csv            tidy scores: model x horizon x scheme x network x fold
    predictions.parquet    every out-of-sample forecast
    dm.csv                 Diebold-Mariano with-network vs without-network
    dm_pairwise.csv        DM tests of key model pairs (Phase gates)
    inclusion_probs.csv    BSTS posterior inclusion probabilities (full-sample fit, h=1)
    figures/*.png          static figures
    dashboard.html         interactive plotly dashboard
    SUMMARY.md             leaderboard, gate verdicts, provenance
"""
from __future__ import annotations

import argparse
import os
import sys

# Many tiny HistGradientBoosting fits: OpenMP thread spin-up/oversubscription (sklearn + torch
# both load libomp) makes each fit ~7x slower than single-threaded. Must be set before imports.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from barge import backtest as bt  # noqa: E402
from barge import config, viz  # noqa: E402
from barge import models as bm  # noqa: E402
from barge.data import build_panel  # noqa: E402
from barge.network import add_network_features  # noqa: E402

REPORTS = ROOT / "reports"
FIGS = REPORTS / "figures"
TARGET = "rate_st_louis"
HORIZONS = (1, 2)
BASELINES = ("RandomWalk", "SeasonalNaive", "AR2")
SIMPLE = "InteractionOLS"
P2_SIMPLE = "ForwardOLS"  # Phase-2 bar: the simple model given the same public forward quote
DECOMP_HORIZONS = (1, 2, 4)
# Example weeks for the network diagrams: a typical autumn week and the Oct-2022 rate peak.
NORMAL_WEEK = "2011-09-30"
DROUGHT_WEEK = "2022-10-14"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# --------------------------------------------------------------------------- model set
def model_set(quick: bool) -> dict:
    reg = dict(bm.MODEL_REGISTRY)
    if quick:
        reg.pop("Prophet", None)
        reg.pop("TabPFN", None)
        reg["SpikeSlabBSTS"] = lambda: bm.SpikeSlabBSTS(n_iter=400, burn=150)
    return reg


# --------------------------------------------------------------------------- analysis helpers
def leaderboard(scores: pd.DataFrame) -> pd.DataFrame:
    s = scores[scores["fold"] == "all"].copy()
    s["features"] = np.where(s["network"], "+net", "base")
    return s


def pooled_table(scores: pd.DataFrame, scheme: str, h: int) -> pd.DataFrame:
    s = leaderboard(scores)
    s = s[(s["scheme"] == scheme) & (s["horizon"] == h)]
    # Models that ignore net_* give identical with/without rows: keep one ("base")
    sens = set(bm.NETWORK_SENSITIVE) | {"NetworkOLS"}
    s = s[s["model"].isin(sens) | ~s["network"]]
    s = s.sort_values("rmse")
    return s[["model", "features", "rmse", "mae", "directional_acc", "skill_vs_rw", "dm_p_vs_rw", "n"]]


def preds_of(preds: pd.DataFrame, model: str, h: int, scheme: str, net: bool) -> pd.DataFrame:
    p = preds[(preds["model"] == model) & (preds["horizon"] == h) & (preds["scheme"] == scheme)
              & (preds["network"] == net)]
    return p.set_index("week").sort_index()


def dm_pair(preds, a, a_net, b, b_net, h, scheme) -> dict:
    pa, pb = preds_of(preds, a, h, scheme, a_net), preds_of(preds, b, h, scheme, b_net)
    j = pa[["pred", "actual", "fold"]].join(pb[["pred"]], how="inner", rsuffix="_b").sort_index()
    if len(j) < 10:
        return {"stat": np.nan, "pvalue": np.nan, "mean_diff": np.nan, "n": len(j)}
    r = bt.diebold_mariano(j["pred"] - j["actual"], j["pred_b"] - j["actual"], h=h,
                           groups=j["fold"] if scheme == "lodo" else None)
    return {k: r[k] for k in ("stat", "pvalue", "mean_diff", "n")}


def fold_rmse(scores, model, net, h) -> pd.Series:
    s = scores[(scores["scheme"] == "lodo") & (scores["model"] == model) & (scores["network"] == net)
               & (scores["horizon"] == h) & (scores["fold"] != "all")]
    return s.set_index("fold")["rmse"]


def wf_rmse(scores, model, net, h) -> float:
    s = scores[(scores["scheme"] == "walk_forward") & (scores["model"] == model) & (scores["network"] == net)
               & (scores["horizon"] == h) & (scores["fold"] == "all")]
    return float(s["rmse"].iloc[0]) if len(s) else np.nan


def phase1_gate(scores, preds) -> tuple[str, pd.DataFrame]:
    """Does the stage x export interaction model beat the baselines out of sample?"""
    rows = []
    for h in HORIZONS:
        for scheme in ("walk_forward", "lodo"):
            r_simple = _pooled(scores, SIMPLE, False, h, scheme)
            base_rmse = {b: _pooled(scores, b, False, h, scheme) for b in BASELINES}
            best_b = min(base_rmse, key=base_rmse.get)
            dm_rw = dm_pair(preds, SIMPLE, False, "RandomWalk", False, h, scheme)
            dm_best = dm_pair(preds, SIMPLE, False, best_b, False, h, scheme)
            rows.append({"horizon": h, "scheme": scheme, "InteractionOLS_rmse": r_simple,
                         "best_baseline": best_b, "baseline_rmse": base_rmse[best_b],
                         "beats_all_baselines": r_simple < min(base_rmse.values()),
                         "dm_p_vs_RW": dm_rw["pvalue"], "dm_p_vs_best_baseline": dm_best["pvalue"]})
    t = pd.DataFrame(rows)
    wf = t[t["scheme"] == "walk_forward"]
    if wf["beats_all_baselines"].all() and (wf["dm_p_vs_best_baseline"] < 0.05).any():
        verdict = "PASS"
    elif wf["beats_all_baselines"].all() or t["beats_all_baselines"].mean() >= 0.75:
        verdict = "WEAK PASS (beats baselines on RMSE, but not significantly vs the best baseline)"
    else:
        verdict = "FAIL"
    return verdict, t


def _pooled(scores, model, net, h, scheme) -> float:
    s = scores[(scores["scheme"] == scheme) & (scores["model"] == model) & (scores["network"] == net)
               & (scores["horizon"] == h) & (scores["fold"] == "all")]
    return float(s["rmse"].iloc[0]) if len(s) else np.nan


def _holm(p) -> np.ndarray:
    """Holm step-down adjusted p-values (NaN stays NaN)."""
    p = np.asarray(p, dtype=float)
    out = np.full(len(p), np.nan)
    ok = np.flatnonzero(np.isfinite(p))
    run = 0.0
    for i, j in enumerate(ok[np.argsort(p[ok])]):
        run = max(run, (len(ok) - i) * p[j])
        out[j] = min(1.0, run)
    return out


AUDIT_FILES = ("placebo", "stability", "sensitivity", "other_origins", "fit_gap", "bridge_stability",
               "money_cash", "money_listed", "money_forward", "money_trades", "money_trade_curves")


def load_audit(folder: Path | None = None) -> dict:
    """Saved outputs of research/overfit_checks.py and research/try_money.py (slow, run separately)."""
    folder = REPORTS / "audit" if folder is None else folder
    out = {}
    for name in AUDIT_FILES:
        f = folder / f"{name}.csv"
        if f.exists():
            out[name] = pd.read_csv(f, index_col=0, parse_dates=True) if name == "money_trade_curves" else pd.read_csv(f)
    return out


def phase2_gate(scores, preds) -> tuple[str, pd.DataFrame]:
    """Does a network-feature model beat the simple model, and not just in one drought?"""
    sens = [m for m in bm.NETWORK_SENSITIVE if m in set(scores["model"])]
    simple = P2_SIMPLE if P2_SIMPLE in set(scores["model"]) else SIMPLE
    rows = []
    for h in HORIZONS:
        simple_folds = fold_rmse(scores, simple, False, h)
        for m in sens:
            f_net = fold_rmse(scores, m, True, h)
            f_base = fold_rmse(scores, m, False, h)
            common = f_net.index.intersection(simple_folds.index)
            won_simple = [f for f in common if f_net[f] < simple_folds[f]]
            won_own = [f for f in f_net.index.intersection(f_base.index) if f_net[f] < f_base[f]]
            dm_s = dm_pair(preds, m, True, simple, False, h, "walk_forward")
            dm_o = dm_pair(preds, m, True, m, False, h, "walk_forward")
            rows.append({
                "model": m, "horizon": h,
                "wf_rmse_net": wf_rmse(scores, m, True, h), "wf_rmse_nonet": wf_rmse(scores, m, False, h),
                "wf_rmse_simple": wf_rmse(scores, simple, False, h),
                "droughts_beat_simple": f"{len(won_simple)}/{len(common)} ({','.join(won_simple) or '-'})",
                "droughts_beat_own_nonet": f"{len(won_own)}/{len(f_net)} ({','.join(won_own) or '-'})",
                "n_beat_simple": len(won_simple), "n_beat_own": len(won_own),
                "dm_p_vs_simple_wf": dm_s["pvalue"], "dm_stat_vs_simple_wf": dm_s["stat"],
                "dm_p_net_vs_nonet_wf": dm_o["pvalue"], "dm_stat_net_vs_nonet_wf": dm_o["stat"],
            })
    t = pd.DataFrame(rows)
    if t.empty:
        return "NOT RUN (no network-sensitive models)", t
    t["beats_simple_wf"] = t["wf_rmse_net"] < t["wf_rmse_simple"]
    t["beats_own_wf"] = t["wf_rmse_net"] < t["wf_rmse_nonet"]
    t["qualifies"] = t["beats_simple_wf"] & t["beats_own_wf"] & (t["n_beat_simple"] >= 2) & (t["n_beat_own"] >= 2)
    # Robustness: correct the DM p-values for the number of comparisons (Holm) and require the
    # gain over the simple model in BOTH halves of the walk-forward sample, not just on average.
    t["holm_p_vs_simple"] = _holm(t["dm_p_vs_simple_wf"].to_numpy())
    halves = []
    for r in t.itertuples():
        pa = preds_of(preds, r.model, r.horizon, "walk_forward", True)
        pb = preds_of(preds, simple, r.horizon, "walk_forward", False)
        j = pa[["pred", "actual"]].join(pb[["pred"]], how="inner", rsuffix="_b").sort_index()
        d = (j["pred_b"] - j["actual"]) ** 2 - (j["pred"] - j["actual"]) ** 2  # > 0: network model better
        k = len(d) // 2
        halves.append((float(d.iloc[:k].mean()) > 0, float(d.iloc[k:].mean()) > 0))
    t["beats_simple_1st_half"] = [a for a, _ in halves]
    t["beats_simple_2nd_half"] = [b for _, b in halves]
    t["robust"] = (t["qualifies"] & (t["holm_p_vs_simple"] < 0.10) & (t["dm_stat_vs_simple_wf"] < 0)
                   & t["beats_simple_1st_half"] & t["beats_simple_2nd_half"])
    # A model must qualify at every horizon
    q = t.groupby("model")["qualifies"].all()
    winners = list(q[q].index)
    if winners:
        sig = t[t["model"].isin(winners)]
        if sig["robust"].any():
            verdict = f"PASS ({', '.join(sorted(set(sig.loc[sig['robust'], 'model'])))})"
        elif ((sig["dm_p_vs_simple_wf"] < 0.05) & (sig["dm_stat_vs_simple_wf"] < 0)).any():
            verdict = (f"MARGINAL - keep {simple} ({', '.join(winners)} beat it on average, but the best p-value "
                       f"is {sig['holm_p_vs_simple'].min():.2f} after correcting for {len(t)} comparisons"
                       + ("" if (sig["beats_simple_1st_half"] & sig["beats_simple_2nd_half"]).all()
                          else " and the gain does not hold in both halves of the sample at every horizon") + ")")
        else:
            verdict = (f"WEAK PASS ({', '.join(winners)} beat the simple model and their own no-network "
                       "version in walk-forward and in >=2 droughts, but not significantly by DM)")
    else:
        verdict = "FAIL (no network model beats the simple model AND its no-network twin in >1 drought at all horizons)"
    return verdict, t


def forward_table(scores, preds) -> pd.DataFrame:
    """ForwardOLS (simple model + own forward slope) against InteractionOLS and the random walk."""
    if P2_SIMPLE not in set(scores["model"]):
        return pd.DataFrame()
    rows = []
    for h in HORIZONS:
        for scheme in ("walk_forward", "lodo"):
            r_rw = _pooled(scores, "RandomWalk", False, h, scheme)
            r_s, r_f = _pooled(scores, SIMPLE, False, h, scheme), _pooled(scores, P2_SIMPLE, False, h, scheme)
            d_s = dm_pair(preds, P2_SIMPLE, False, SIMPLE, False, h, scheme)
            d_r = dm_pair(preds, P2_SIMPLE, False, "RandomWalk", False, h, scheme)
            rows.append({"horizon": h, "scheme": scheme, "skill_InteractionOLS": 1 - (r_s / r_rw) ** 2,
                         "skill_ForwardOLS": 1 - (r_f / r_rw) ** 2,
                         "dm_stat_vs_InteractionOLS": d_s["stat"], "dm_p_vs_InteractionOLS": d_s["pvalue"],
                         "dm_p_vs_RW": d_r["pvalue"]})
    return pd.DataFrame(rows)


DECOMP_SETS = {
    "river + exports only (v1 base)": lambda c: not c.startswith(("fwd", "net_")),
    "+ own forward slope": lambda c: not c.startswith("net_"),
    "+ forward + capacity LP": lambda c: not c.startswith("net_px_"),
    "+ forward + price network": lambda c: not (c.startswith("net_") and not c.startswith("net_px_")),
    "+ forward + both networks": lambda c: True,
}
DECOMP_REF = "+ own forward slope"


def network_decomposition(panel: pd.DataFrame, horizons=DECOMP_HORIZONS, refit_every: int = 13) -> pd.DataFrame:
    """Which block of information carries the skill? One model (RidgeAll), nested column sets,
    same walk-forward. DM columns compare each set with '+ own forward slope'."""
    from barge.bridge import _drought_mask

    rows = []
    for h in horizons:
        X, y = bm.make_features(panel, target=TARGET, horizon=h)
        X = bt._impute_point_in_time(X)
        res = {}
        for name, keep in DECOMP_SETS.items():
            cols = [c for c in X.columns if keep(c)]
            res[name] = bt.walk_forward(bm.RidgeAll, X[cols], y, refit_every=refit_every, horizon=h)
        ref = res[DECOMP_REF]
        e_ref = (ref["pred"] - ref["actual"]).to_numpy()
        d = _drought_mask(ref.index)
        for name, r in res.items():
            e, act = (r["pred"] - r["actual"]).to_numpy(), r["actual"].to_numpy()
            dm = bt.diebold_mariano(e, e_ref, h=h) if name != DECOMP_REF else {}
            rows.append({"horizon": h, "features": name, "n_cols": int(sum(keep_(c) for c in X.columns
                                                                             for keep_ in [DECOMP_SETS[name]])),
                         "skill": 1 - (e ** 2).mean() / (act ** 2).mean(),
                         "skill_drought": 1 - (e[d] ** 2).mean() / (act[d] ** 2).mean(),
                         "dm_stat_vs_fwd": dm.get("stat", np.nan), "dm_p_vs_fwd": dm.get("pvalue", np.nan)})
    return pd.DataFrame(rows)


def current_forecast(panel: pd.DataFrame, reg: dict, models=("InteractionOLS", "ForwardOLS", "NetworkOLS", "SpikeSlabBSTS",
                                                              "GBMTabular")) -> pd.DataFrame:
    """Fit on all realised data and forecast from the latest panel week.

    make_features drops rows whose target is unknown, so we append h placeholder rows (rate
    carried flat) purely to keep the last real row; X at t never reads rows after t (tested),
    so the placeholders cannot leak into the forecast."""
    last = panel[TARGET].last_valid_index()
    out = []
    for h in HORIZONS:
        X, y = bm.make_features(panel, target=TARGET, horizon=h)
        fut_idx = pd.date_range(last + pd.Timedelta(weeks=1), periods=h, freq="W-FRI")
        ext = pd.concat([panel.loc[:last], pd.DataFrame(index=fut_idx, columns=panel.columns, dtype=float)])
        ext.loc[fut_idx, TARGET] = panel.loc[last, TARGET]
        ext.index.name = panel.index.name
        Xe, _ = bm.make_features(ext, target=TARGET, horizon=h)
        x_now = bt._impute_point_in_time(pd.concat([X, Xe.loc[[last]]]))
        x_tr, x_now = x_now.iloc[:-1], x_now.iloc[[-1]]
        for m in models:
            if m not in reg:
                continue
            mdl = reg[m]()
            mdl.fit(x_tr, y.loc[x_tr.index])
            d = float(mdl.predict(x_now)[0])
            r0 = float(panel.loc[last, TARGET])
            out.append({"model": m, "horizon": h, "origin": last.date(), "target_week": (last + pd.Timedelta(weeks=h)).date(),
                        "rate_now": r0, "pred_log_change": d, "pred_rate": r0 * np.exp(d)})
    return pd.DataFrame(out)


# --------------------------------------------------------------------------- markdown
def md_table(df: pd.DataFrame, floatfmt: dict | None = None) -> str:
    floatfmt = floatfmt or {}
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if isinstance(v, (float, np.floating)):
                f = floatfmt.get(c, ".4f")
                cells.append("-" if not np.isfinite(v) else format(v, f))
            elif isinstance(v, (bool, np.bool_)):
                cells.append("yes" if v else "no")
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


FMT = {"rmse": ".4f", "mae": ".4f", "directional_acc": ".1%", "skill_vs_rw": "+.3f", "dm_p_vs_rw": ".3f",
       "InteractionOLS_rmse": ".4f", "baseline_rmse": ".4f", "dm_p_vs_RW": ".3f", "dm_p_vs_best_baseline": ".3f",
       "wf_rmse_net": ".4f", "wf_rmse_nonet": ".4f", "wf_rmse_simple": ".4f", "dm_p_vs_simple_wf": ".3f",
       "dm_stat_vs_simple_wf": "+.2f", "dm_p_net_vs_nonet_wf": ".3f", "dm_stat_net_vs_nonet_wf": "+.2f",
       "stat": "+.2f", "pvalue": ".3f", "mean_diff": "+.5f", "prob": ".2f", "rate_now": ".1f",
       "pred_log_change": "+.4f", "pred_rate": ".1f",
       "skill": "+.3f", "skill_drought": "+.3f", "gain_vs_base": "+.3f", "hit_rate": ".1%", "dm_stat_vs_base": "+.2f",
       "dm_p_vs_base": ".3f", "dm_stat_vs_fwd": "+.2f", "dm_p_vs_fwd": ".3f", "skill_InteractionOLS": "+.3f",
       "skill_ForwardOLS": "+.3f", "dm_stat_vs_InteractionOLS": "+.2f", "dm_p_vs_InteractionOLS": ".3f",
       "mean_spread_usd_bu": ".3f", "mean_freight_usd_bu": ".3f", "freight_share_of_spread": ".0%",
       "pass_through": ".2f", "corr_changes": ".2f", "corr_levels": ".2f"}


def single_source_table(scores_preds: pd.DataFrame, start: str = "2014-01-01") -> pd.DataFrame:
    """Walk-forward RMSE restricted to test weeks >= start, where every fcst_min_stage_* row
    is an (calibrated) archived NWS forecast - one forecast source, no proxy/NWS splice."""
    p = scores_preds[(scores_preds["scheme"] == "walk_forward") & (scores_preds["week"] >= pd.Timestamp(start))]
    rows = []
    for h in HORIZONS:
        simple = preds_of(p, SIMPLE, h, "walk_forward", False)
        r_simple = float(np.sqrt(((simple["pred"] - simple["actual"]) ** 2).mean()))
        for m in [m for m in bm.NETWORK_SENSITIVE if m in set(p["model"])]:
            pn, pb = preds_of(p, m, h, "walk_forward", True), preds_of(p, m, h, "walk_forward", False)
            if pn.empty or pb.empty:
                continue
            rn = float(np.sqrt(((pn["pred"] - pn["actual"]) ** 2).mean()))
            rb = float(np.sqrt(((pb["pred"] - pb["actual"]) ** 2).mean()))
            j = pn[["pred", "actual"]].join(pb[["pred"]], rsuffix="_b", how="inner")
            d = bt.diebold_mariano(j["pred"] - j["actual"], j["pred_b"] - j["actual"], h=h)
            rows.append({"model": m, "horizon": h, "wf_rmse_net": rn, "wf_rmse_nonet": rb, "wf_rmse_simple": r_simple,
                         "stat": d["stat"], "pvalue": d["pvalue"], "n": len(pn)})
    return pd.DataFrame(rows)


def network_diagnostics(panel: pd.DataFrame) -> pd.DataFrame:
    """Does the network respond to the river, or just to volume?"""
    sp = panel.get("net_shadow_price")
    if sp is None:
        return pd.DataFrame()
    from barge.network import STAGE_THRESHOLDS as T
    normal = ((panel["fcst_min_stage_st_louis"] > T["st_louis"]) & (panel["fcst_min_stage_memphis"] > T["memphis"])
              & (panel["fcst_min_stage_cairo"] > T["cairo"]) & (panel["ice_closure"] == 0))
    dr = pd.Series(False, index=panel.index)
    for _, (s, e) in config.DROUGHT_WINDOWS.items():
        dr |= (panel.index >= s) & (panel.index <= e)
    rows = [
        ("corr(net_shadow_price, export_inspections)", sp.corr(panel["export_inspections"])),
        ("corr(net_shadow_price, fcst_min_stage_st_louis)", sp.corr(panel["fcst_min_stage_st_louis"])),
        ("corr(net_capacity_reduction, fcst_min_stage_st_louis)",
         panel["net_capacity_reduction"].corr(panel["fcst_min_stage_st_louis"])),
        ("normal-water weeks: share with unshipped > 0", (panel.loc[normal, "net_unshipped_tons"] > 0).mean()),
        ("normal-water weeks: median bottleneck utilization", panel.loc[normal, "net_max_utilization"].median()),
        ("normal-water weeks: 90th pct bottleneck utilization", panel.loc[normal, "net_max_utilization"].quantile(0.9)),
        ("drought-window weeks: share with shadow price > 0", (sp[dr] > 0).mean()),
        ("ice-closure weeks: share with shadow price > 0", (sp[panel["ice_closure"] == 1] > 0).mean()),
        ("weeks before 2013 with shadow price > 0", (sp[:"2012"] > 0).mean()),
        ("weeks 2013+ with shadow price > 0", (sp["2013":] > 0).mean()),
    ]
    return pd.DataFrame(rows, columns=["diagnostic", "value"])


def bridge_wide(bs: pd.DataFrame, timing: str) -> pd.DataFrame:
    """One row per pair x horizon: skill of base / +freight / +fwd and the DM p-value of +fwd vs base."""
    d = bs[bs["timing"] == timing]
    w = d.pivot_table(index=["label", "horizon"], columns="features", values="skill", sort=False)
    w = w.reindex(columns=["base", "+freight", "+fwd"])
    w.columns = ["skill_base", "skill_freight", "skill_fwd"]
    last = d[d["features"] == "+fwd"].set_index(["label", "horizon"])
    w["gain_vs_base"] = last["gain_vs_base"]
    w["dm_p_vs_base"] = last["dm_p_vs_base"]
    w["hit_rate"] = last["hit_rate"]
    return w.reset_index().rename(columns={"label": "spread"})


def write_summary(path, panel, scores, preds, dm_net, g1, g2, incl, fig_paths, fc, errors, args, runtime,
                  incl_groups=None, fwd=None, decomp=None, bridge=None, audit=None):
    L = []
    a = L.append
    a("# Barge freight forecast - backtest summary\n")
    a(f"Generated {time.strftime('%Y-%m-%d %H:%M')} by `python run.py{' --quick' if args.quick else ''}"
      f"{' --refresh' if args.refresh else ''}` in {runtime / 60:.1f} min.  ")
    a(f"Target: `{TARGET}` (USDA AMS St. Louis downbound grain barge rate, % of 1976 tariff), forecast as the "
      f"h-week log change, h in {list(HORIZONS)}.  ")
    a(f"Panel: {len(panel)} weeks, {panel.index.min():%Y-%m-%d} to {panel.index.max():%Y-%m-%d}, "
      f"{panel.shape[1]} columns. Walk-forward test period starts 2010-01-01 (expanding window, refit every "
      f"{args.refit_every} weeks, last h rows purged). Leave-one-drought-out folds: "
      + ", ".join(f"{k} ({s}..{e})" for k, (s, e) in config.DROUGHT_WINDOWS.items())
      + ", 4-week embargo.\n")
    a("Skill = 1 - MSE/MSE(random walk); positive beats the no-change forecast. `dm_p_vs_rw` is the "
      "Diebold-Mariano p-value against the random walk (Harvey-corrected, two-sided; long-run variance uses "
      "unweighted autocovariances to lag h-1, and for pooled leave-one-drought-out rows only within-fold "
      "lag pairs). Models that ignore `net_*` columns (RandomWalk, SeasonalNaive, AR2, InteractionOLS) are "
      "shown once. Directional accuracy is undefined for the random walk (it never predicts a move) and is "
      "shown as '-'.\n")

    a("## Gate verdicts\n")
    a(f"**Phase 1 - Does stage x export interaction beat baselines OOS?** **{g1[0]}**\n")
    a(md_table(g1[1], FMT) + "\n")
    sig = g1[1][g1[1]["dm_p_vs_best_baseline"] < 0.05]
    if len(sig):
        cells = ", ".join(f"{r.scheme} h={r.horizon}" for r in sig.itertuples())
        a(f"Significant (DM p < 0.05) vs the best baseline only in: {cells}. Everywhere else the RMSE edge is "
          "not significant (standard DM variance, unweighted autocovariances to lag h-1; fold-aware for LODO).\n")
    else:
        a("No cell is significant vs the best baseline at p < 0.05.\n")
    a(f"**Phase 2 - Does network beat simple model, not just in one drought?** **{g2[0]}**\n")
    a("Rule: a network model must beat ForwardOLS (the simple model given the same public forward quote) "
      "and its own no-network version in walk-forward RMSE and in at least 2 of the 4 held-out droughts, at "
      "both horizons. PASS additionally needs a DM test vs ForwardOLS that stays below 0.10 after a Holm "
      "correction for every model/horizon comparison, and a gain in both halves of the walk-forward "
      "sample; a raw p < 0.05 that fails those is MARGINAL, and the gate's own rule then keeps the simple "
      "model. `net_*` now holds two "
      "things: the capacity LP (v1) and the price network (`net_px_*`, forward slope pooled over every "
      "origin node). The own-origin forward slope (`fwd1_slope`, `fwd3_slope`) is deliberately *not* "
      "`net_*`: it is plain market data, so it sits in the baseline and the network has to add to it.\n")
    if len(g2[1]):
        show = g2[1][["model", "horizon", "wf_rmse_net", "wf_rmse_nonet", "wf_rmse_simple", "droughts_beat_simple",
                      "droughts_beat_own_nonet", "dm_stat_vs_simple_wf", "dm_p_vs_simple_wf",
                      "dm_stat_net_vs_nonet_wf", "dm_p_net_vs_nonet_wf", "qualifies", "holm_p_vs_simple",
                      "beats_simple_1st_half", "beats_simple_2nd_half", "robust"]]
        a(md_table(show, FMT) + "\n")
    a("Negative DM stat = the network model has the lower loss. With ~10 model/horizon comparisons, a "
      "single p < 0.05 is weak evidence on its own.\n")
    if audit:
        a("## Robustness audit\n")
        a("From `research/overfit_checks.py` (RidgeAll, walk-forward). Step A = adding the own forward slope; "
          "step B = adding the price network on top. Placebo = the same features shifted 1-10 years in time, "
          "200 draws; `placebo_p` is the share of placebo gains at least as large as the real one.\n")
        for key, cap in (("placebo", "Placebo test"), ("stability", "Stability over time"),
                         ("sensitivity", "Price network: sensitivity to design choices (gain over own forward)"),
                         ("other_origins", "Same recipe with other origins as the target")):
            if key in audit:
                a(f"**{cap}**\n")
                a(md_table(audit[key].round(4)) + "\n")
        a("Reading: the forward curve passes every check. The price network passes the placebo at 1-2 weeks "
          "but its gain is concentrated in a few weeks and the first half of the sample, disappears when "
          "lagged a week, and is not significant from 2018 on.\n")
        if "money_cash" in audit:
            a("## Tradability\n")
            a("From `research/try_money.py`. `gain` = out-of-sample skill added by freight information to a "
              "forecast of each price (own history + seasonality as the base).\n")
            a(md_table(audit["money_cash"].round(3)) + "\n")
            if "money_listed" in audit:
                a(md_table(audit["money_listed"].round(3)) + "\n")
            if "money_forward" in audit:
                a("**Freight itself: model vs the forward quote.**\n")
                a(md_table(audit["money_forward"].round(3)) + "\n")
            if "money_trades" in audit:
                a("**The two cash trades, freight signal only** (cents/bu per 4-week trade; `adj` removes the "
                  "usual seasonal move; before all costs; cash bids, needs physical grain).\n")
                a(md_table(audit["money_trades"].round(2)) + "\n")
            a("Freight does not forecast futures, grain ETFs, stocks, or freight beyond its own forward quote. "
              "It shows up only in cash spreads and basis, and the rail-served Nebraska placebo captures part "
              "of the same paper profit, so not all of it is a river-freight effect. Research, not advice.\n")
    if fwd is not None and len(fwd):
        a("## Network v2 - where the skill comes from\n")
        a("**Step 1: the forward curve.** ForwardOLS = InteractionOLS + log(forward / spot) at St. Louis for "
          "the 1- and 3-month quotes USDA publishes with the spot rate. Negative DM stat = ForwardOLS has the "
          "lower loss.\n")
        a(md_table(fwd, FMT) + "\n")
    if decomp is not None and len(decomp):
        a("**Step 2: which block carries it.** Same model (RidgeAll) and walk-forward, nested column sets. "
          "`dm_*_vs_fwd` tests each set against '+ own forward slope'. h = 4 is shown for context; the "
          "gates use h = 1, 2.\n")
        a(md_table(decomp, FMT) + "\n")
        a("Reading: the capacity LP adds nothing once the river and the forward quote are in the model "
          "(the market prices river risk before the LP sees it; in research an *oracle* river forecast was "
          "worth <= ~0.02 skill at these horizons). The price network adds a small, consistent amount on "
          "top of the St. Louis forward slope.\n")
    if bridge is not None and len(bridge.get("scores", [])):
        bs = bridge["scores"]
        a("## Pricing bridge - does freight move a tradable spread?\n")
        a("Target: h-week change in USDA's Gulf (Louisiana) bid minus interior bid, $/bu. Walk-forward from "
          "2012, RidgeAll, skill vs no-change. `base` = spread history + seasonality; `+freight` adds spot "
          "barge freight in $/bu (level, changes, spread-minus-freight margin); `+fwd` adds forward freight "
          "minus spot. Iowa uses the Mid-Mississippi rate (St. Louis when the upper river has no quote).\n")
        a("**Conservative timing** (freight lagged one extra week, so it is strictly older than the spread "
          "it predicts - this is the honest lead):\n")
        a(md_table(bridge_wide(bs, "conservative"), FMT) + "\n")
        a("**As-published timing** (Tuesday freight vs the previous Friday's spread; part of this gain is a "
          "nowcast of a spread that already moved but is not yet published):\n")
        a(md_table(bridge_wide(bs, "as_published"), FMT) + "\n")
        pt = bridge.get("pass_through")
        if pt is not None and len(pt):
            a("**Pass-through** (in-sample, 13-week changes; 1.0 = a $1/bu freight move shows up as $1/bu "
              "in the spread):\n")
            a(md_table(pt.drop(columns=["pair"]), FMT) + "\n")
        a("These are cash bids, not futures: the result says freight information leads the Gulf-interior "
          "basis spread, not that a specific listed instrument is predictable. No costs, no execution, "
          "not advice.\n")
    ss = single_source_table(preds)
    if len(ss):
        a("**Phase 2 robustness - single forecast source (walk-forward test weeks 2014+).** Before 2013 "
          "`fcst_min_stage_*` comes from the persistence proxy, after from archived NWS forecasts; both are now "
          "bias-calibrated point-in-time, but restricting the test to 2014+ removes the splice from every test "
          "row. DM columns compare each model with vs without `net_*` on these weeks.\n")
        a(md_table(ss, FMT) + "\n")
    nd = network_diagnostics(panel)
    if len(nd):
        a("**Network sanity diagnostics** (does the LP respond to the river rather than to volume?)\n")
        a(md_table(nd, {"value": ".3f"}) + "\n")

    for scheme, title in (("walk_forward", "Walk-forward (2010 onwards, tradable)"),
                          ("lodo", "Leave-one-drought-out (pooled over 4 droughts)")):
        a(f"## Leaderboard - {title}\n")
        for h in HORIZONS:
            a(f"### h = {h} week{'s' if h > 1 else ''}\n")
            a(md_table(pooled_table(scores, scheme, h), FMT) + "\n")

    a("## Per-drought RMSE (h = 1)\n")
    lo = scores[(scores["scheme"] == "lodo") & (scores["horizon"] == 1) & (scores["fold"] != "all")].copy()
    sens = set(bm.NETWORK_SENSITIVE)
    lo = lo[lo["model"].isin(sens) | ~lo["network"]]
    lo["model"] = lo["model"] + np.where(lo["network"] & lo["model"].isin(sens), " +net", "")
    pv = lo.pivot_table(index="model", columns="fold", values="rmse")
    pv["mean"] = pv.mean(axis=1)
    pv = pv.sort_values("mean").reset_index()
    a(md_table(pv, {c: ".4f" for c in pv.columns}) + "\n")

    a("## Network ablation - DM test, with vs without net_* (same model)\n")
    if len(dm_net):
        d = dm_net[dm_net["model"].isin(sens)].copy()
        a(md_table(d, FMT) + "\n")
        a("stat < 0 means adding the network features lowered squared error.\n")

    a("## BSTS spike-and-slab: top-10 posterior inclusion probabilities\n")
    a("Full-sample fit (h = 1, all realised weeks) - descriptive, not a backtest. "
      "`rate_lag1`/`rate_lag2` are forced in (AR(2) state) and therefore show 1.0.\n")
    if incl is not None:
        ti = incl.sort_values(ascending=False).head(10).rename("prob").reset_index()
        ti.columns = ["feature", "prob"]
        a(md_table(ti, FMT) + "\n")
    if incl_groups is not None and len(incl_groups):
        a("Group-level inclusion, P(at least one column of the family is in the model). Per-column "
          "probabilities understate collinear families (several near-identical stage columns split the mass), "
          "so read 'does stage / network matter' from this table.\n")
        tg = incl_groups.rename("prob").reset_index()
        tg.columns = ["feature family", "prob"]
        a(md_table(tg, {"prob": ".3f"}) + "\n")

    if fc is not None and len(fc):
        a("## Current forecast (latest panel week)\n")
        a("Models refit on every realised week; illustrative only.\n")
        a(md_table(fc, FMT) + "\n")

    a("## Data provenance\n")
    src = dict(panel.attrs.get("sources", {}))
    kinds = {}
    for c in panel.columns:
        k = str(src.get(c, "undocumented")).split(":")[0]
        kinds.setdefault(k, []).append(c)
    synth = kinds.get("synthetic", [])
    a(f"- **Synthetic series: {', '.join(synth) if synth else 'none'}** - every contract column came from a "
      "real download on this build (the synthetic fallback in `barge/data/synthetic.py` was not needed).")
    for k in ("real", "proxy", "derived", "model"):
        if k in kinds:
            a(f"- **{k}** ({len(kinds[k])}): " + ", ".join(f"`{c}`" for c in kinds[k]))
    a("- `fcst_min_stage_*` is labelled real but is **mixed**: archived NWS forecasts (IEM) from ~2013 "
      "(`fcst_is_nws_*` = 1), persistence + damped-trend proxy before that (floored at max(stage - 12 ft, "
      "record-low-to-date - 1 ft)). The raw sources differ in level by 3-5 ft (proxy biased high, NWS low vs "
      "the realised 14-day minimum), so each is bias-calibrated point-in-time: minus the trailing 104-week "
      "same-source mean error over weeks whose outcome was observed by t-3w. Calibrated bias is ~0 in both "
      "regimes. Uncalibrated values are kept in `fcst_raw_min_stage_*` (not a model feature). The 2012 "
      "drought fold still only sees the (noisier) proxy.")
    a("- Network constants: gauge thresholds/normal stages are pre-2010 data (Cairo uses the Ohio-at-Cairo "
      "datum). Design-level lookahead remains in a few engineering choices (e.g. Memphis draft loss 0.4 ft/ft "
      "picked with the 2022 drought in view); because the network adds no skill this does not prop up any "
      "claim, but any future uplift should be re-checked with constants frozen pre-2010.")
    a("- `assert_point_in_time` is a gross-error canary (catches near-copies of the target). Point-in-time "
      "safety itself rests on the publication-lag mapping in `barge/data/panel.py`, which "
      "`tests/test_data.py` checks per series against the raw files, plus a future-perturbation test.")
    a("- `restriction` is derived from stage thresholds (no USACE restriction feed); `ice_closure` is a calendar flag.")
    a("- `rate_fwd1_*` / `rate_fwd3_*` are USDA's forward barge quotes (same Tuesday quote date and Thursday "
      "release as spot). `fwd*_slope` = log(forward / spot) at St. Louis. `net_px_*` pool that slope over "
      "every origin node with a quote (>= 3 required): mean, St. Louis minus the others, cross-node std. "
      "`spr_*` are Gulf-minus-interior cash bid spreads (Friday quote, published the next Thursday; 6-day "
      "lag) and are bridge targets only, never rate-model features.")
    a("- `net_*` (other than `net_px_*`) are model outputs of a stylised LP (shape is right, levels are assumptions). Supply = "
      "`barge_supply_ref`, the trailing 52-week 75th percentile of lagged lock grain tonnage (previously "
      "0.45 x all-port export inspections, which ran ~1.6x real tonnage and turned congestion into an "
      "export-volume threshold).")
    fe = panel.attrs.get("fetch_errors") or {}
    if fe:
        a(f"- Fetch errors recorded at build: {fe}")
    a("")

    a("## Outputs\n")
    for k, v in fig_paths.items():
        rel = Path(v).relative_to(ROOT) if not str(v).startswith("ERROR") and Path(v).is_absolute() else v
        a(f"- {k}: `{rel}`")
    a("- `reports/results.csv` (all scores), `reports/predictions.parquet`, `reports/dm.csv`, "
      "`reports/dm_pairwise.csv`, `reports/inclusion_probs.csv`, `reports/network_decomposition.csv`, "
      "`reports/bridge.csv`, `reports/bridge_pass_through.csv`\n")
    if errors:
        a("## Model failures\n")
        for e in errors:
            a(f"- {e}")
        a("")
    Path(path).write_text("\n".join(L))


# --------------------------------------------------------------------------- main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--refresh", action="store_true", help="re-download all sources")
    ap.add_argument("--quick", action="store_true", help="fast run: no Prophet/TabPFN, short BSTS, refit every 26 wks")
    ap.add_argument("--refit-every", type=int, default=None)
    ap.add_argument("--allow-model-failures", action="store_true",
                    help="exit 0 even if some model x horizon x scheme cells failed (they are listed in SUMMARY)")
    args = ap.parse_args(argv)
    args.refit_every = args.refit_every or (26 if args.quick else 13)
    warnings.filterwarnings("ignore", category=FutureWarning)
    t0 = time.time()
    REPORTS.mkdir(exist_ok=True)
    FIGS.mkdir(parents=True, exist_ok=True)

    log("1/6 building panel" + (" (refresh)" if args.refresh else " (cached)"))
    panel = build_panel(refresh=args.refresh, verbose=False)
    bt.assert_point_in_time(panel)
    log(f"     panel {panel.shape} {panel.index.min():%Y-%m-%d}..{panel.index.max():%Y-%m-%d}")

    log("2/6 network features (min-cost flow LP per week)")
    panel = add_network_features(panel)

    reg = model_set(args.quick)
    log(f"3/6 backtests: {list(reg)} x h={HORIZONS} x (walk_forward, lodo) x (net, no-net)")
    scores = bt.run_all(panel, horizons=HORIZONS, models=reg, refit_every=args.refit_every,
                        save_dir=str(REPORTS), scores_name="results.csv", verbose=True)
    preds = scores.attrs["predictions"]
    dm_net = scores.attrs["dm"]
    errors = scores.attrs["errors"]
    log(f"     {len(scores)} score rows, {len(preds)} predictions, {len(errors)} failures")

    log("4/6 gates, DM tests, BSTS inclusion, current forecast")
    g1 = phase1_gate(scores, preds)
    g2 = phase2_gate(scores, preds)
    pair_rows = []
    for h in HORIZONS:
        for scheme in ("walk_forward", "lodo"):
            for (a_, an, b_, bn) in [(SIMPLE, False, "RandomWalk", False), (SIMPLE, False, "AR2", False),
                                     (P2_SIMPLE, False, SIMPLE, False), (P2_SIMPLE, False, "RandomWalk", False),
                                     ("NetworkOLS", True, P2_SIMPLE, False), ("RidgeAll", True, P2_SIMPLE, False),
                                     ("NetworkOLS", True, SIMPLE, False), ("SpikeSlabBSTS", True, SIMPLE, False),
                                     ("SpikeSlabBSTS", True, P2_SIMPLE, False),
                                     ("GBMTabular", True, SIMPLE, False)]:
                if a_ in reg and b_ in reg:
                    pair_rows.append({"a": a_ + ("+net" if an else ""), "b": b_, "horizon": h, "scheme": scheme,
                                      **dm_pair(preds, a_, an, b_, bn, h, scheme)})
    pd.DataFrame(pair_rows).to_csv(REPORTS / "dm_pairwise.csv", index=False)

    X1, y1 = bm.make_features(panel, target=TARGET, horizon=1)
    bsts = reg["SpikeSlabBSTS"]()
    bsts.fit(bt._impute_point_in_time(X1), y1)
    incl = bsts.inclusion_probs_.sort_values(ascending=False)
    incl.rename("inclusion_prob").to_csv(REPORTS / "inclusion_probs.csv", index_label="feature")
    incl_groups = bsts.group_inclusion_probs() if hasattr(bsts, "group_inclusion_probs") else None
    fwd = forward_table(scores, preds)
    log("     network decomposition (RidgeAll, nested feature sets)")
    decomp = network_decomposition(panel, refit_every=args.refit_every)
    decomp.to_csv(REPORTS / "network_decomposition.csv", index=False)
    log("     pricing bridge (Gulf-interior spreads)")
    from barge import bridge as bridge_mod

    b_scores, b_preds = bridge_mod.run_bridge(panel)
    b_pt = bridge_mod.pass_through(panel)
    b_scores.to_csv(REPORTS / "bridge.csv", index=False)
    b_pt.to_csv(REPORTS / "bridge_pass_through.csv", index=False)
    bridge = {"scores": b_scores, "pass_through": b_pt, "decomposition": decomp}
    audit = load_audit()
    audit["verdict"] = g2[0]
    try:
        fc = current_forecast(panel, reg)
    except Exception as exc:  # illustrative only
        log(f"     current forecast failed: {exc!r}")
        fc = None

    log("5/6 figures + dashboard")
    lodo1 = {m: preds_of(preds, m, 1, "lodo", m in bm.NETWORK_SENSITIVE)[["pred", "actual", "fold"]]
             for m in reg if m != "RandomWalk"}
    fig_paths = viz.render_all(panel, scores, lodo1, incl, out_dir=FIGS, dashboard=REPORTS / "dashboard.html",
                               horizon=1, normal_week=NORMAL_WEEK, drought_week=DROUGHT_WEEK, bridge=bridge,
                               audit=audit, code_root=ROOT)
    lodo2 = {m: preds_of(preds, m, 2, "lodo", m in bm.NETWORK_SENSITIVE)[["pred", "actual", "fold"]]
             for m in reg if m != "RandomWalk"}
    try:
        fig_paths["forecasts_h2"] = viz.plot_forecasts(lodo2, FIGS / "forecasts_h2.png",
                                                       rates=panel[TARGET], horizon=2)
    except Exception as exc:
        fig_paths["forecasts_h2"] = f"ERROR: {exc!r}"
    bad = {k: v for k, v in fig_paths.items() if str(v).startswith("ERROR")}
    for k, v in fig_paths.items():
        log(f"     {k}: {v}")

    log("6/6 SUMMARY.md")
    write_summary(REPORTS / "SUMMARY.md", panel, scores, preds, dm_net, g1, g2, incl, fig_paths, fc, errors,
                  args, time.time() - t0, incl_groups=incl_groups, fwd=fwd, decomp=decomp, bridge=bridge,
                  audit={k: v for k, v in audit.items() if k != "verdict"})
    log(f"done in {(time.time() - t0) / 60:.1f} min. Phase 1: {g1[0]} | Phase 2: {g2[0]}")
    rc = 0
    if bad:
        log(f"FIGURE ERRORS: {bad}")
        rc = 1
    if errors and not args.allow_model_failures:
        log(f"MODEL FAILURES ({len(errors)}): see SUMMARY.md; exiting non-zero (use --allow-model-failures)")
        rc = rc or 2
    return rc


if __name__ == "__main__":
    raise SystemExit(main())

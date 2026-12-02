"""Overfitting audit for the forward-curve and price-network results.

usage: PYTHONPATH=. .venv/bin/python research/overfit_checks.py
Writes reports/overfit_checks.md (and prints it).
"""
import sys
from pathlib import Path
import time
import warnings

import numpy as np
from joblib import Parallel, delayed
import pandas as pd

from barge import backtest as bt
from barge import bridge as B
from barge import config as C
from barge import models as bm
from barge import network as nw
from barge.data.panel import build_panel

warnings.filterwarnings("ignore")
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 40)
RNG = np.random.default_rng(7)
N_PLACEBO = int(sys.argv[1]) if len(sys.argv) > 1 else 200
OUT = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    OUT.append(s)


def table(df, fmt="{:.3f}", name=None):
    if name:
        Path("reports/audit").mkdir(parents=True, exist_ok=True)
        df.reset_index().to_csv(f"reports/audit/{name}.csv", index=False)
    say("```")
    say(df.to_string(float_format=lambda v: fmt.format(v)))
    say("```")


def is_fwd(c):
    return c.startswith("fwd")


def is_px(c):
    return c.startswith("net_px_")


def is_lp(c):
    return c.startswith("net_") and not is_px(c)


SETS = {
    "base": lambda c: not (is_fwd(c) or c.startswith("net_")),
    "fwd": lambda c: not c.startswith("net_"),
    "fwd+px": lambda c: not is_lp(c),
}


def wf(X, y, h, cols=None, **kw):
    Xc = X if cols is None else X[cols]
    return bt.walk_forward(bm.RidgeAll, Xc, y, horizon=h, **{"refit_every": 13, **kw})


def err(r):
    return (r["pred"] - r["actual"]).to_numpy()


def skill(r, mask=None):
    e, a = err(r), r["actual"].to_numpy()
    if mask is not None:
        e, a = e[mask], a[mask]
    return 1 - (e ** 2).mean() / (a ** 2).mean()


def design(panel, h, target=C.TARGET):
    X, y = bm.make_features(panel, target=target, horizon=h)
    return bt._impute_point_in_time(X), y


t0 = time.time()
panel = build_panel()
if not any(c.startswith("net_px_") for c in panel.columns):
    panel = nw.add_network_features(panel)
say("# Overfitting audit")
say(f"Panel {panel.index[0].date()} to {panel.index[-1].date()}, {len(panel)} weeks. Model: RidgeAll, walk-forward from 2010, refit every 13 weeks.")
say("Steps tested: A = forward curve (base -> +own forward slope), B = price network (+own forward -> +price network).")

# ------------------------------------------------------------------ 0. reference + train/test gap
say("\n## 0. Reference skill and in-sample vs out-of-sample gap")
REF = {}
rows = []
for h in (1, 2, 4):
    X, y = design(panel, h)
    for name, keep in SETS.items():
        cols = [c for c in X.columns if keep(c)]
        r = wf(X, y, h, cols)
        REF[(h, name)] = r
        # in-sample fit on everything before 2010 vs the OOS skill
        tr = X.index < pd.Timestamp("2010-01-01")
        m = bm.RidgeAll().fit(X.loc[tr, cols], y[tr])
        ins = 1 - ((m.predict(X.loc[tr, cols]) - y[tr]) ** 2).mean() / (y[tr] ** 2).mean()
        mf = bm.RidgeAll().fit(X[cols], y)
        ins_full = 1 - ((mf.predict(X[cols]) - y) ** 2).mean() / (y ** 2).mean()
        rows.append({"h": h, "features": name, "n_cols": len(cols), "oos_skill": skill(r),
                     "in_sample_skill_full": ins_full, "gap": ins_full - skill(r)})
table(pd.DataFrame(rows).set_index(["h", "features"]), name="fit_gap")

# ------------------------------------------------------------------ 1. stability over time
say("\n## 1. Is the gain spread over time or from a few weeks?")
rows = []
for h in (1, 2, 4):
    for step, a, b in (("A fwd curve", "base", "fwd"), ("B price net", "fwd", "fwd+px")):
        ra, rb = REF[(h, a)], REF[(h, b)]
        d = pd.Series(err(ra) ** 2 - err(rb) ** 2, index=ra.index)  # >0 = step helps
        by = d.groupby(d.index.year).sum()
        half = d.index < d.index[len(d) // 2]
        dr = B._drought_mask(d.index)
        top = d.sort_values(ascending=False)
        rows.append({"h": h, "step": step, "years_better": f"{int((by > 0).sum())}/{len(by)}",
                     "gain_1st_half": skill(rb, half) - skill(ra, half),
                     "gain_2nd_half": skill(rb, ~half) - skill(ra, ~half),
                     "gain_non_drought": skill(rb, ~dr) - skill(ra, ~dr),
                     "gain_drought": skill(rb, dr) - skill(ra, dr),
                     "share_from_top10_weeks": top.iloc[:10].sum() / d.sum() if d.sum() > 0 else np.nan,
                     "gain_ex_top10_weeks": (lambda keep: skill(rb, keep) - skill(ra, keep))(
                         ~d.index.isin(top.index[:10]))})
table(pd.DataFrame(rows).set_index(["h", "step"]), name="stability")

# ------------------------------------------------------------------ 2. placebo
say(f"\n## 2. Placebo test ({N_PLACEBO} draws): real features replaced by time-shifted copies")
say("Each draw circularly shifts the feature block by a random 1-10 years, which keeps its autocorrelation and "
    "cross-correlation but breaks the link to the target week. p = share of placebo gains >= the real gain.")
rows = []
for h in (1, 2, 4):
    X, y = design(panel, h)
    n = len(X)
    for step, a, b, pick in (("A fwd curve", "base", "fwd", is_fwd), ("B price net", "fwd", "fwd+px", is_px)):
        cols_b = [c for c in X.columns if SETS[b](c)]
        blk = [c for c in cols_b if pick(c)]
        real = skill(REF[(h, b)]) - skill(REF[(h, a)])
        ref_a = skill(REF[(h, a)])

        def one(k, Xb=X[cols_b], blk=blk, y=y, h=h, ref_a=ref_a):
            Xp = Xb.copy()
            Xp[blk] = np.roll(Xb[blk].to_numpy(), k, axis=0)
            return skill(wf(Xp, y, h)) - ref_a

        ks = [int(RNG.integers(52, min(520, n - 52))) for _ in range(N_PLACEBO)]
        g = np.array(Parallel(n_jobs=10)(delayed(one)(k) for k in ks))
        rows.append({"h": h, "step": step, "real_gain": real, "placebo_mean": g.mean(), "placebo_p95": np.quantile(g, 0.95),
                     "placebo_max": g.max(), "placebo_p": (1 + (g >= real).sum()) / (1 + len(g))})
table(pd.DataFrame(rows).set_index(["h", "step"]), "{:.4f}", name="placebo")

# ------------------------------------------------------------------ 3. design-choice sensitivity
say("\n## 3. Sensitivity to my design choices (price-network step B, gain in skill over +own forward)")


def px_variant(months=1, min_nodes=3, target=C.TARGET, lag=0):
    sl = nw.node_forward_slopes(panel, months=months)
    enough = sl.notna().sum(axis=1) >= min_nodes
    key = target.replace("rate_", "", 1)
    out = pd.DataFrame(index=panel.index)
    out["net_px_sys_slope"] = sl.mean(axis=1).where(enough)
    if key in sl.columns:
        out["net_px_idio_slope"] = (sl[key] - sl.drop(columns=key).mean(axis=1)).where(enough)
    out["net_px_slope_disp"] = sl.std(axis=1).where(enough)
    return out.shift(lag)


def gain_with(px, h, keep_px=None, **kw):
    X, y = design(panel, h)
    base_cols = [c for c in X.columns if SETS["fwd"](c)]
    add = px.reindex(X.index).ffill().fillna(0.0)
    if keep_px:
        add = add[keep_px]
    ra = wf(X, y, h, base_cols, **kw)
    rb = wf(pd.concat([X[base_cols], add], axis=1), y, h, **kw)
    return skill(rb) - skill(ra), bt.diebold_mariano(err(rb), err(ra), h=h).get("pvalue", np.nan)


variants = {
    "as shipped (1m, >=3 nodes, 3 features)": dict(px=px_variant()),
    "3-month forwards instead of 1-month": dict(px=px_variant(months=3)),
    ">=2 nodes": dict(px=px_variant(min_nodes=2)),
    ">=5 nodes": dict(px=px_variant(min_nodes=5)),
    "system slope only": dict(px=px_variant(), keep_px=["net_px_sys_slope"]),
    "idio + dispersion only": dict(px=px_variant(), keep_px=["net_px_idio_slope", "net_px_slope_disp"]),
    "features lagged 1 extra week": dict(px=px_variant(lag=1)),
    "refit every 4 weeks": dict(px=px_variant(), refit_every=4),
    "refit every 26 weeks": dict(px=px_variant(), refit_every=26),
    "test from 2014": dict(px=px_variant(), start="2014-01-01"),
    "test from 2018": dict(px=px_variant(), start="2018-01-01"),
}
rows = []
for name, kw in variants.items():
    row = {"variant": name}
    for h in (1, 2, 4):
        g, p = gain_with(h=h, **kw)
        row[f"h{h}_gain"], row[f"h{h}_p"] = g, p
    rows.append(row)
table(pd.DataFrame(rows).set_index("variant"), name="sensitivity")

# ------------------------------------------------------------------ 4. other origins as target
say("\n## 4. Same recipe on origins I did not design on (target swapped, nothing re-tuned)")
say("Not independent evidence: origin rates move together. It tests whether the recipe is St. Louis-specific.")
rows = []
for o in C.ORIGINS.values():
    tgt = o["column"]
    f1, f3 = C.fwd_column(tgt, 1), C.fwd_column(tgt, 3)
    if tgt not in panel.columns or f1 not in panel.columns or panel[tgt].notna().sum() < 600:
        continue
    s = pd.to_numeric(panel[tgt], errors="coerce")
    own = pd.DataFrame({"fwd1_slope": np.log(pd.to_numeric(panel[f1], errors="coerce").where(lambda v: v > 0) / s.where(s > 0))},
                       index=panel.index)
    if f3 in panel.columns:
        own["fwd3_slope"] = np.log(pd.to_numeric(panel[f3], errors="coerce").where(lambda v: v > 0) / s.where(s > 0))
    px = px_variant(target=tgt)
    row = {"target": tgt.replace("rate_", ""), "designed_on": tgt == C.TARGET}
    for h in (1, 2):
        X, y = bm.make_features(panel, target=tgt, horizon=h)
        X = X[[c for c in X.columns if SETS["base"](c)]]
        Xb = bt._impute_point_in_time(X)
        Xf = bt._impute_point_in_time(pd.concat([X, own.reindex(X.index)], axis=1))
        Xp = bt._impute_point_in_time(pd.concat([X, own.reindex(X.index), px.reindex(X.index)], axis=1))
        r0, r1, r2 = wf(Xb, y, h), wf(Xf, y, h), wf(Xp, y, h)
        row[f"h{h}_base"] = skill(r0)
        row[f"h{h}_A_gain"] = skill(r1) - skill(r0)
        row[f"h{h}_A_p"] = bt.diebold_mariano(err(r1), err(r0), h=h).get("pvalue", np.nan)
        row[f"h{h}_B_gain"] = skill(r2) - skill(r1)
        row[f"h{h}_B_p"] = bt.diebold_mariano(err(r2), err(r1), h=h).get("pvalue", np.nan)
    rows.append(row)
table(pd.DataFrame(rows).set_index("target"), name="other_origins")

# ------------------------------------------------------------------ 5. multiple comparisons
say("\n## 5. Multiple-comparison correction (Holm) on the headline p-values")


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for i, j in enumerate(order):
        run = max(run, (len(p) - i) * p[j])
        adj[j] = min(1.0, run)
    return adj


try:
    g2 = pd.read_csv("reports/network_decomposition.csv")
    fam = g2[g2["features"].isin(["+ forward + capacity LP", "+ forward + price network", "+ forward + both networks"])].copy()
    fam["holm_p"] = holm(fam["dm_p_vs_fwd"])
    table(fam[["horizon", "features", "skill", "dm_p_vs_fwd", "holm_p"]].set_index(["horizon", "features"]))
except Exception as e:  # pragma: no cover
    say("decomposition csv not available:", e)
say("Phase-2 gate family (5 network models x 2 horizons = 10 tests): smallest raw p is RidgeAll h=1 at 0.033 "
    f"-> Holm-adjusted {min(1.0, 0.033 * 10):.2f}.")

# ------------------------------------------------------------------ 6. bridge stability
say("\n## 6. Pricing bridge: split-half stability (conservative timing, +fwd vs base)")
sc, pr = B.run_bridge(panel, timings={"conservative": B.TIMINGS["conservative"]})
rows = []
for (pair, h), g in pr.groupby(["pair", "horizon"]):
    wide = {fs: d.set_index(d.columns[0]) for fs, d in g.groupby("features")}
    last = [k for k in wide if k != "base"][-1] if "fwd" not in wide else "fwd"
    fwd_key = [k for k in wide if "fwd" in k][-1]
    a, b = wide["base"], wide[fwd_key]
    common = a.index.intersection(b.index)
    a, b = a.loc[common], b.loc[common]
    half = common < common[len(common) // 2]
    d = pd.Series(err(a) ** 2 - err(b) ** 2, index=common)
    by = d.groupby(d.index.year).sum()
    rows.append({"pair": B.pair_label(pair), "h": h, "gain_all": skill(b) - skill(a),
                 "gain_1st_half": skill(b, half) - skill(a, half), "gain_2nd_half": skill(b, ~half) - skill(a, ~half),
                 "years_better": f"{int((by > 0).sum())}/{len(by)}",
                 "gain_ex_drought": skill(b, ~B._drought_mask(common)) - skill(a, ~B._drought_mask(common))})
table(pd.DataFrame(rows).set_index(["pair", "h"]), name="bridge_stability")

say(f"\nRuntime {time.time() - t0:.0f}s")
open("reports/overfit_checks.md", "w").write("\n".join(OUT) + "\n")

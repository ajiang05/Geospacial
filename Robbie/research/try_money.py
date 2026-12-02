"""Where (if anywhere) does freight information turn into a predictable, tradable price?

usage: PYTHONPATH=. .venv/bin/python research/try_money.py
Writes reports/money_checks.md. Research only: no costs beyond the stated ones, not a trading rule.
"""
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from barge import backtest as bt
from barge import bridge as B
from barge import config as C
from barge import models as bm
from barge import network as nw
from barge.data.panel import build_panel

warnings.filterwarnings("ignore")
OUT = []
START = "2012-01-01"
HS = (1, 2, 4)


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    OUT.append(s)


AUD = Path("reports/audit")
AUD.mkdir(parents=True, exist_ok=True)


def table(df, fmt="{:.3f}", name=None):
    if name:
        df.reset_index().to_csv(AUD / f"{name}.csv", index=False)
    say("```")
    say(df.to_string(float_format=lambda v: fmt.format(v)))
    say("```")


def err(r):
    return (r["pred"] - r["actual"]).to_numpy()


def skill(r):
    return 1 - (err(r) ** 2).mean() / (r["actual"].to_numpy() ** 2).mean()


def nw_t(x, lags):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n, m = len(x), x.mean()
    d = x - m
    v = (d ** 2).mean()
    for k in range(1, lags + 1):
        v += 2 * (1 - k / (lags + 1)) * (d[k:] * d[:-k]).mean()
    return m / np.sqrt(v / n)


panel = build_panel()
if not any(c.startswith("net_px_") for c in panel.columns):
    panel = nw.add_network_features(panel)
idx = pd.DatetimeIndex(panel.index)
woy = idx.isocalendar().week.to_numpy().astype(float)
SEAS = pd.DataFrame({"sin": np.sin(2 * np.pi * woy / 52.18), "cos": np.cos(2 * np.pi * woy / 52.18),
                     "sin2": np.sin(4 * np.pi * woy / 52.18), "cos2": np.cos(4 * np.pi * woy / 52.18)}, index=idx)


def freight_block(pair, lag):
    """Freight features in $/bu for a bridge pair, lagged ``lag`` extra weeks."""
    f = B.freight_usd_bu(panel, pair)
    d = pd.DataFrame({"f_dev": f - f.rolling(52, min_periods=20).mean(), "df1": f.diff(), "df2": f.diff(2),
                      "df4": f.diff(4)}, index=idx)
    for k in C.FORWARD_MONTHS:
        d[f"fs{k}"] = B.freight_usd_bu(panel, pair, k) - f
    return d.shift(lag)


def market_freight_block():
    lr = np.log(pd.to_numeric(panel[C.TARGET], errors="coerce"))
    d = pd.DataFrame({"r_dev": lr - lr.rolling(52, min_periods=20).mean(), "dr1": lr.diff(), "dr2": lr.diff(2),
                      "dr4": lr.diff(4)}, index=idx)
    for c in ("fwd1_slope", "fwd3_slope", "net_px_sys_slope", "net_px_slope_disp"):
        if c in panel.columns:
            d[c] = panel[c]
    return d


def own_block(s, pct=False):
    x = np.log(s) if pct else s
    return pd.DataFrame({"dev": x - x.rolling(52, min_periods=20).mean(), "d1": x.diff(), "d2": x.diff(2),
                         "d4": x.diff(4)}, index=idx).join(SEAS)


def test(s, fblock, pct=False, hs=HS):
    """Walk-forward ridge: own history vs own history + freight. Returns rows + h=4 preds."""
    x = np.log(s) if pct else s
    base = own_block(s, pct)
    rows, keep = [], {}
    for h in hs:
        y = x.shift(-h) - x
        ok = y.notna() & base["dev"].notna()
        if ok.sum() < 300:
            continue
        ra = bt.walk_forward(bm.RidgeAll, bt._impute_point_in_time(base[ok]), y[ok], start=START, horizon=h)
        rb = bt.walk_forward(bm.RidgeAll, bt._impute_point_in_time(base.join(fblock)[ok]), y[ok], start=START, horizon=h)
        c = ra.index.intersection(rb.index)
        ra, rb = ra.loc[c], rb.loc[c]
        dm = bt.diebold_mariano(err(rb), err(ra), h=h)
        rows.append({"h": h, "n": len(c), "sd_change": float(ra["actual"].std()), "skill_own": skill(ra),
                     "skill_with_freight": skill(rb), "gain": skill(rb) - skill(ra), "dm_p": dm.get("pvalue", np.nan)})
        keep[h] = (ra, rb)
    return rows, keep


# ---------------------------------------------------------------- data
raw = pd.read_csv("data/raw/ams_price_spreads.csv", parse_dates=["date"])
raw = raw[raw["destination"] == "Gulf - Louisiana"]


def cash(commodity, origin, col):
    d = raw[(raw["commodity"] == commodity) & (raw["origin"] == origin)].groupby("date")[col].mean()
    return pd.to_numeric(d, errors="coerce").reindex(idx)


def yahoo(t, col="adjclose"):
    d = pd.read_csv(f"data/raw/yahoo/{t}.csv", parse_dates=["date"]).set_index("date")[col]
    return d.resample("W-FRI").last().reindex(idx)


FUT = {"Corn": yahoo("ZC_F", "close") / 100.0, "Soybeans": yahoo("ZS_F", "close") / 100.0}

say("# Does freight information reach a price you can trade?")
say(f"Walk-forward ridge from {START}, refit every 13 weeks. 'own' = the target's own history + seasonality; "
    "'with freight' adds spot barge freight (level vs 52w mean, 1/2/4-week changes) and the forward-minus-spot freight slopes.")
say("Cash targets use freight lagged one extra week (strictly older than the price). Market targets use Friday close to Friday close "
    "with everything public by that Friday. skill = 1 - MSE/MSE(no change); gain = skill added by freight.")

# ---------------------------------------------------------------- 1. cash decomposition
say("\n## 1. Which piece of the cash price does freight forecast?")
say("interior basis = interior bid - nearby futures; Gulf basis = Gulf bid - nearby futures; spread = Gulf bid - interior bid "
    "= Gulf basis - interior basis (futures cancel).")
rows, SPREAD_PREDS = [], {}
PAIRS = [("Corn", "Illinois", "spr_corn_illinois"), ("Soybeans", "Illinois", "spr_soybeans_illinois"),
         ("Corn", "Iowa", "spr_corn_iowa"), ("Soybeans", "Iowa", "spr_soybeans_iowa"),
         ("Corn", "Nebraska", "spr_corn_illinois")]  # Nebraska is rail-served: placebo with Illinois freight
for com, org, pair in PAIRS:
    ob, db = cash(com, org, "origin_bid"), cash(com, org, "destination_bid")
    fb = freight_block(pair, 1)
    targets = {"interior bid (flat price)": (ob, True), "futures (flat price)": (FUT[com], True),
               "interior basis": (ob - FUT[com], False), "Gulf basis": (db - FUT[com], False),
               "Gulf - interior spread": (db - ob, False)}
    for tname, (s, pct) in targets.items():
        if tname == "futures (flat price)" and org != "Illinois":
            continue
        r, keep = test(s, fb, pct)
        for x in r:
            rows.append({"market": f"{com} {org}" + (" (placebo)" if org == "Nebraska" else ""), "target": tname, **x})
        if tname == "Gulf - interior spread":
            SPREAD_PREDS[(com, org)] = keep
        if tname == "interior basis":
            SPREAD_PREDS[(com, org, "basis")] = keep
t1 = pd.DataFrame(rows)
table(t1.set_index(["market", "target", "h"]), name="money_cash")

# ---------------------------------------------------------------- 2. listed markets
say("\n## 2. Listed markets: grain ETFs, futures, and river-exposed stocks (log returns)")
rows = []
mfb = market_freight_block()
for t, label in (("CORN", "CORN etf"), ("SOYB", "SOYB etf"), ("WEAT", "WEAT etf"), ("ZC_F", "corn futures"),
                 ("ZS_F", "soy futures"), ("ADM", "ADM stock"), ("BG", "Bunge stock"), ("KEX", "Kirby stock")):
    s = yahoo(t, "close" if t.endswith("_F") else "adjclose")
    r, _ = test(s, mfb, pct=True)
    for x in r:
        rows.append({"target": label, **x})
t2 = pd.DataFrame(rows)
table(t2.set_index(["target", "h"]), name="money_listed")
allp = pd.concat([t1["dm_p"], t2["dm_p"]]).dropna()
say(f"Tests in sections 1-2: {len(allp)}. Expected with p<0.05 by chance alone: {0.05 * len(allp):.1f}. "
    f"Observed with p<0.05 AND positive gain: {int(((pd.concat([t1, t2])['dm_p'] < 0.05) & (pd.concat([t1, t2])['gain'] > 0)).sum())}.")

# ---------------------------------------------------------------- 3. freight itself: can you beat the forward?
say("\n## 3. Freight itself: does the model beat the forward quote?")
say("Beating the random walk is not a trade. A freight trade is done at the forward price, so the test is whether the model "
    "forecasts spot at t+k better than the forward quote already does.")
rows = []
spot = np.log(pd.to_numeric(panel[C.TARGET], errors="coerce"))
for months, k in ((1, 4), (1, 5), (3, 13)):
    fcol = f"fwd{months}_slope"
    X, y = bm.make_features(panel, target=C.TARGET, horizon=k)
    X = bt._impute_point_in_time(X)
    r = bt.walk_forward(bm.RidgeAll, X, y, horizon=k)
    sl = pd.to_numeric(panel[fcol], errors="coerce").reindex(r.index)
    ok = sl.notna().to_numpy()
    a = r["actual"].to_numpy()[ok]
    e_m, e_f, e_rw = err(r)[ok], sl.to_numpy()[ok] - a, -a
    excess = a - sl.to_numpy()[ok]  # log(spot_{t+k}) - log(forward_t): payoff of buying the forward
    dm = bt.diebold_mariano(e_m, e_f, h=k)
    rows.append({"forward": f"{months}-month", "weeks_ahead": k, "n": int(ok.sum()),
                 "rmse_random_walk": np.sqrt((e_rw ** 2).mean()), "rmse_forward_quote": np.sqrt((e_f ** 2).mean()),
                 "rmse_model": np.sqrt((e_m ** 2).mean()), "model_skill_vs_forward": 1 - (e_m ** 2).mean() / (e_f ** 2).mean(),
                 "dm_p_model_vs_forward": dm.get("pvalue", np.nan), "mean_long_forward_payoff": excess.mean(),
                 "t_stat_payoff": nw_t(excess, k)})
table(pd.DataFrame(rows).set_index(["forward", "weeks_ahead"]), name="money_forward")

# ---------------------------------------------------------------- 4. paper P&L on the cash spread
say("\n## 4. Paper result if the cash spread could be traded (it cannot be without physical grain and barges)")
say("Position = sign of the forecast 4-week spread change, one non-overlapping trade every 4 weeks, in cents/bu. "
    "'own' uses no freight information, so the freight edge is the difference between the two rows.")
rows = []
for key, keep in SPREAD_PREDS.items():
    if 4 not in keep:
        continue
    label = " ".join(key[:2]) + (" interior basis" if len(key) == 3 else " spread")
    for name, r in zip(("own", "with freight"), keep[4]):
        r = r.iloc[::4]
        p = np.sign(r["pred"].to_numpy()) * r["actual"].to_numpy() * 100
        for cost in (0.0, 2.0):
            q = p - cost
            rows.append({"target": label, "model": name, "cost_c_bu": cost, "trades": len(q), "hit_rate": float((p > 0).mean()),
                         "mean_c_bu": q.mean(), "sd_c_bu": q.std(), "t_stat": q.mean() / q.std() * np.sqrt(len(q)),
                         "sharpe_annual": q.mean() / q.std() * np.sqrt(13)})
table(pd.DataFrame(rows).set_index(["target", "model", "cost_c_bu"]), "{:.2f}", name="money_paper_v1")

# ---------------------------------------------------------------- 5. the two cash trades, freight signal only
say("\n## 5. The two cash trades, using only the freight signal")
say("Trade 1 (river spread): long the Gulf-minus-interior spread = buy interior grain now, sell it delivered at the Gulf later "
    "(what a river merchandiser does). Trade 2 (interior basis): long basis = buy interior cash grain, sell futures (what a "
    "hedged elevator holds); short basis is the reverse (sell cash forward, buy futures).")
say("Signals, both lagged a week: 'rule' = forward freight above spot -> expect the spread to widen (go long spread) and the "
    "interior basis to weaken (go short basis); 'model' = sign of (forecast with freight - forecast without), i.e. only what "
    "freight adds. P&L is per 4-week trade in cents/bu, weekly overlapping trades, Newey-West t-stats. 'adj' removes the "
    "normal seasonal move for that week of the year (past years only), so seasonality cannot be counted as a freight edge.")
BU_BARGE = {"Corn": 1500 * 2000 / 56, "Soybeans": 1500 * 2000 / 60}
H = 4


def seasonal_adjust(d):
    """d minus the mean of the same ISO week in earlier years (needs >= 3 earlier years)."""
    w = pd.Series(pd.DatetimeIndex(d.index).isocalendar().week.to_numpy(), index=d.index)
    prev = d.groupby(w).transform(lambda v: v.shift(1).expanding(min_periods=3).mean())
    return d - prev


rows, curves = [], {}
for com, org, pair in PAIRS:
    ob, db = cash(com, org, "origin_bid"), cash(com, org, "destination_bid")
    fs1 = freight_block(pair, 1)["fs1"]
    for tname, x, rule_dir in (("spread", db - ob, 1.0), ("interior basis", ob - FUT[com], -1.0)):
        d = (x.shift(-H) - x) * 100
        dadj = seasonal_adjust(d)
        keep = SPREAD_PREDS.get((com, org) if tname == "spread" else (com, org, "basis"), {})
        sigs = {"rule": rule_dir * np.sign(fs1)}
        if H in keep:
            ra, rb = keep[H]
            sigs["model"] = np.sign(rb["pred"] - ra["pred"]).reindex(idx)
        for sname, pos in sigs.items():
            df = pd.DataFrame({"pos": pos, "d": d, "dadj": dadj}).loc[START:].dropna(subset=["pos", "d"])
            df = df[df["pos"] != 0]
            pnl, padj = df["pos"] * df["d"], (df["pos"] * df["dadj"]).dropna()
            half = df.index < df.index[len(df) // 2]
            label = f"{com} {org}" + (" (placebo)" if org == "Nebraska" else "")
            rows.append({"market": label, "trade": tname, "signal": sname, "n_weeks": len(df),
                         "hit_rate": float((pnl > 0).mean()), "mean_c_bu": pnl.mean(), "t_stat": nw_t(pnl, H),
                         "mean_1st_half": pnl[half].mean(), "mean_2nd_half": pnl[~half].mean(),
                         "adj_mean_c_bu": padj.mean(), "adj_t_stat": nw_t(padj, H),
                         "adj_usd_per_barge_year": padj.mean() / 100 * 13 * BU_BARGE[com],
                         "sd_c_bu": pnl.std()})
            if sname == "rule":
                curves[f"{label} | {tname}"] = (padj / H).cumsum()
t5 = pd.DataFrame(rows)
table(t5.set_index(["market", "trade", "signal"]), "{:.2f}", name="money_trades")
pd.DataFrame(curves).to_csv(AUD / "money_trade_curves.csv")
say("adj_usd_per_barge_year = seasonally adjusted cents/bu x 13 trades a year x one 1,500-ton barge. Before any costs: "
    "bid/ask on cash grain, barge demurrage, interest, futures margin.")

open("reports/money_checks.md", "w").write("\n".join(OUT) + "\n")

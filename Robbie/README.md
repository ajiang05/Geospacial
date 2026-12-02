# Mississippi grain barge freight forecast

Forecasts the USDA AMS **St. Louis downbound grain barge rate** (% of the 1976 benchmark tariff) 1 and 2 weeks ahead. Inputs are river conditions, the **barge forward curve** (1- and 3-month forward quotes), and two network views: a **min-cost network-flow model of barge capacity** and a **price network** that pools the forward slope across origins. A pricing bridge (`barge/bridge.py`) tests whether freight leads Gulf-minus-interior grain price spreads. Built by the MAIF student quant team.

## Architecture

```
            +--------------------------------------------------------------+
 public     | USDA AMS (rates, lock tons, empties, inspections, diesel)    |
 feeds  --> | USGS NWIS + USACE CWMS (stage), IEM/NWS (stage forecasts)    |
            +---------------------------+----------------------------------+
                                        | barge/data   (fetch.py, panel.py)
                                        v  point-in-time alignment -> week-ending Friday
                      data/processed/panel.parquet  (1 row = what was public by Fri t)
                                        |
                                        | barge/network.py
                                        v  per week: LP on 9-node river graph
                      + net_capacity_reduction, net_min_cost_shock, net_unshipped_tons,
                        net_max_utilization, net_shadow_price
                                        |
                                        | barge/models.py  make_features(panel, h)
                                        v  y_t = log r_{t+h} - log r_t ; X uses rows <= t only
               RandomWalk  SeasonalNaive  AR2  InteractionOLS  NetworkOLS
               SpikeSlabBSTS (Gibbs)  GBMTabular  Prophet  [TabPFN if licensed]
                                        |
                                        | barge/backtest.py
                                        v  walk_forward (expanding, refit 13 wks, purge h)
                                           leave_one_drought_out (2012/22/23/24, 4-wk embargo)
                                           score, diebold_mariano, assert_point_in_time
                      reports/results.csv, predictions.parquet, dm*.csv
                                        |
                                        | barge/viz.py
                                        v
                      reports/figures/*.png, reports/dashboard.html, reports/SUMMARY.md
```

`run.py` runs the whole chain.

## How to run

```bash
PY=.venv/bin/python
$PY run.py              # cached panel -> full backtest -> figures -> dashboard -> SUMMARY.md
$PY run.py --quick      # no Prophet/TabPFN, shorter BSTS chains, refit every 26 weeks
$PY run.py --refresh    # re-download every source first (~5 min)
$PY -m barge.data       # rebuild the panel only and print its coverage table
$PY -m pytest -q        # all tests
```

`run.py` exits 1 if a figure fails and 2 if any model x horizon x scheme cell failed (pass `--allow-model-failures` to exit 0; failures are still listed in SUMMARY). After a code change to `barge/data`, rebuild the cached panel with `python -c "from barge.data import build_panel; build_panel(rebuild=True)"`.

Results go to `reports/`. Start with `SUMMARY.md` (leaderboards, gate verdicts, DM tests, BSTS inclusion probabilities, provenance) and `dashboard.html`, which opens in a browser and loads plotly.js from a CDN.

## Who owns what (team roles)

| Role | Module(s) | Question it answers |
|---|---|---|
| **A - River & Capacity** | `barge/data` (stage, forecasts, restriction/ice), `barge/network.py` | How much barge capacity does the river lose this week, and what does the binding constraint cost? |
| **B - Freight Model** | `barge/models.py`, leave-one-drought-out in `barge/backtest.py` | Phase 1: does stage x exports beat the baselines? Phase 2: do network features add skill in more than one drought? |
| **C - Markets** | `barge/backtest.py` (walk-forward, DM tests, `assert_point_in_time`), `run.py` | Could you have traded the forecast? Is every input truly point-in-time? |
| Shared | `barge/viz.py`, `barge/config.py` | Figures, dashboard, constants |

## Data sources and point-in-time rules

| Column(s) | Source | Publication lag used |
|---|---|---|
| `rate_*` (7 origins) | USDA AMS GTR, agtransport `deqi-uken` | Tuesday quote, public Thursday (+2 d) |
| `barge_grain_tons` | AMS `n4pw-9ygw` (Miss L27 + Ohio Olmsted + Ark L1, short tons) | +5 d |
| `empty_barge_proxy` | AMS `w6ip-grsn`, upbound empty barges at the same locks (from 2005-08) | +5 d |
| `export_inspections` | AMS/FGIS `sruw-w49i`, corn+soy+wheat, metric tons | +4 d |
| `diesel` | EIA PADD 2 retail No.2 via AMS `x88w-atzp` | +1 d |
| `stage_st_louis` | USGS 07010000 (00065), gaps from USACE CWMS | same day |
| `stage_memphis`, `stage_cairo` | USACE CWMS (MVS), most recent weeks from IEM NWS obs | same day |
| `fcst_min_stage_*` | Archived NWS forecasts (IEM, EADM7/MEMT1/CIRI2) from about 2013, using the latest issued by end of Friday. Before that, a persistence + damped-trend proxy (floored at max(stage - 12 ft, record low to date - 1 ft)). Both sources are bias-calibrated point-in-time against the realised 14-day minimum (trailing 104-week same-source mean error, outcomes known by t-3w); raw values in `fcst_raw_min_stage_*` | as issued |
| `barge_supply_ref` | Trailing 52-week 75th percentile of `barge_grain_tons` (network supply input only) | inherits +5 d |
| `restriction` | Derived from stage thresholds (no USACE feed) | - |
| `ice_closure` | Calendar flag, Dec 15 - Mar 15 | - |
| `net_*` | `barge/network.py` LP, using only same-row inputs | - |

**Rule:** a value observed on date *d* with publication lag *L* first appears in the row for the first Friday on or after *d + L*. It is carried forward at most 3 weeks. The tests check, per series against the raw files (rates, grain tons, diesel, inspections), that the panel value at Friday t is the latest raw observation dated on or before t - lag; that forecasts are never used before they were issued; that the forecast calibration only uses resolved outcomes; that changing future rows of the real panel leaves `X_t` unchanged; and that a "cheater" model never sees a test target. The walk-forward also drops the last *h* rows before each forecast origin. `backtest.assert_point_in_time` is only a gross-error canary (it catches near-copies of the target, not e.g. realised future stage); the real guarantee is the publication-lag mapping and those tests.

`panel.attrs['sources']` (also saved to `data/processed/sources.json`) labels every column `real:<url>`, `proxy:<how>`, `derived` or `model:`. No column is synthetic on the current build. `barge/data/synthetic.py` is the offline fallback and labels anything it produces `synthetic`.

## Network model (Role A)

The graph has these edges: twin_cities -> mid_miss -> st_louis -> cairo -> memphis -> gulf; illinois -> st_louis; cincinnati -> lower_ohio -> cairo. Each origin also has an "unshipped" edge to the gulf at $75/t.

Edge capacity is (tons per barge at the allowed draft) x (barges per tow) x (tows per week). Draft falls once the forecast stage drops below a threshold; below 6 ft draft, loaded tons taper linearly to 0 at 4 ft (no cliff). On open-river reaches, tow size also falls with stage, and falls further when `restriction` = 1. Ice closes the Twin Cities edge, and Twin Cities supply is set to 0 with the other origin shares renormalised (no winter loadings above the closed locks).

Supply is `barge_supply_ref` (trailing 52-week p75 of lagged lock grain tonnage). Normal-water weeks then run at about 73% median / 87% p90 bottleneck utilisation and spill in under 1% of weeks; corr(shadow price, exports) is -0.08 (it was 0.76 when supply was 0.45 x all-port export inspections). Gauge thresholds and normal stages come from pre-2010 data; `stage_cairo` is the Ohio-at-Cairo gauge, so its threshold is 13 ft (pre-2010 10th percentile), not the old Thebes-datum 10 ft. They live in `config.NETWORK_STAGE_THRESHOLDS` / `NETWORK_NORMAL_STAGES`.

Each week is solved as an LP with scipy HiGHS. `shadow_price` is a finite-difference marginal cost of one more ton of supply minus that ton's cost along its own path at this week's (light-loading) costs. It is close to, but not exactly, the share-weighted binding HiGHS duals. `max_utilization` counts a closed segment that still has upstream supply as 1.0.

## Limitations (read before trusting a number)

- **Network levels are not calibrated to lock statistics.** Capacities, tow counts, origin shares and cost rates are assumptions; they give the right shape (monotone in stage, with thresholds). Some engineering choices still carry design-level lookahead (e.g. Memphis draft loss 0.4 ft/ft was picked with 2022 in view). Since the network adds no skill this props up no claim, but any future uplift should be re-checked with constants frozen pre-2010.
- **The forecast-stage series is mixed.** Before about 2013 it is a proxy, so the 2012 drought fold never sees real NWS forecasts. Raw NWS forecasts beyond 48 hours assume no rain and run low (bias about -1.9 ft at St. Louis); the proxy ran high (+1.6 ft). Point-in-time calibration takes both biases to about 0, but the proxy is still noisier (MAE 3.2 ft vs 2.0 ft). SUMMARY reports a 2014+ walk-forward table so every test row uses one source.
- **Latest-vintage data only.** AMS/EIA revisions are not modelled.
- **Leave-one-drought-out trains on data after the held-out drought.** It measures whether a model generalises to an unseen drought, not whether you could have traded it. Use walk-forward for that.
- **Small drought samples.** Each drought fold is 13-26 weeks, so per-drought RMSE is noisy. With about 10 model and horizon comparisons, a single DM p < 0.05 is weak evidence.
- **BSTS inclusion probabilities** in SUMMARY come from one full-sample fit and are descriptive.
- **TabPFN** is installed but needs a one-time licence acceptance (`TABPFN_TOKEN`) before it is registered. **Prophet** is slow (one Stan fit per refit).
- **Thresholds are approximate.** The restriction thresholds and the 1976 benchmark tariffs in `config.py` are approximate.
- `shadow_price` is non-monotone at extreme low water. The overflow edge caps it at $75/t, and the subtracted path cost rises with light loading, so it dips below about -7 ft at St. Louis. Use `min_cost_shock` / `capacity_reduction` for severity.
- **DM tests** use the standard DM/HLN variance (unweighted autocovariances up to lag h-1). For pooled leave-one-drought-out predictions only within-fold lag pairs are used. An earlier version used Bartlett weights, which understated the h=2 variance and made p-values too small.
- `run.py` sets `OMP_NUM_THREADS=1`. Without it, the hundreds of small HistGradientBoosting fits run about 7x slower, because OpenMP oversubscribes threads (sklearn and torch each load their own libomp).

## Latest results (full `python run.py`, see `reports/SUMMARY.md`)

- **Phase 1 gate: WEAK PASS.** InteractionOLS (river stage x exports) beats RandomWalk, SeasonalNaive and AR2 on RMSE in every scheme and horizon, but significantly only in leave-one-drought-out at h=1.
- **The forward curve is the main result.** USDA publishes 1- and 3-month forward barge quotes with the spot rate. Adding log(forward / spot) at St. Louis (`ForwardOLS`) lifts walk-forward skill from +0.04 to +0.13 at 1 week and to +0.20 at 2 weeks (DM p < 0.01). It passes a 200-draw placebo test, holds in both halves of the sample and on every other origin.
- **Phase 2 gate: MARGINAL - keep ForwardOLS.** The capacity LP (`net_*` except `net_px_*`) adds nothing at 1-4 weeks. The price network (`net_px_*`, forward slope pooled across origins) beats ForwardOLS on average, but the best p-value is 0.33 after a Holm correction for 10 comparisons, the gain fades after 2018 and disappears when the features are lagged a week.
- **Tradability.** Freight information does not forecast corn/soy futures, the CORN/SOYB/WEAT ETFs, ADM/Bunge/Kirby, or freight beyond its own forward quote. It shows up only in Illinois Gulf-minus-interior cash spreads and interior basis; a paper trade earns 2-3 c/bu per 4 weeks before costs, concentrated in 2014 and 2022-23, and a rail-served placebo earns almost as much.

## Recreate everything from scratch

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python run.py --refresh                              # 1. download public data, build panel, backtest, dashboard (~12 min)
.venv/bin/python -m pytest -q                                  # 2. 104 tests, incl. point-in-time checks against the raw files
PYTHONPATH=. .venv/bin/python research/overfit_checks.py 200   # 3. robustness audit -> reports/audit/*.csv (~10 min)
.venv/bin/python research/fetch_yahoo.py                       # 4. futures / ETF / stock closes for the tradability tests
PYTHONPATH=. .venv/bin/python research/try_money.py            # 5. tradability + cash-trade backtests -> reports/audit/*.csv
.venv/bin/python run.py                                        # 6. rerun so the dashboard picks up the audit tables
.venv/bin/python research/make_standalone.py                   # 7. reports/dashboard_standalone.html (works offline)
```

The download bundle in the dashboard also ships `data/processed/panel.parquet`, so `python run.py` works without step 1's download; the raw-file tests in step 2 need `--refresh` first. Newer data weeks will move the numbers slightly.

| Research script | What it does |
|---|---|
| `research/overfit_checks.py` | Placebo test, split-half and per-year stability, design-choice sensitivity, other origins as targets, Holm correction, bridge stability |
| `research/try_money.py` | Does freight forecast flat price, basis, spreads, ETFs, stocks; model vs the forward quote; the two cash-trade backtests |
| `research/fetch_yahoo.py` | Daily closes used by `try_money.py` |
| `research/make_standalone.py` | Inlines plotly.js so the dashboard is one shareable file |

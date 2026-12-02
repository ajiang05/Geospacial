<h1 align="center">What predicts Mississippi River barge freight?</h1>

<p align="center">
  <b>Fall 2026 Quant Club geospatial project</b><br>
  Aidan Jiang · Aditya Patel · Adya Bharadwaj · Robbie W.
</p>

<p align="center">
  <img alt="Python 3.12" src="https://img.shields.io/badge/python-3.12-2a78d6">
  <img alt="Data: public only" src="https://img.shields.io/badge/data-public%20only-0ca30c">
  <img alt="Weekly panel 2003 to 2026" src="https://img.shields.io/badge/weekly%20panel-2003--2026-52514e">
  <img alt="10 forecast models" src="https://img.shields.io/badge/models-10-eb6834">
  <img alt="104 tests" src="https://img.shields.io/badge/tests-104-0ca30c">
</p>

<p align="center">
  <img src="docs/img/tour.gif" alt="A tour through the tabs of the interactive dashboard" width="900">
</p>

<p align="center">
  <a href="Robbie/dashboard/barge_freight_dashboard.html"><b>Interactive dashboard</b></a> ·
  <a href="Robbie/README.md"><b>Forecast pipeline</b></a> ·
  <a href="Aidan/"><b>ETF and basis analysis</b></a> ·
  <a href="#whose-work-is-where"><b>Everyone's work</b></a>
</p>

> **Question.** Do river conditions and transportation networks improve forecasts of St. Louis grain-barge rates beyond what the barge forward curve already tells us, and does any of that carry through to grain prices?
>
> **Short answer.** St. Louis forward quotes added the clearest and most consistent forecast signal. Quotes from other origins helped a little at short horizons, but the gain weakened after 2018. The physical river network showed how low water constrains capacity while adding little to the forecast. At four weeks the model had slightly higher error than the quoted forward price. Freight did not move grain ETFs or futures; it showed up only in Illinois cash spreads and interior basis.

## The dashboard

Everything below is a screenshot of [`Robbie/dashboard/barge_freight_dashboard.html`](Robbie/dashboard/barge_freight_dashboard.html). The real thing is one self-contained file with hover, zoom and legend toggles: download it and open it in a browser (GitHub shows HTML files as source, so it will not render on this site).

<p align="center">
  <img src="docs/img/hero.png" alt="Dashboard overview: headline numbers and the St. Louis barge rate against river stage, 2003 to 2026" width="900">
</p>

## The story in six charts

### 1. Low water turns river segments into bottlenecks

A min-cost flow of grain to the Gulf on a nine-node river graph, solved every week. In October 2022 the Cairo to Memphis reach binds, capacity falls 30% and 29k tons are stranded upstream.

<p align="center">
  <img src="docs/img/section-network.png" alt="River network in a normal week and in the October 2022 low-water week" width="860">
</p>

### 2. The forward curve carries the forecast

One ridge model, the same walk-forward test, feature blocks added in turn. Adding the St. Louis forward slope roughly doubles one-week skill. Pooling the slope across origins adds a little more. The capacity model adds nothing on top.

<p align="center">
  <img src="docs/img/bridge-1.png" alt="Skill against a random walk by forecast horizon as feature blocks are added" width="860">
</p>

### 3. The forward signal clears a placebo; the price network barely does

Blue is the skill the real features add. Grey is what 95% of fake features stay under: the same series shifted 1 to 10 years in time, 200 times.

<p align="center">
  <img src="docs/img/audit-1.png" alt="Skill added by real features against the 95th percentile of 200 placebo draws" width="860">
</p>

### 4. The price network's gain fades after 2018

<p align="center">
  <img src="docs/img/audit-2.png" alt="Skill added in each half of the 2010 to 2026 test period" width="860">
</p>

### 5. Big drought-week swings stayed hard to call

Predicted against actual one-week change in log rate, one panel per held-out drought.

<p align="center">
  <img src="docs/img/section-forecasts.png" alt="Leave-one-drought-out forecasts against actual for 2012, 2022, 2023 and 2024" width="860">
</p>

### 6. Freight reaches cash spreads, not futures, ETFs or stocks

<p align="center">
  <img src="docs/img/audit-3.png" alt="Skill added by freight information for each market target at four weeks" width="860">
</p>

<details>
<summary><b>More from the dashboard</b> (model leaderboard, Bayesian inclusion, price bridge, paper trade)</summary>
<br>

**Which models beat the random walk?**

<img src="docs/img/section-leaderboard.png" alt="Model leaderboard: out-of-sample skill per model, horizon and validation scheme" width="860">

**What the Bayesian model keeps**

<img src="docs/img/section-inclusion.png" alt="Spike-and-slab posterior inclusion probabilities" width="860">

**When forwards sit above spot, spot rises**

<img src="docs/img/bridge-2.png" alt="Network-wide forward slope against the following four-week change in the St. Louis rate" width="860">

**Barge freight is most of the Gulf-interior price gap**

<img src="docs/img/bridge-3.png" alt="Gulf minus Illinois interior corn bid against barge freight in dollars per bushel" width="860">

**Freight helps forecast the spread, mostly for Illinois**

<img src="docs/img/bridge-4.png" alt="Skill added by freight when forecasting Gulf-interior spreads" width="860">

**Paper result of the two cash trades**

<img src="docs/img/audit-4.png" alt="Paper result of the two cash trades" width="860">

</details>

## Grain markets: ETFs and cash basis

Aidan's analysis in [`Aidan/`](Aidan/) asks whether freight shows up in grain prices. The notebook and scripts were re-run on 2 December 2026 with data through the week ending 27 November 2026.

**Freight and grain ETFs do not move together.** Same-week correlations of Illinois River freight changes with CORN, SOYB and WEAT returns are -0.002, -0.022 and +0.012 over 746 weeks, and none of the 85 lead-lag comparisons passes the multiple-test adjustment.

<p align="center">
  <img src="docs/img/aidan-leadlag.png" alt="Lead-lag correlation heatmap of freight changes against grain ETF returns" width="860">
</p>

**Freight does move local cash basis in the same week, but does not predict it.** A $10/short-ton freight increase goes with a 3.0 cent/bushel weaker Illinois corn basis and a 9.4 cent weaker soybean basis. Adding earlier freight changes the holdout forecast error by less than 0.5% either way.

<p align="center">
  <img src="docs/img/aidan-basis.png" alt="Illinois cash basis and barge freight: same-week association and holdout forecast value" width="860">
</p>

<details>
<summary><b>The underlying series</b></summary>
<br>

<img src="docs/img/aidan-levels.png" alt="Illinois River barge freight, grain ETF prices and weekly changes since 2012" width="860">

</details>

## Key results

| Finding | Number |
| --- | --- |
| One-week skill, river x exports model (InteractionOLS) | 0.039 |
| One-week skill after adding the St. Louis forward quote (ForwardOLS) | 0.127 |
| Skill added by the physical capacity network at one week (ridge) | 0.136 to 0.139 |
| Skill added by cross-origin quotes: before 2018, after 2018 | +0.042, +0.011 |
| Best adjusted p-value for a network model against ForwardOLS | 0.33 |
| Four-week RMSE: forward quote, our model | 0.229, 0.232 |
| Harvest progress as a feature | None of 36 differences significant (smallest adjusted p = 0.191) |
| Same-week correlation of freight with CORN, SOYB, WEAT returns | -0.002, -0.022, +0.012 |
| Basis change per $10/ton freight increase: corn, soybeans | -3.0, -9.4 cents/bushel |

Skill is one minus the model's mean squared error divided by that of predicting no change.

## How it works

```mermaid
flowchart TD
    A["Public feeds<br>USDA AMS · USGS · USACE · NWS · Yahoo"] --> B["Weekly panel<br>one row = what was public by Friday"]
    B --> C["River network<br>min-cost flow on a 9-node graph"]
    B --> D["Ten forecast models<br>random walk to ridge, BSTS, GBM, Prophet"]
    C --> D
    D --> E["Backtests<br>walk-forward and leave-one-drought-out"]
    E --> F["Robustness audit<br>placebo, split-half, Holm correction"]
    E --> G["Tradability tests<br>futures, ETFs, stocks, basis, cash spreads"]
    F --> H["Dashboard"]
    G --> H
```

Every forecast uses only what was public that Friday: each series is shifted by its publication lag, and the tests check the panel against the raw files.

## Whose work is where

| Folder | Contents |
| --- | --- |
| [`Robbie/`](Robbie/) | The forecasting pipeline: data fetch, weekly panel, river network model, ten forecast models, backtests, robustness audit and tradability tests, plus the interactive dashboard in [`Robbie/dashboard/`](Robbie/dashboard/). See [`Robbie/README.md`](Robbie/README.md) |
| [`Aidan/`](Aidan/) | Grain ETF and Illinois cash-basis analysis: the executed notebook, `basis_analysis.py`, tests, result tables in `outputs/` and the written findings (PDF). See [`Aidan/README.md`](Aidan/README.md) |
| [`Aditya/`](Aditya/) | The forecast write-up: what was built, the issues the results raise, and the numbers behind each finding |
| [`Adya/`](Adya/) | The harvest-progress test: whether crop progress can replace diesel as a feature (it cannot; none of 36 differences is significant) |
| [`Team/`](Team/) | The team's shared working notes |
| [`docs/img/`](docs/img/) | The screenshots and figures used on this page |

## Run it

The forecasting pipeline, from `Robbie/`, with Python 3.12:

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python run.py            # uses the bundled data panel
.venv/bin/python run.py --refresh  # re-downloads every public source first (about 12 minutes)
.venv/bin/python -m pytest -q
```

The ETF and basis analysis, from `Aidan/`, with Python 3.10 or newer:

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python basis_analysis.py --refresh   # cash basis against freight
.venv/bin/python plot_basis_findings.py        # the basis figure
.venv/bin/jupyter lab barge_grain_relationships.ipynb
```

All data is public (USDA, USGS, USACE, NWS, Yahoo) and no accounts or keys are needed. [`Robbie/README.md`](Robbie/README.md) and [`Aidan/README.md`](Aidan/README.md) have the full steps, the data sources, the timing rules and the limitations.

## Caveats

This is student research on historical public data. It is not a trading rule or investment advice. Paper-trade figures are before all costs, and a rail-served placebo market earned nearly as much. The river network's capacity assumptions are approximate.

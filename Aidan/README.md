# Barge freight and grain markets

Open `barge_grain_relationships.ipynb` to compare USDA weekly river freight with CORN, SOYB, WEAT, and grain relative-performance measures. Optional CSV input supports actual futures spreads or cash basis.

## Run

Use Python 3.10 or newer. From this directory:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m ipykernel install --prefix .venv --name grainspread --display-name 'Python (grainspread)'
jupyter lab barge_grain_relationships.ipynb
```

Select the Python (grainspread) kernel and run all cells. The first data download requires internet access. Change dates, route, or CSV paths in the configuration cell. Cached downloads live in `data/cache/`; set `REFRESH=True` to update. The default end date follows the day of execution, and partial weeks are excluded.

## CSV inputs

Empty header templates are in `data/templates/`. Add real data to copies and point the notebook's configuration at those copies.

| Input | Format | Meaning |
| --- | --- | --- |
| `BARGE_CSV` | `date,location,rate` | USDA quote as percent of route tariff, **not dollars/ton**; accepts USDA export column capitalization and extra columns. |
| `MARKET_CSV` | `date,CORN,SOYB,WEAT` | Positive adjusted daily closes in USD. |
| `SPREAD_CSV` | `date,corn_dec_mar,basis_corn,...` | User-defined signed spread **levels**, one column per spread. Set `SPREAD_UNITS` and document construction. |

Use ISO dates (`YYYY-MM-DD`) and blank cells for missing quotes. Duplicate date/location pairs or market dates are rejected. Whole missing weeks are never forward filled. Default ETF spreads are differences in log returns, not dollar-price differences or futures calendar spreads.

## Analysis and outputs

The notebook includes coverage checks, seasonal charts, weekly change correlations, lead–lag scans, rolling/subperiod stability, Newey–West regression inference, multiple-comparison adjustments, and a chronological holdout comparison against a seasonal/autoregressive baseline. The default predictive model applies an additional one-week publication buffer; this is an assumed timing safeguard, not a vintage-aware trading backtest.

CSV tables and a run manifest are written to `outputs/`. Rerunning overwrites those tables; copy outputs if retaining multiple configurations. Correlation does not establish causation, and evidence of association need not imply forecast value.

## Validation status

The notebook and `basis_analysis.py` were last run end to end on 2 December 2026 with live USDA and Yahoo data (sample January 2012 to the week ending 27 November 2026). The executed notebook, the tables in `outputs/` and the figure in `outputs/basis/figures/` come from that run. Core numerical logic is also checked with synthetic fixtures, kept separate from research data.

## Local cash basis extension

The final notebook section analyzes Illinois corn and soybean **cash minus futures basis** using the paired prices in [USDA Grain Basis](https://agtransport.usda.gov/Grain/Grain-Basis/v85y-3hep), dataset `v85y-3hep`. Both prices refer to the historical observation week; no future realized cash price is used. These state-level elevator bids are a regional proxy for river exposure.

Run the final section independently, or use:

```sh
source .venv/bin/activate
python basis_analysis.py
```

The loader paginates and caches the USDA basis data. It reuses the existing freight cache. To use a downloaded full USDA CSV export:

```sh
python basis_analysis.py --basis-csv /path/to/basis.csv
```

The analysis verifies `bid - futures_price = basis`, excludes invalid futures month labels and changes across contract switches, retains missing weeks, and estimates same-week and lagged relationships controlling for calendar months and lagged basis changes. Holdout forecasts use two- and three-week lags for both freight and basis to allow for assumed publication delays. Actual historical publication timestamps and contract-year identifiers are unavailable; this is not a verified real-time backtest. The contract-switch exclusion reduces rollover effects but cannot resolve unreported pricing-time differences.

Results, data-quality checks, a run manifest, and a generated findings summary are saved under `outputs/basis/`. Read the **current run manifest** first: network failure produces a blocked status and no new empirical estimates. Old CSVs, if any, must not be interpreted as current-run results. The ETF outputs remain separate.

The extension's data checks and numerical pipeline can be verified with `python -m unittest discover -s tests -v`; synthetic fixtures are used only for tests.

## Sources

- [USDA downbound grain barge rates](https://agtransport.usda.gov/Barge/Downbound-Grain-Barge-Rates/deqi-uken), Socrata dataset `deqi-uken` (weekly percent-of-tariff quotes).
- [USDA Grain Transportation Report](https://www.ams.usda.gov/services/transportation-analysis/gtr).
- [Teucrium funds](https://teucrium.com/agricultural-commodity-etfs).
- [yfinance](https://ranaroussi.github.io/yfinance/reference/api/yfinance.download.html), adjusted Yahoo Finance closing prices.

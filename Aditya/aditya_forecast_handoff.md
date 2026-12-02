# Geospatial Quant slideshow handoff

**Suggested title:** What Predicts Mississippi River Barge Freight?

**Research question:** Do river conditions and transportation networks improve forecasts of St. Louis grain-barge rates beyond what the barge forward curve already tells us? Does any of that information carry through to grain prices?

**Opening takeaway:** St. Louis forward quotes added the clearest and most consistent forecast signal. Cross-origin quotes helped modestly at short horizons, but the gains weakened after 2018. The physical network illustrated how low water can constrain freight capacity, while adding little to the forecast once river and market data were in the model. At four weeks, the model had slightly higher forecast error than the quoted forward price.

## 1. What we built

- **Target.** Predict the log change in the USDA AMS St. Louis downbound grain-barge spot rate from Friday $t$ to $t+h$. The spot rate is quoted as a percentage of the 1976 benchmark tariff. The core forecast and validation gates use 1- and 2-week horizons. The feature audit and cash-spread work also test 4 weeks. The direct comparison with freight forward quotes uses 4, 5 and 13 weeks.
- **Data.** The dashboard's weekly panel spans January 2003 to November 2026. The expanding forecast backtest starts in 2010 and the grain-spread backtest starts in 2012. Inputs include USDA spot and forward freight quotes at seven origins, lock tonnage, empty barges, export inspections, diesel, USGS/USACE gauges, and archived NWS forecasts where available.
- **Physical capacity network.** A weekly minimum-cost flow model routes grain through a nine-node river graph to the Gulf. Lower water cuts allowable draft or tow size and can create binding reaches. Model outputs include capacity reduction, unshipped tonnage, utilization, cost shock and shadow price. The dashboard's October 2022 snapshot estimates 30% capacity loss, 29,000 tons unshipped and one binding reach. Label those as **model estimates**.
- **Price network.** This uses quotes across origins. It summarizes the average one-month forward slope, how far St. Louis differs from the other origins, and dispersion across origins. A forward slope is the log of the forward quote divided by the spot rate.
- **Models.** Random walk (zero predicted change), seasonal naive and AR(2) serve as benchmarks. InteractionOLS adds river conditions and an interaction between river stage and export inspections. ForwardOLS adds St. Louis forward-curve inputs. NetworkOLS adds cross-origin price features, and RidgeAll supports the same-model comparisons across feature sets. We also tested Bayesian spike-and-slab (BSTS), tabular gradient boosting and Prophet.

## 2. The forecast issues the slides should explain

| Issue | What happened | Slide treatment |
| --- | --- | --- |
| **The benchmark changed the conclusion.** | InteractionOLS beat the basic benchmarks on RMSE, but the Phase 1 gate was a **weak pass**. The statistically significant comparison was at one week in the held-out droughts. Once we added St. Louis forward quotes, ForwardOLS became the more demanding baseline. | Show no-change, river/exports, and own forward quote in that order. Use ForwardOLS to judge the added network terms. |
| **The largest moves were hard to call.** | The models could improve average error and still miss the size or direction of a drought-week swing. In the 2022 held-out drought, on the week labeled Sept. 30 the actual one-week move was **+0.595 log points** and RidgeAll predicted **+0.015**. On Oct. 7, actual was **+0.157** and RidgeAll predicted **−0.224**. On Nov. 4, actual was **−0.677** and RidgeAll predicted **−0.266**. | Annotate two of those points on the 2022 **Forecast vs actual** plot. Use log points on the axis. Label the panel as a held-out drought test. |
| **The physical network was more informative about bottlenecks than future rates.** | One-week Ridge skill was **0.136** with the St. Louis forward slope and **0.139** after adding the capacity model. At four weeks it fell from **0.366 to 0.349**. A plausible explanation is that gauges and quotes already capture some of the same risk. The capacity assumptions are approximate and some settings were chosen with the 2022 drought in view. | Keep the normal/low-water network map as an explanation of the mechanism. Use the feature comparison to show what the network actually added to the forecast. |
| **The price network's lift weakened over time.** | Adding cross-origin slopes to a Ridge forecast improved walk-forward skill by about **+0.026, +0.014 and −0.002** at 1, 2 and 4 weeks. In the 2018–2026 half the gains were **+0.011, −0.006 and −0.007**. A one-week extra lag reduced the one-week gain to **+0.008 (p = 0.335)**. Switching to 3-month quotes erased the one-week gain. | Give the split-period chart its own slide. Include the one-week lag as the timing sensitivity check. |
| **The strongest network comparison fell short after multiple testing.** | The Phase 2 gate checked whether the models beat both ForwardOLS and their own versions without network features on walk-forward RMSE and in at least two drought folds. It also checked the two halves of the walk-forward sample and applied a Holm correction to account for 10 comparisons. The best adjusted p-value was **0.33**. Dashboard verdict: **marginal. Keep ForwardOLS.** | Put **adjusted p = 0.33** beside the leaderboard result. The audit's **p = 0.003** is the unadjusted result for a different one-week Ridge feature comparison. |
| **The water-level forecast input changed mid-history.** | Before about 2013 we used a persistence/damped-trend proxy. Later weeks use NWS forecasts archived as issued. The 2012 drought uses the proxy. After point-in-time bias calibration, the reported stage forecast MAE was about **3.2 ft** for the proxy and **2.0 ft** for the NWS series. The 2014+ walk-forward check uses one forecast source on every test row. | Mark the source break and mention the 2014+ check. The error figures are for stage forecasts in feet. |
| **Publication timing affected how much signal was usable.** | Tuesday freight quotes become public Thursday. Lock tonnage and inspections also arrive with lags. The model aligns inputs to the Friday they became available and purges recent training rows by forecast horizon. For cash spreads, the as-published setup lets freight partly nowcast a spread that has already moved. The conservative test lags freight one extra week. | Use the conservative cash-spread chart. Put the publication-timing rule on the methods slide. Historical inputs use the latest available data vintage, so revisions remain a limitation. |
| **The drought test and the historical forecast test answer different questions.** | Leave-one-drought-out holds out 2012, 2022, 2023 or 2024 with a four-week embargo. Each fold is only 13–26 weeks long and its training set can include years after the drought. Walk-forward uses earlier observations and refits every 13 weeks. | Use walk-forward for historical forecasting claims. Use the four held-out folds to show how a model handles an omitted drought, including big misses. |

## 3. Numbers for the forecast results slides

### Which inputs moved forecast accuracy?

This is the same Ridge model with feature groups added in turn. The rows use all walk-forward test weeks. Skill equals one minus the model's mean squared error divided by the no-change forecast's mean squared error. A score of 0.20 means 20% lower mean squared error than predicting no change.

| Feature set | 1-week skill | 2-week skill | 4-week skill |
| --- | ---: | ---: | ---: |
| River + exports baseline | 0.068 | 0.127 | 0.268 |
| + St. Louis forward slope | 0.136 | 0.205 | 0.366 |
| + St. Louis forward slope + physical capacity network | 0.139 | 0.207 | 0.349 |
| + St. Louis forward slope + cross-origin price network | 0.162 | 0.219 | 0.364 |
| + St. Louis forward slope + both networks | 0.158 | 0.214 | 0.349 |

The own forward slope roughly doubled one-week Ridge skill and cleared a 200-draw test against features shifted 1–10 years in time. It added skill in both halves of the sample. In the separate OLS comparison, one-week skill rose from **0.039** (InteractionOLS) to **0.127** (ForwardOLS), and two-week skill rose from **0.037** to **0.198**. Use one comparison per visual and label the model.

For the leaderboard, one-week walk-forward RMSE was **0.1267** for random walk, **0.1184** for ForwardOLS and **0.1162** for RidgeAll with network features. The dashboard's **+0.240** RidgeAll banner averages across variants. The **+0.252** leaderboard mean refers to the network-enabled RidgeAll row. The banner's **+0.008** median uplift pools comparisons with and without network features and should not be credited to the physical network alone.

### Which individual features showed up most?

The one-week Bayesian model's full-sample fit most often selected the **St. Louis one-month forward slope (91.7%)**, **cross-origin slope dispersion (84.6%)** and **lagged lock grain tonnage (71.0%)** among optional features. The two rate lags were forced into this model. These are posterior inclusion probabilities for one model. For claims about gains on unseen data, use the feature-set table above. River stage, forecast minimum stage, seasonality, export inspections, empty-barge counts and diesel belong in the input description. The out-of-sample results compare feature groups.

## 4. What happened when we tried to turn it into a strategy?

**Direct freight test.** The practical baseline is the quoted price at which we would try to trade. At four weeks, no-change RMSE was **0.288**, the one-month forward quote's RMSE was **0.229** and the model's was **0.232** (**p = 0.48** for the model versus the quote). At five weeks both round to **0.253**. At 13 weeks the three-month quote was **0.310** and the model **0.315**. The simple long-forward payoff was also small, with a t-statistic of **0.31** in the four-week test.

**Grain cash prices.** The pricing bridge forecasts the change in the Gulf export bid minus the interior elevator bid for the same crop. With conservative timing, four-week Illinois corn spread skill improved from **0.154** with spread history and seasonality to **0.250** after adding spot and forward freight features. Iowa was more mixed. Illinois corn's historical 13-week changes had a fitted freight pass-through of **0.58**, an in-sample estimate. The separate tradability audit found no convincing improvement for corn or soybean futures, CORN/SOYB/WEAT ETFs or the listed companies tested.

**Paper trades and placebo.** The team tested a four-week long/short Gulf–interior spread and interior basis (local cash price minus nearby futures), using a one-week-old signal. The Illinois corn model-based interior-basis result was **+3.6¢/bushel per four-week trade**, seasonally adjusted, **t = 3.1**. The rail-served Nebraska placebo earned **+3.0¢/bushel**, **t = 2.4**, on the comparable paper test. That weakens the case that the payoff came specifically from river freight. Both use state-average cash bids and exclude execution costs, financing, demurrage and futures margin. Executing the cash-trade idea would require access to physical grain and freight.

**S&P 500 comparison.** We discussed it as a possible comparison once there is an executable, sized strategy with a defined capital base and a dated series of net returns. The freight RMSE and the cash paper results answer different questions from an equity-return comparison. Leave the S&P comparison as future work in this deck.

## 5. Suggested slide edits

| Slide | Headline to use | Figure or edit |
| --- | --- | --- |
| 1. Research question | **Can river conditions improve freight forecasts beyond the forward curve?** | Use the dashboard's **Overview** chart with droughts shaded. Say what we predict and at which horizons. |
| 2. Data and testing | **Every forecast uses the information available that Friday** | Show a simple quote/publication/forecast timeline. Mention the NWS series break and explain what each validation scheme tests. |
| 3. Feature results | **The St. Louis forward quote added the most forecast skill** | Use the **Forward curve & price bridge** feature chart for all test weeks. Put the same-model feature table in the appendix. |
| 4. What the models missed | **Large drought-week swings remained hard to forecast** | Use the 2022 **Forecast vs actual** panel. Call out Sept. 30 and Oct. 7. Move the physical network map here or to the next slide if it already has a place in the deck. |
| 5. Robustness | **Cross-origin gains faded after 2018** | Use the split-half chart in **Robustness & tradability**, with the extra-lag result and adjusted **p = 0.33** in the notes. Keep ForwardOLS as the main benchmark. |
| 6. Economic value | **The four-week forward quote had lower forecast error** | Show **0.229 vs 0.232 RMSE**, with the Illinois and Nebraska cash paper results as a secondary panel or a speaker note. Label the cash figures pre-cost and seasonally adjusted. |
| 7. Conclusion | **Forward prices carried the most reliable signal** | Close with what the project established about prediction, where geography helped explain the mechanism, and where the trading evidence fell short. Keep the full leaderboard, assumptions and model list in the appendix. |

**Suggested closing line for the presenter**

> We could forecast some of the week-to-week movement in St. Louis barge freight. The quote from St. Louis itself carried the best signal. Information from other origins helped in parts of the sample, and the river model showed where capacity could break down. The gains weakened in recent years, and the freight model had higher error than the actual forward quote at four weeks. That gives us a clearer research result about where the forecast signal comes from and what it would take to use it.

## Appendix notes on what changed during modeling

- **Capacity and demand were entangled.** The original flow model used a share of all-port export inspections to set supply, and the model's shadow price had a **0.76 correlation** with exports. The revised model uses the trailing 52-week 75th percentile of lagged lock tonnage as reference supply. The reported correlation fell to **−0.08**. This improved the diagnostic for the capacity model. Its effect on freight forecast skill was still small.
- **Gauge and capacity assumptions matter.** Cairo uses the Ohio-at-Cairo gauge, with a 13 ft threshold set from pre-2010 observations. The earlier threshold referred to the Thebes gauge datum. At extremely low St. Louis stages, the model's shadow price can fall because of how the overflow penalty and light-loading costs are defined. Capacity reduction and minimum-cost shock are the clearer severity measures for the map.
- **The significance calculation changed.** An earlier version of the Diebold–Mariano comparison used Bartlett weights and understated its two-week variance. The dashboard uses the corrected variance and pairs observations within each drought fold when pooling errors. Use the current dashboard's p-values.
- **A stronger follow-up test.** Freeze physical network parameters before the evaluation period, test on newer weeks using a single water-forecast source, and compare the forecast to the contemporaneous forward quote on the same dates. For the cash-spread idea, verify the lead on publication timestamps and compare costs, liquidity and placebo markets before estimating net performance.

## Sources for the editor

- The numbers and named charts come from the team's **Mississippi grain barge freight forecast dashboard**, particularly **Forward curve & price bridge**, **Robustness & tradability** (tab 4), **Model leaderboard**, **Forecast vs actual**, **BSTS inclusion**, and the embedded README under **Code & how to recreate**. The dashboard's code download includes the weekly data panel and the scripts that generate the tables. [barge_freight_dashboard (1)(1).html](https://chatgpt.com/library?file_id=libfile_b21d815f396881918a4ab5b43a2731ad&account_id=personal)
- The research framing and S&P discussion come from the team's earlier **Design Trading Strategy** discussion. The slide order above is suggested. Match the sections to the corresponding slides in the current deck.


# Store Sales Time Series Forecasting

## The problem

A retail chain needs to know how much it will sell in the coming weeks — to stock inventory, plan staffing, and schedule promotions. Sales are not random: they follow weekly rhythms, holiday spikes, promotion effects, and even external factors like oil prices. This project asks: can we forecast daily sales from historical transactions plus store, holiday, and oil-price data, and which approach works better — a classical statistical model or gradient boosting?

## The data

Kaggle-style multi-source retail data covering 2013–2017:

- **train** — daily sales per store and product family (~28.5K rows in this sampled version)
- **test** — future periods to predict (same scale)
- **holidays_events** — 350 holiday/event records (type, locale, transferred flags)
- **transactions** — daily transaction counts per store (~83K rows)
- **stores** — 54 stores with city, state, type, and cluster
- **oil** — daily oil prices, 2013–2017 (1,218 days, some gaps)

## What I did

1. **EDA per dataset, then combined** — profiled all six files separately (shapes, missing values, distributions), then explored business questions: top-10 product families by sales, total sales per store, oil-price movement year over year, oil price vs sales, best sales year, sales by city, average monthly pattern, holiday effects (which holidays sell lowest/highest), and the daily sales trend.
2. **Merging & cleaning** — joined stores, oil, holidays, and transactions into one training table on date/store keys; converted all dates to datetime; filtered out transferred holidays; filled oil-price and transaction gaps with forward/backward interpolation.
3. **Feature engineering** — built what a forecaster actually needs: distance to nearest holiday, calendar features (day of week, weekend flags, seasonal parts), lag features (sales 1 and 7 days ago), and rolling means/standard deviations over 7- and 14-day windows; removed outliers; encoded categoricals (product family, city, state, store type, holiday type).
4. **Baseline: SARIMAX** — aggregated to daily level with exogenous variables (oil, holiday, promotions, weekday, transactions), trained up to September 2016 and validated after. Result: MAE ~46,412, RMSE ~68,500 — a reasonable baseline but too rigid for promotion/holiday jumps.
5. **Challenger: XGBoost** — log-transformed target, 15 engineered features, 5-fold time-series cross-validation (no shuffling, so the future never leaks into training). Result: average MAE **~50.28**, RMSE **~173.60** on the log scale — dramatically better, because tree splits capture promotion and holiday interactions SARIMAX can't.
6. **Final prediction** — rebuilt rolling/lag features for the test period, predicted with XGBoost, and wrote a `submission.csv` in the required `id,sales` format.

## Result

**XGBoost was chosen as the final model.** The lesson: for retail data driven by promotions, holidays, and calendar effects, well-engineered features plus gradient boosting beat a pure statistical time-series model.

## Conclusion

XGBoost is the final model: with lag, rolling, calendar, and holiday features plus 5-fold time-series CV, it averaged MAE ~50.28 / RMSE ~173.60 and clearly beat the SARIMAX baseline (MAE ~46,412 / RMSE ~68,500). The business payoff is practical — more accurate weekly forecasts mean better stock levels, staffing, and promotion timing. The core lesson: when sales are driven by promotions, holidays, and calendar effects, feature engineering plus gradient boosting wins over a pure statistical model.

## Files

- `Store-Sales Time Series Forcasting.ipynb` — full workflow (135 cells: EDA, merging, feature engineering, SARIMAX, XGBoost, submission)
- `Project Report.pdf` — written project report

## Tools

Python, pandas, statsmodels (SARIMAX), XGBoost, scikit-learn, Matplotlib/Seaborn

## Author

Emalta Nathanael Kereh — Information Systems, UMN (group coursework, June 2025)

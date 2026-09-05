# Store Sales Time Series Forecasting

Time series forecasting of retail store sales using multi-source Kaggle data (2013–2017), comparing a statistical baseline against gradient boosting.

- **Data:** Kaggle Favorita-style retail (train/test, holidays & events, oil prices, stores, transactions)
- **Features:** lag, rolling statistics, seasonal/calendar features, holiday distance, promotions, oil price, transactions
- **Models compared:** SARIMAX (with exogenous variables) vs XGBoost with time-series cross-validation (5 folds)
- **Evaluation:** MAE / RMSE on validation
  - SARIMAX: MAE ~46,412, RMSE ~68,500
  - XGBoost (log-target, 5-fold average): MAE ~50.28, RMSE ~173.60
- **Result:** XGBoost chosen as the final model (lower error, captures promotions/holiday effects better)

## Files

- `Store-Sales Time Series Forcasting.ipynb` — full workflow: EDA, merging, feature engineering, SARIMAX + XGBoost training and evaluation
- `Project Report.pdf` — written project report

## Tools

Python, pandas, statsmodels (SARIMAX), XGBoost, scikit-learn, Matplotlib

## Author

Emalta Nathanael Kereh — Information Systems, UMN (Kelompok 5 coursework)

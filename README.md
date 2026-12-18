# AI-Driven Demand Forecasting and Inventory Optimisation in Retail

Code accompanying the dissertation *A Study on AI-Driven Demand Forecasting and Inventory Optimisation in Retail Supply Chains: A Machine Learning Approach*. It benchmarks Linear Regression, Random Forest, XGBoost and an LSTM for one-day-ahead item-store demand forecasting, then simulates the inventory consequences of each model's errors.

## Data
Kaggle "Retail Sales Forecasting Data" (Svizor): https://www.kaggle.com/datasets/svizor/retail-sales-forecasting-data
Download and unzip the CSV files into the repository root (`sales.csv`, `discounts_history.csv`, `catalog.csv`, `stores.csv`, ...). The data is not redistributed here.

## Pipeline (run in order from the repository root)
| Script | Purpose |
|---|---|
| `src/00_profile_sales.py` | Profiles raw sales (missing values, duplicates, returns, store coverage); writes `sales.parquet` |
| `src/01_prepare.py` | Selects the top-50 regular-demand items per store (>=80% selling days), builds a complete daily panel, adds calendar, holiday, lag, rolling, price and promotion features |
| `src/02_eda.py` | Exploratory statistics and Figures 4.1-4.2 |
| `src/03_tree_models.py` | Rolling-origin randomised search and final test evaluation for Linear Regression, Random Forest and XGBoost; feature importance |
| `src/04_lstm.py` | Global LSTM with Optuna search, walk-forward validation and final test evaluation (`BEST='{...}'` env var reuses a completed search) |
| `src/05_evaluate_inventory.py` | Combined metrics, error by store/promotion, bias, inventory simulation, Figures 4.3-4.5 |
| `src/06_lr_coefficients.py` | Refits the Linear Regression on the training period and saves its coefficients to `lr_coefficients.csv` (Appendix A.10) |

## Evaluation design
- Test period (untouched): 2024-07-01 to 2024-09-26 (88 days x 200 series).
- Rolling-origin validation folds: Jan-Feb, Mar-Apr, May-Jun 2024 (expanding training window).
- Metrics: RMSE, MAE, MAPE (non-zero days), R-squared, plus WAPE and bias.
- Inventory simulation: daily order-up-to forecast + z*sigma (z = 1.645), sigma from each model's fold-3 out-of-sample errors, no carry-over (fresh goods).
- Random seed 42 throughout. LSTM training on CPU is not bit-for-bit deterministic.

## Headline test results
| Model | RMSE | MAE | MAPE % | R2 | WAPE % |
|---|---|---|---|---|---|
| Linear Regression | 27.63 | 14.15 | 43.69 | 0.979 | 17.40 |
| Random Forest | 25.22 | 12.91 | 41.90 | 0.982 | 15.88 |
| XGBoost | 27.54 | 13.56 | 42.65 | 0.979 | 16.68 |
| LSTM | 31.71 | 14.35 | 41.27 | 0.972 | 17.65 |

Full outputs are in `results/` and `figures/`.

## Known limitations
One retailer, 200 regular-demand series, one-day-ahead horizon, simulated (not observed) inventory, no weather or event data. See Chapter 5 of the dissertation.

# PRISM — Retail Business Intelligence & Demand Forecasting

PRISM is a local, CPU-only business intelligence workspace for retail transaction data. It turns invoice-line history into revenue KPIs, product and category intelligence, SQL-backed exploration, and a forward revenue forecast with an honest chronological evaluation.

The application is a basic-level analytics product: one dataset domain, transparent aggregations, a lightweight forecasting model, and no external services.

## Problem statement

Retail teams often have transaction exports but no fast way to connect three questions:

1. What is happening in the business right now?
2. Which products, categories and periods are driving the result?
3. What demand should we plan for over the next few weeks?

PRISM answers those questions from the same validated transaction history. Every figure, chart and download is calculated at runtime from the active dataset and the selected filters. There are no hardcoded KPI values.

## Main features

### Business Overview
- Revenue, units sold, average invoice, active products and market count.
- Revenue growth against the preceding 30-day window.
- Daily revenue with a seven-day rolling signal.
- Category revenue mix and product leaders.
- Recent transaction table.

### Data Explorer
- Row counts and quality-gate report.
- Column and data-type summary.
- Date, category and product filters shared across the workspace.
- Filtered preview with CSV export.
- Clear validation messages for missing columns, invalid dates and bad numeric fields.

### Sales Intelligence
- Monthly revenue and quantity trend.
- Category performance table with revenue share and average selling price.
- Product ranking by revenue, quantity and sell-through.
- Country and market breakdown from the source data.
- SQL aggregation results executed against an in-process SQLite warehouse built from the filtered data.

### Demand Forecast
- Scope selector for company total, product category or individual product.
- 7–60 day forecast horizon.
- Seasonal-naive baseline (same weekday, previous week) versus a gradient-boosted model.
- Chronological, one-step-ahead rolling holdout evaluation.
- MAE and RMSE in the displayed revenue unit.
- Forward forecast with uncertainty band derived from holdout residuals.
- Inventory-planning view with expected demand and a suggested stock buffer.
- Forecast CSV export.

### Business Reports
- Executive summary generated from the current filtered data and forecast.
- Downloadable PDF report with KPIs, category table and forecast assessment.
- Downloadable CSV extracts for the filtered transactions and forecast.

### Data source
- Bundled cleaned UCI Online Retail history.
- Optional user CSV upload with the same schema.
- The SQLite warehouse and model artifacts are local; no network access is required at runtime.

## Technology stack

| Layer | Technology |
|---|---|
| Interface | Streamlit 1.54.0 |
| Data | pandas 2.2.3, NumPy 1.26.4, PyArrow 17.0.0 |
| SQL | SQLite through Python's standard library |
| Modelling | scikit-learn 1.5.2 (`HistGradientBoostingRegressor`) |
| Charts | Plotly 5.24.1 |
| Reports | ReportLab 4.2.5, openpyxl 3.1.5 |
| Tests | pytest 9.0.3, Streamlit AppTest |
| Python | 3.11 or 3.12 (verified with 3.12.3) |

CPU-only. No GPU, API key, paid service or Node.js runtime is required.

## Dataset

| Item | Detail |
|---|---|
| Name | Online Retail |
| Source | UCI Machine Learning Repository, dataset 352 |
| URL | https://archive.ics.uci.edu/dataset/352/online+retail |
| DOI | 10.24432/C5BW33 |
| Licence | CC BY 4.0 |
| Original records | 541,909 invoice lines |
| Bundled cleaned records | 524,874 invoice lines |
| Period | 1 December 2010 – 9 December 2011 |
| Geography | United Kingdom online giftware retailer |
| Target | Daily revenue (GBP), derived from `Quantity × UnitPrice` |

### Cleaning performed by `data/download_data.py`
- Remove rows missing invoice number, stock code, description or invoice date.
- Coerce dates, quantities and unit prices to valid numeric types.
- Drop exact duplicates.
- Remove non-positive quantities and non-positive prices (cancellations, returns and adjustments).
- Strip whitespace from descriptions; preserve nullable customer identifiers.
- Derive line revenue and a product category from the description.

The bundled dataset is already cleaned. The Data Explorer therefore reports zero rows removed on the default bundle while the same validation path still rejects malformed uploads.

The cleaned table ships as `data/online_retail.parquet` (4.5 MB, Snappy compression) instead of the original 58 MB CSV. The file is column-for-column identical: the same 524,874 rows, the same ten columns, the same dtypes and the same values, verified by a regression test that reads both copies and compares the validated frames, the KPI dictionary, the daily demand series and a retrained model's holdout metrics. `read_default_dataset()` still falls back to a CSV named `online_retail.csv` if one is present, so an older download keeps working. PyArrow is already part of the pinned dependency set.

### Feature descriptions
- `InvoiceNo`, `StockCode`, `Description`, `Quantity`, `InvoiceDate`, `UnitPrice` are required.
- `CustomerID`, `Country` and `Category` are optional and are handled when absent.
- `Category` is **derived** from keywords in the product description by PRISM. It is not an original UCI field. The seven derived categories are General Merchandise, Kitchen & Dining, Home Decor, Bags & Accessories, Stationery & Craft, Seasonal & Gifts and Textiles.

### Known dataset limitations
- The data ends in December 2011 and covers one UK retailer, so it is not a general market index.
- Returns and cancellations are excluded from the revenue view.
- Roughly a quarter of rows have no customer identifier.
- There is no stock, promotion, competitor or weather information.
- Categories are keyword-derived approximations, not merchandising taxonomy.

## Architecture

```
app.py                  Streamlit pages, filters, session state, report actions
model.py                Feature construction, chronological evaluation, training, artifact I/O
utils.py                Validation, cleaning, KPI/SQL helpers, charts, CSS, PDF/CSV reports
data/online_retail.parquet  Bundled cleaned dataset (compressed, 4.5 MB)
data/download_data.py   Reproducible acquisition, cleaning and Parquet export
models/demand_model.pkl Trained forecaster, feature columns, history and residuals
models/model_metadata.json  Human-readable metrics and feature list
assets/fonts/           Bundled Manrope and Inter WOFF2 files with OFL licence
assets/screenshots/     Screenshots of the running application
test_app.py             Automated tests
```

The SQLite warehouse (`data/prism.db`) is generated from the filtered data and is intentionally git-ignored. The app rebuilds it when the data changes.

## Installation (Windows 11 PowerShell)

```powershell
cd PRISM
py -3.12 -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass   # only if activation is blocked
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If the bundled data or model is missing:

```powershell
python data/download_data.py
python model.py
```

## Run

```powershell
streamlit run app.py --server.port 8501
```

Open http://localhost:8501. To use a different port, change `--server.port`.

## Model methodology

- Target: daily company, category or product revenue, aggregated from the filtered transaction history.
- Features: lags at 1, 7, 14 and 28 days; 7/14/28-day rolling means; 7-day rolling standard deviation; day of week, day of month, month and weekend flag.
- Split: chronological. The final 69 active days (2 October – 9 December 2011) are the holdout; the preceding 277 days are used for fitting.
- Evaluation: one-step-ahead rolling evaluation across the holdout. For each evaluated day, only information available before that day is used.
- Baseline: seasonal naive, using the value from seven days earlier.
- Candidate: `HistGradientBoostingRegressor` with 240 iterations, learning rate 0.055 and 15 leaves.
- Selection: the method with the lower holdout error is saved. Both methods are reported, so the comparison is visible rather than implied.
- Uncertainty: residual standard deviation from the holdout, applied as a symmetric planning band. It describes historical error, not a guarantee.
- Reproducibility: fixed seed 42 and stateless calendar/lag features.

## Actual evaluation results

| Metric | Candidate model | Seasonal-naive baseline |
|---|---:|---:|
| MAE (GBP per day) | 7,012.869 | 7,223.058 |
| RMSE (GBP per day) | 10,721.382 | 11,790.453 |

- Holdout: 69 days, 2 October – 9 December 2011.
- Training history: 277 active days.
- Selected method: gradient-boosted model.
- RMSE improvement over the baseline: **9.07%**.
- These values are computed by `model.py` from actual holdout predictions and are also stored in `models/model_metadata.json`.

## Testing

From the PRISM folder:

```powershell
python -m pytest -q
```

The suite covers dataset loading, the Parquet bundle's record counts, dtypes and totals, schema rejection, cleaning, KPI calculations, aggregation, filters, forecast features, chronological evaluation, model serialisation, PDF/CSV generation and Streamlit page rendering with AppTest. The verified local run passed 32 tests with 0 failures and 0 skips.

## Screenshots

![PRISM Business Overview](assets/screenshots/business_overview.png)

![PRISM Demand Forecast](assets/screenshots/demand_forecast.png)

![PRISM forward forecast and planning band](assets/screenshots/demand_forecast_outlook.png)

## Known limitations

- The forecast is a univariate revenue model. It does not know about promotions, stock-outs, pricing changes or competitor activity.
- Long horizons compound error; the interface limits the horizon to 60 days and shows a planning band.
- Product-level forecasts are only available for segments with enough active history (at least 70 days); the app explains when a filter is too narrow.
- The dataset is historical and regional; it should not be used as a live demand plan without retraining on current data.
- Reporting is deliberately basic: PDF summaries are operational snapshots, not statutory financial statements.

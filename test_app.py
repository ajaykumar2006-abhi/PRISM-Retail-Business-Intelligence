"""Automated tests for PRISM data, forecasting, reporting and navigation."""
from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from model import (
    FEATURE_COLUMNS,
    daily_series,
    forecast_future,
    inventory_plan,
    load_artifact,
    save_artifact,
    train_forecast_model,
)
from utils import (
    DEFAULT_DATA_PATH,
    DEFAULT_MODEL_PATH,
    DataValidationError,
    build_pdf_report,
    build_sqlite,
    category_performance,
    csv_report,
    filter_sales,
    kpis,
    load_default_bundle,
    monthly_performance,
    read_default_dataset,
    product_performance,
    sql_query,
    validate_sales_data,
)


@pytest.fixture(scope="module")
def retail() -> pd.DataFrame:
    df, _ = load_default_bundle()
    return df


@pytest.fixture(scope="module")
def report(retail) -> dict:
    _, rep = load_default_bundle()
    return rep


def test_required_files_exist() -> None:
    assert DEFAULT_DATA_PATH.exists()
    assert DEFAULT_MODEL_PATH.exists()
    for name in ["app.py", "model.py", "utils.py", "requirements.txt", "README.md"]:
        assert (Path(__file__).parent / name).exists()


def test_default_dataset_is_loaded(retail) -> None:
    assert len(retail) > 500_000
    assert retail["Revenue"].gt(0).all()
    assert retail["InvoiceDate"].notna().all()
    assert set(["InvoiceNo", "StockCode", "Category", "Country"]).issubset(retail.columns)


def test_quality_report_reconciles(retail, report) -> None:
    assert report["valid_rows"] == len(retail)
    assert report["original_rows"] - report["removed_total"] == report["valid_rows"]
    assert report["date_min"] < report["date_max"]


def test_missing_required_columns_are_rejected(retail) -> None:
    with pytest.raises(DataValidationError, match="Missing required columns"):
        validate_sales_data(retail.drop(columns=["UnitPrice"]).head(50))


def test_empty_dataset_is_rejected() -> None:
    with pytest.raises(DataValidationError, match="empty"):
        validate_sales_data(pd.DataFrame())


def test_duplicates_are_removed(retail) -> None:
    raw = pd.concat([retail.head(30), retail.head(3)], ignore_index=True)
    clean, rep = validate_sales_data(raw)
    assert rep["removed_duplicates"] == 3
    assert len(clean) == 30


def test_invalid_quantities_and_prices_are_removed(retail) -> None:
    raw = retail.head(20).copy()
    raw.loc[0, "Quantity"] = -5
    raw.loc[1, "UnitPrice"] = 0
    clean, rep = validate_sales_data(raw)
    assert rep["valid_rows"] == 18
    assert (clean["Quantity"] > 0).all()
    assert (clean["UnitPrice"] > 0).all()


def test_invalid_dates_are_removed(retail) -> None:
    raw = retail.head(15).copy()
    raw.loc[0, "InvoiceDate"] = "not a date"
    clean, rep = validate_sales_data(raw)
    assert len(clean) == 14
    assert rep["removed_invalid_numeric"] >= 1


def test_missing_optional_columns_are_supported(retail) -> None:
    raw = retail[["InvoiceNo", "StockCode", "Description", "Quantity", "InvoiceDate", "UnitPrice"]].head(60)
    clean, rep = validate_sales_data(raw)
    assert rep["derived_category"] is True
    assert clean["Category"].notna().all()
    assert clean["Country"].eq("Not supplied").all()
    assert clean["CustomerID"].isna().all()


def test_kpi_calculations_are_real(retail) -> None:
    sample = retail.head(500)
    metrics = kpis(sample)
    assert metrics["revenue"] == pytest.approx(float(sample["Revenue"].sum()))
    assert metrics["units"] == int(sample["Quantity"].sum())
    assert metrics["invoices"] == int(sample["InvoiceNo"].nunique())
    assert metrics["products"] == int(sample["StockCode"].nunique())


def test_monthly_and_category_aggregation(retail) -> None:
    sample = retail.head(8000)
    monthly = monthly_performance(sample)
    categories = category_performance(sample)
    assert monthly["Revenue"].sum() == pytest.approx(sample["Revenue"].sum(), rel=1e-9)
    assert categories["Revenue"].sum() == pytest.approx(sample["Revenue"].sum(), rel=1e-9)
    assert monthly["month"].is_monotonic_increasing


def test_product_performance_ranks_revenue(retail) -> None:
    products = product_performance(retail, limit=12)
    assert len(products) == 12
    assert products["Revenue"].is_monotonic_decreasing
    assert products["Description"].notna().all()
    assert (products["Revenue"] > 0).all()


def test_interactive_filters_apply(retail) -> None:
    start = retail["InvoiceDate"].min().date()
    end = retail["InvoiceDate"].max().date()
    category = retail["Category"].mode().iloc[0]
    filtered = filter_sales(retail, start, end, categories=[category])
    assert not filtered.empty
    assert filtered["Category"].eq(category).all()


def test_sqlite_aggregation(tmp_path) -> None:
    df = read_default_dataset().head(5000)
    clean, _ = validate_sales_data(df)
    db = tmp_path / "retail.db"
    build_sqlite(clean, db)
    result = sql_query(
        "SELECT Category, ROUND(SUM(Revenue),2) AS Revenue FROM sales GROUP BY Category ORDER BY Revenue DESC",
        db,
    )
    assert not result.empty
    assert result["Revenue"].sum() == pytest.approx(clean["Revenue"].sum(), rel=1e-6)
    with sqlite3.connect(db) as connection:
        count = connection.execute("SELECT COUNT(*) FROM sales").fetchone()[0]
    assert count == len(clean)


def test_gap_free_daily_series(retail) -> None:
    series = daily_series(retail.head(20_000))
    assert series.index.is_monotonic_increasing
    assert not series.index.duplicated().any()
    assert len(series) == (series.index.max() - series.index.min()).days + 1
    assert (series >= 0).all()


def _training_series() -> pd.Series:
    rng = np.random.default_rng(42)
    idx = pd.date_range("2023-01-01", periods=180, freq="D")
    weekly = 900 + 150 * np.sin(np.arange(180) * 2 * np.pi / 7)
    trend = np.linspace(0, 180, 180)
    noise = rng.normal(0, 35, 180)
    return pd.Series(np.clip(weekly + trend + noise, 20, None), index=idx, name="units")


def test_forecast_training_produces_finite_metrics() -> None:
    artifact = train_forecast_model(_training_series())
    metrics = artifact["metrics"]
    for key in ["model_mae", "model_rmse", "baseline_mae", "baseline_rmse"]:
        assert np.isfinite(metrics[key])
        assert metrics[key] >= 0
    assert metrics["test_days"] >= 14
    assert artifact["feature_columns"] == FEATURE_COLUMNS


def test_chronological_holdout_is_in_the_past() -> None:
    artifact = train_forecast_model(_training_series())
    metrics = artifact["metrics"]
    assert pd.Timestamp(metrics["test_start"]) <= pd.Timestamp(metrics["test_end"])
    assert pd.Timestamp(artifact["trained_through"]) >= pd.Timestamp(metrics["test_end"])


def test_forecast_horizon_and_intervals() -> None:
    artifact = train_forecast_model(_training_series())
    forecast = forecast_future(artifact, horizon=21)
    assert len(forecast) == 21
    assert (forecast["forecast"] >= 0).all()
    assert (forecast["lower"] <= forecast["forecast"]).all()
    assert (forecast["forecast"] <= forecast["upper"]).all()
    assert forecast["date"].is_monotonic_increasing


def test_inventory_plan_is_calculated() -> None:
    artifact = train_forecast_model(_training_series())
    forecast = forecast_future(artifact, horizon=30)
    plan = inventory_plan(forecast, artifact["residual_std"], lead_time_days=14, service_level=0.95, current_stock=250)
    assert plan["safety_stock"] > 0
    assert plan["reorder_point"] > plan["safety_stock"]
    assert plan["order_quantity"] == pytest.approx(max(0.0, plan["reorder_point"] - 250))
    assert plan["horizon_total"] == pytest.approx(float(forecast["forecast"].sum()))


def test_model_artifact_round_trip(tmp_path) -> None:
    artifact = train_forecast_model(_training_series())
    path = tmp_path / "model.pkl"
    save_artifact(artifact, path)
    loaded = load_artifact(path)
    assert loaded["metrics"] == artifact["metrics"]
    forecast = forecast_future(loaded, horizon=5)
    assert len(forecast) == 5


def test_bundled_model_artifact_is_genuine() -> None:
    artifact = load_artifact()
    assert len(artifact["history"]) > 300
    assert artifact["metrics"]["test_days"] >= 14
    assert artifact["metrics"]["model_rmse"] > 0


def test_pdf_report_generation(retail) -> None:
    sample = retail.head(25_000)
    pdf = build_pdf_report(
        sample,
        kpis(sample),
        product_performance(sample, 10),
        monthly_performance(sample),
        sample["InvoiceDate"].min().date(),
        sample["InvoiceDate"].max().date(),
    )
    assert pdf.startswith(b"%PDF")
    assert len(pdf) > 3_000


def test_csv_report_generation(retail) -> None:
    payload = csv_report(retail.head(50))
    assert payload.startswith(b"\xef\xbb\xbfInvoiceNo")
    assert payload.decode("utf-8-sig").count("\n") == 51


def test_too_short_history_is_rejected() -> None:
    short = pd.Series(np.arange(20, dtype=float), index=pd.date_range("2024-01-01", periods=20))
    with pytest.raises(DataValidationError, match="at least"):
        train_forecast_model(short)


def _app() -> AppTest:
    at = AppTest.from_file("app.py", default_timeout=120)
    at.run()
    return at


def test_streamlit_home_renders() -> None:
    at = _app()
    assert not at.exception
    assert len(at.sidebar.radio) == 1
    assert at.sidebar.radio[0].options == [
        "Business Overview",
        "Data Explorer",
        "Sales Intelligence",
        "Demand Forecast",
        "Business Reports",
    ]


@pytest.mark.parametrize("page", ["Data Explorer", "Sales Intelligence", "Demand Forecast"])
def test_streamlit_analysis_pages_render(page: str) -> None:
    at = _app()
    at.sidebar.radio[0].set_value(page).run()
    assert not at.exception, [str(e.value) for e in at.exception]


def test_report_page_generates_pdf_from_interface() -> None:
    at = _app()
    at.sidebar.radio[0].set_value("Business Reports").run()
    labels = [button.label for button in at.button]
    assert "Generate PDF report" in labels
    button = at.button[labels.index("Generate PDF report")]
    button.click().run()
    assert not at.exception, [str(e.value) for e in at.exception]
    assert at.session_state["prism_pdf"].startswith(b"%PDF")


# ------------------------- bundled Parquet conversion ------------------------
def test_bundled_parquet_preserves_every_record() -> None:
    df = read_default_dataset()
    assert len(df) == 524_874
    assert list(df.columns) == [
        "InvoiceNo",
        "StockCode",
        "Description",
        "Quantity",
        "InvoiceDate",
        "UnitPrice",
        "CustomerID",
        "Country",
        "Revenue",
        "Category",
    ]
    assert str(df["Quantity"].dtype) == "int64"
    assert str(df["UnitPrice"].dtype) == "float64"
    assert str(df["CustomerID"].dtype) == "float64"
    assert df["Revenue"].sum() == pytest.approx(10_642_110.80, rel=1e-9)
    assert df["InvoiceDate"].min() == "2010-12-01 08:26:00"
    assert df["InvoiceDate"].max() == "2011-12-09 12:50:00"


def test_parquet_bundle_matches_documented_analytics() -> None:
    df, report = load_default_bundle()
    summary = kpis(df)
    assert summary["revenue"] == pytest.approx(10_642_110.80, rel=1e-9)
    assert summary["invoices"] == 19_960
    assert summary["products"] == 3_921
    assert summary["customers"] == 4_338
    assert summary["countries"] == 38
    assert report["valid_rows"] == len(df)
    assert report["removed_total"] == 0


def test_parquet_demand_series_is_unchanged() -> None:
    df, _ = load_default_bundle()
    series = daily_series(df)
    assert len(series) == 374
    assert series.index[0] == pd.Timestamp("2010-12-01")
    assert series.index[-1] == pd.Timestamp("2011-12-09")
    assert float(series.sum()) == pytest.approx(df["Quantity"].sum(), rel=1e-12)

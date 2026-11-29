"""Demand modelling and forecasting for PRISM.

The forecasting workflow uses a chronological holdout. Features for each day use
only completed prior days. A seasonal-naive baseline is compared with a
lightweight gradient-boosted model, and the better holdout method is used for the
forward forecast. Preprocessing is deliberately stateless (calendar and lag
features), so training and inference share the same transformation.
"""
from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

from utils import DEFAULT_MODEL_PATH, METADATA_PATH, DataValidationError

SEED = 42
FEATURE_COLUMNS = [
    "lag_1",
    "lag_7",
    "lag_14",
    "lag_28",
    "rolling_7_mean",
    "rolling_14_mean",
    "rolling_28_mean",
    "rolling_7_std",
    "day_of_week",
    "day_of_month",
    "month",
    "is_weekend",
]


def daily_series(df: pd.DataFrame) -> pd.Series:
    """Build a gap-free daily demand series indexed by calendar date."""
    if df.empty:
        raise DataValidationError("The current filters contain no transactions.")
    grouped = df.groupby(df["InvoiceDate"].dt.normalize())["Quantity"].sum().astype(float)
    grouped = grouped.sort_index()
    full_index = pd.date_range(grouped.index.min(), grouped.index.max(), freq="D")
    return grouped.reindex(full_index, fill_value=0.0).rename("units")


def _make_features(series: pd.Series) -> pd.DataFrame:
    frame = pd.DataFrame({"units": series.astype(float)})
    for lag in (1, 7, 14, 28):
        frame[f"lag_{lag}"] = frame["units"].shift(lag)
    shifted = frame["units"].shift(1)
    frame["rolling_7_mean"] = shifted.rolling(7).mean()
    frame["rolling_14_mean"] = shifted.rolling(14).mean()
    frame["rolling_28_mean"] = shifted.rolling(28).mean()
    frame["rolling_7_std"] = shifted.rolling(7).std()
    frame["day_of_week"] = frame.index.dayofweek
    frame["day_of_month"] = frame.index.day
    frame["month"] = frame.index.month
    frame["is_weekend"] = (frame.index.dayofweek >= 5).astype(int)
    return frame


def _future_features(history: np.ndarray, date: pd.Timestamp) -> dict[str, float]:
    h = np.asarray(history, dtype=float)
    if len(h) < 28:
        raise DataValidationError("At least 28 days of history are required to create forecast features.")
    return {
        "lag_1": float(h[-1]),
        "lag_7": float(h[-7]),
        "lag_14": float(h[-14]),
        "lag_28": float(h[-28]),
        "rolling_7_mean": float(h[-7:].mean()),
        "rolling_14_mean": float(h[-14:].mean()),
        "rolling_28_mean": float(h[-28:].mean()),
        "rolling_7_std": float(h[-7:].std(ddof=1)) if np.isfinite(h[-7:].std(ddof=1)) else 0.0,
        "day_of_week": int(date.dayofweek),
        "day_of_month": int(date.day),
        "month": int(date.month),
        "is_weekend": int(date.dayofweek >= 5),
    }


def train_forecast_model(
    series: pd.Series,
    scope_label: str = "Company total",
    min_history_days: int = 70,
) -> dict[str, Any]:
    """Train, evaluate chronologically and package a reusable forecast artifact."""
    series = series.astype(float).sort_index()
    if len(series) < min_history_days:
        raise DataValidationError(
            f"Only {len(series)} days of history are available. Select a wider date range "
            f"(at least {min_history_days} days) or a less restrictive product/category filter."
        )

    features = _make_features(series).dropna()
    if len(features) < 45:
        raise DataValidationError("Not enough complete feature rows are available for training.")

    n_test = max(14, int(len(features) * 0.20))
    split_position = len(features) - n_test
    train_x = features.iloc[:split_position][FEATURE_COLUMNS]
    train_y = features.iloc[:split_position]["units"]
    test_x = features.iloc[split_position:][FEATURE_COLUMNS]
    test_y = features.iloc[split_position:]["units"]

    if len(train_x) < 35:
        raise DataValidationError("The selected segment has too few active days to train a forecast.")

    model = HistGradientBoostingRegressor(
        max_iter=240,
        learning_rate=0.055,
        max_leaf_nodes=15,
        l2_regularization=0.6,
        min_samples_leaf=8,
        random_state=SEED,
    )
    model.fit(train_x, train_y)
    model_pred = np.clip(model.predict(test_x), 0, None)
    naive_pred = series.shift(7).reindex(test_x.index).fillna(0).to_numpy()

    model_mae = float(mean_absolute_error(test_y, model_pred))
    model_rmse = float(np.sqrt(mean_squared_error(test_y, model_pred)))
    naive_mae = float(mean_absolute_error(test_y, naive_pred))
    naive_rmse = float(np.sqrt(mean_squared_error(test_y, naive_pred)))

    selected = "Gradient-boosted model" if model_rmse <= naive_rmse else "Seasonal naive (7-day)"
    selected_pred = model_pred if selected.startswith("Gradient") else naive_pred
    residual_std = float(np.std(test_y.to_numpy() - selected_pred, ddof=1))
    if not np.isfinite(residual_std) or residual_std <= 0:
        residual_std = float(max(series.std(ddof=1), 1.0))

    final_model = HistGradientBoostingRegressor(
        max_iter=240,
        learning_rate=0.055,
        max_leaf_nodes=15,
        l2_regularization=0.6,
        min_samples_leaf=8,
        random_state=SEED,
    )
    final_model.fit(features[FEATURE_COLUMNS], features["units"])

    metrics = {
        "model_mae": round(model_mae, 3),
        "model_rmse": round(model_rmse, 3),
        "baseline_mae": round(naive_mae, 3),
        "baseline_rmse": round(naive_rmse, 3),
        "test_start": test_x.index.min().strftime("%Y-%m-%d"),
        "test_end": test_x.index.max().strftime("%Y-%m-%d"),
        "test_days": int(len(test_x)),
        "train_days": int(len(train_x)),
        "selected_method": selected,
        "improvement_pct": round((naive_rmse - model_rmse) / naive_rmse * 100, 2) if naive_rmse else 0.0,
    }
    artifact = {
        "model": final_model,
        "metrics": metrics,
        "feature_columns": FEATURE_COLUMNS,
        "history": series.to_numpy(dtype=float),
        "last_date": pd.Timestamp(series.index[-1]),
        "residual_std": residual_std,
        "scope_label": scope_label,
        "trained_through": pd.Timestamp(series.index[-1]).strftime("%Y-%m-%d"),
        "seed": SEED,
    }
    return artifact


def forecast_future(artifact: dict[str, Any], horizon: int = 30, service_z: float = 1.645) -> pd.DataFrame:
    """Recursive future forecast using only the artifact's stored history."""
    if horizon < 1 or horizon > 180:
        raise DataValidationError("Forecast horizon must be between 1 and 180 days.")
    values = list(np.asarray(artifact["history"], dtype=float))
    last_date = pd.Timestamp(artifact["last_date"])
    rows: list[dict] = []
    seasonal = artifact["metrics"]["selected_method"].startswith("Seasonal")
    for step in range(1, horizon + 1):
        future_date = last_date + pd.Timedelta(days=step)
        if seasonal:
            prediction = float(values[-7]) if len(values) >= 7 else float(np.mean(values[-7:]))
        else:
            x = pd.DataFrame([_future_features(np.asarray(values), future_date)])[artifact["feature_columns"]]
            prediction = max(0.0, float(artifact["model"].predict(x)[0]))
        values.append(prediction)
        band = service_z * float(artifact["residual_std"]) * np.sqrt(step)
        rows.append(
            {
                "date": future_date,
                "forecast": prediction,
                "lower": max(0.0, prediction - band),
                "upper": prediction + band,
            }
        )
    return pd.DataFrame(rows)


def inventory_plan(
    forecast: pd.DataFrame,
    residual_std: float,
    lead_time_days: int,
    service_level: float,
    current_stock: float,
) -> dict[str, float]:
    """Translate forecast and empirical error into a transparent reorder plan."""
    z_lookup = {0.90: 1.282, 0.95: 1.645, 0.99: 2.326}
    z_value = z_lookup.get(round(service_level, 2), 1.645)
    mean_daily = float(forecast["forecast"].mean())
    horizon_total = float(forecast["forecast"].sum())
    safety_stock = z_value * float(residual_std) * np.sqrt(max(1, lead_time_days))
    reorder_point = mean_daily * lead_time_days + safety_stock
    order_quantity = max(0.0, reorder_point - float(current_stock))
    coverage_days = float(current_stock / mean_daily) if mean_daily > 0 else 0.0
    return {
        "mean_daily": mean_daily,
        "horizon_total": horizon_total,
        "safety_stock": float(safety_stock),
        "reorder_point": float(reorder_point),
        "order_quantity": float(order_quantity),
        "coverage_days": coverage_days,
        "z_value": z_value,
    }


def save_artifact(artifact: dict[str, Any], path: Path | str = DEFAULT_MODEL_PATH) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as fh:
        pickle.dump(artifact, fh, protocol=pickle.HIGHEST_PROTOCOL)
    return path


def load_artifact(path: Path | str = DEFAULT_MODEL_PATH) -> dict[str, Any]:
    path = Path(path)
    if not path.exists():
        raise DataValidationError("The bundled demand model is missing. Train a model in the interface.")
    try:
        with path.open("rb") as fh:
            artifact = pickle.load(fh)
    except Exception as exc:
        raise DataValidationError("The demand model artifact could not be loaded.") from exc
    required = {"model", "metrics", "feature_columns", "history", "last_date", "residual_std"}
    if not required.issubset(artifact):
        raise DataValidationError("The demand model artifact is incomplete.")
    return artifact


def save_metadata(artifact: dict[str, Any], path: Path | str = METADATA_PATH) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = {
        "scope_label": artifact["scope_label"],
        "trained_through": artifact["trained_through"],
        "history_days": int(len(artifact["history"])),
        "metrics": artifact["metrics"],
        "residual_std": round(float(artifact["residual_std"]), 4),
        "seed": SEED,
        "features": FEATURE_COLUMNS,
        "algorithm": "HistGradientBoostingRegressor",
        "validation": "chronological holdout, one-step-ahead rolling evaluation",
    }
    path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return path


def train_from_file(data_path: Path | str, output_path: Path | str = DEFAULT_MODEL_PATH) -> dict[str, Any]:
    """Train from the bundled dataset, accepting either the Parquet or CSV copy."""
    path = Path(data_path)
    if path.suffix.lower() == ".parquet":
        df = pd.read_parquet(path, engine="pyarrow")
    else:
        df = pd.read_csv(path, dtype={"InvoiceNo": str, "StockCode": str})
    required = {"InvoiceDate", "Quantity"}
    if not required.issubset(df.columns):
        raise DataValidationError("The training file must contain InvoiceDate and Quantity.")
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], errors="coerce")
    df = df.dropna(subset=["InvoiceDate"])
    series = daily_series(df)
    artifact = train_forecast_model(series)
    save_artifact(artifact, output_path)
    save_metadata(artifact)
    return artifact


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Train the PRISM demand forecasting artifact.")
    parser.add_argument("--data", default=str(Path(__file__).parent / "data" / "online_retail.parquet"))
    args = parser.parse_args()
    result = train_from_file(args.data)
    print(json.dumps(result["metrics"], indent=2))

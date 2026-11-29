"""Reproducible acquisition of the UCI Online Retail dataset.

Source: Chen, D. (2015). Online Retail [Dataset]. UCI Machine Learning Repository.
DOI: 10.24432/C5BW33. License: CC BY 4.0.
Run from the PRISM project folder: python data/download_data.py
"""
from __future__ import annotations

import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from utils import assign_category  # noqa: E402

URL = "https://archive.ics.uci.edu/static/public/352/online+retail.zip"
DESTINATION = PROJECT / "data" / "online_retail.parquet"


def download() -> None:
    headers = {"User-Agent": "Mozilla/5.0 (PRISM dataset acquisition script)"}
    with tempfile.TemporaryDirectory() as tmp:
        archive = Path(tmp) / "online_retail.zip"
        print("Downloading UCI Online Retail...")
        req = urllib.request.Request(URL, headers=headers)
        with urllib.request.urlopen(req, timeout=120) as response, archive.open("wb") as target:
            target.write(response.read())
        with zipfile.ZipFile(archive) as zip_ref:
            zip_ref.extractall(tmp)
        source = Path(tmp) / "Online Retail.xlsx"
        if not source.exists():
            raise RuntimeError("The expected Online Retail.xlsx file was not present in the archive.")
        df = pd.read_excel(source)

    df.columns = [str(c).strip() for c in df.columns]
    df = df.dropna(subset=["InvoiceNo", "StockCode", "Description", "InvoiceDate"])
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], errors="coerce")
    df["Quantity"] = pd.to_numeric(df["Quantity"], errors="coerce")
    df["UnitPrice"] = pd.to_numeric(df["UnitPrice"], errors="coerce")
    df = df.dropna(subset=["InvoiceDate", "Quantity", "UnitPrice"])
    df = df.drop_duplicates()
    df = df[(df.Quantity > 0) & (df.UnitPrice > 0)]
    df["InvoiceNo"] = df["InvoiceNo"].astype(str)
    df["StockCode"] = df["StockCode"].astype(str)
    df["Description"] = df["Description"].astype(str).str.strip()
    df["CustomerID"] = df["CustomerID"].astype("Int64")
    df["Revenue"] = (df.Quantity * df.UnitPrice).round(2)
    df["Category"] = df["Description"].map(assign_category)
    df = df.sort_values("InvoiceDate").reset_index(drop=True)
    DESTINATION.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(DESTINATION, index=False, engine="pyarrow", compression="snappy")
    print(f"Wrote {len(df):,} transactions to {DESTINATION}")


if __name__ == "__main__":
    download()

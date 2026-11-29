"""Shared data, presentation and reporting utilities for PRISM."""
from __future__ import annotations

import base64
import functools
import io
import re
import sqlite3
from datetime import date, datetime
from pathlib import Path
from typing import Iterable
from xml.sax.saxutils import escape

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
ASSETS_DIR = ROOT / "assets"
DEFAULT_DATA_PATH = DATA_DIR / "online_retail.parquet"
LEGACY_DATA_PATH = DATA_DIR / "online_retail.csv"
DEFAULT_MODEL_PATH = MODELS_DIR / "demand_model.pkl"
METADATA_PATH = MODELS_DIR / "model_metadata.json"
SQLITE_PATH = DATA_DIR / "prism.db"

PRIMARY = "#142B4A"
ACCENT = "#2563EB"
TEAL = "#0D9488"
IVORY = "#F8FAFC"
INK = "#162033"
MUTED = "#64748B"
BORDER = "#E2E8F0"
PALETTE = ["#2563EB", "#0D9488", "#142B4A", "#60A5FA", "#14B8A6", "#94A3B8", "#1D4ED8"]

REQUIRED_COLUMNS = [
    "InvoiceNo",
    "StockCode",
    "Description",
    "Quantity",
    "InvoiceDate",
    "UnitPrice",
]
OPTIONAL_COLUMNS = ["CustomerID", "Country", "Category"]

CATEGORY_RULES = [
    ("Kitchen & Dining", r"BOWL|MUG|CUP|PLATE|TEAPOT|JUG|CUTLERY|SPOON|FORK|KNIFE|KITCHEN|BAKING|CAKE|TEA |COFFEE|JAR|BOTTLE|GLASS|TRAY|PANTRY|APRON|NAPKIN"),
    ("Bags & Accessories", r"BAG|PURSE|WALLET|SCARF|UMBRELLA|BELT|GLOVE|HAT|HAIR|JEWEL|NECKLACE|BRACELET|EARRING|BROOCH|KEYRING|KEY FOB"),
    ("Seasonal & Gifts", r"CHRISTMAS|XMAS|EASTER|HALLOWEEN|VALENTINE|BIRTHDAY|GIFT|ADVENT|SANTA|PARTY"),
    ("Stationery & Craft", r"CARD|PAPER|PEN |PENCIL|NOTEBOOK|JOURNAL|STICKER|WRAP|RIBBON|CRAFT|SEWING|BUTTON|CHALK|STAMP|ENVELOPE"),
    ("Textiles", r"TOWEL|BLANKET|THROW|CUSHION|FABRIC|TEXTILE|BED|PILLOW|RUNNER|TABLECLOTH|CURTAIN"),
    ("Home Decor", r"LIGHT|LAMP|CANDLE|HOLDER|FRAME|CLOCK|MIRROR|COVER|ORNAMENT|SIGN|DOOR|WALL|HOOK|VASE|FLOWER|PLANT|POT|TINS|BOX|BASKET"),
]


class DataValidationError(ValueError):
    """A user-facing dataset validation error."""


def _norm(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


CANONICAL_LOOKUP = {_norm(c): c for c in REQUIRED_COLUMNS + OPTIONAL_COLUMNS}


def assign_category(description: object) -> str:
    text = str(description).upper()
    for name, pattern in CATEGORY_RULES:
        if re.search(pattern, text):
            return name
    return "General Merchandise"


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize common column-name variations without guessing semantics."""
    out = df.copy()
    out.columns = [str(c).strip() for c in out.columns]
    rename = {}
    for col in out.columns:
        canonical = CANONICAL_LOOKUP.get(_norm(col))
        if canonical and canonical not in rename.values():
            rename[col] = canonical
    return out.rename(columns=rename)


def validate_sales_data(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Validate, clean and enrich a retail transaction table.

    Invalid records are removed rather than silently repaired. The report records
    how many rows were affected so the interface can explain every transformation.
    """
    if raw is None or len(raw) == 0:
        raise DataValidationError("The dataset is empty. Upload a CSV with at least 20 transactions.")
    if len(raw) > 1_000_000:
        raise DataValidationError("The dataset exceeds the 1,000,000-row safety limit.")

    df = normalize_columns(raw)
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise DataValidationError(
            "Missing required columns: " + ", ".join(missing) + ". "
            "Expected InvoiceNo, StockCode, Description, Quantity, InvoiceDate and UnitPrice."
        )

    original_rows = len(df)
    df = df.dropna(subset=REQUIRED_COLUMNS)
    missing_removed = original_rows - len(df)

    before_dupes = len(df)
    df = df.drop_duplicates()
    duplicates_removed = before_dupes - len(df)

    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], errors="coerce")
    df["Quantity"] = pd.to_numeric(df["Quantity"], errors="coerce")
    df["UnitPrice"] = pd.to_numeric(df["UnitPrice"], errors="coerce")
    df["CustomerID"] = pd.to_numeric(df.get("CustomerID"), errors="coerce")

    before_numeric = len(df)
    df = df.dropna(subset=["InvoiceDate", "Quantity", "UnitPrice"])
    numeric_removed = before_numeric - len(df)

    before_invalid = len(df)
    positive_value = ((df["Quantity"] * df["UnitPrice"]).round(2) > 0)
    df = df[
        (df["Quantity"] > 0)
        & (df["UnitPrice"] > 0)
        & (df["UnitPrice"] < 100_000)
        & (df["Quantity"] <= 100_000)
        & positive_value
    ]
    invalid_removed = before_invalid - len(df)

    df["InvoiceNo"] = df["InvoiceNo"].astype(str).str.strip()
    df["StockCode"] = df["StockCode"].astype(str).str.strip()
    df["Description"] = df["Description"].astype(str).str.strip()
    df = df[(df["InvoiceNo"] != "") & (df["StockCode"] != "") & (df["Description"] != "")]

    if df.empty:
        raise DataValidationError("No valid transactions remain after cleaning. Check dates, quantities and prices.")

    df["Revenue"] = (df["Quantity"] * df["UnitPrice"]).round(2)
    if "Category" not in df.columns:
        df["Category"] = df["Description"].map(assign_category)
    else:
        df["Category"] = df["Category"].fillna("").astype(str).str.strip()
        blank = df["Category"].isin(["", "nan", "None"])
        df.loc[blank, "Category"] = df.loc[blank, "Description"].map(assign_category)
    if "Country" not in df.columns:
        df["Country"] = "Not supplied"
    else:
        df["Country"] = df["Country"].fillna("Not supplied").astype(str)

    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
    df.loc[:, "date"] = df["InvoiceDate"].dt.normalize()
    df.loc[:, "year"] = df["InvoiceDate"].dt.year
    df.loc[:, "month"] = df["InvoiceDate"].dt.to_period("M").astype(str)
    df.loc[:, "month_label"] = df["InvoiceDate"].dt.strftime("%b %Y")
    df.loc[:, "month_name"] = df["InvoiceDate"].dt.strftime("%b")
    df.loc[:, "weekday"] = df["InvoiceDate"].dt.day_name()
    df.loc[:, "hour"] = df["InvoiceDate"].dt.hour
    df = df.sort_values("InvoiceDate").reset_index(drop=True)

    report = {
        "original_rows": original_rows,
        "valid_rows": int(len(df)),
        "removed_missing": int(missing_removed),
        "removed_duplicates": int(duplicates_removed),
        "removed_invalid_numeric": int(numeric_removed),
        "removed_invalid_business": int(invalid_removed),
        "removed_total": int(original_rows - len(df)),
        "date_min": df["InvoiceDate"].min(),
        "date_max": df["InvoiceDate"].max(),
        "revenue": float(df["Revenue"].sum()),
        "categories": int(df["Category"].nunique()),
        "products": int(df["StockCode"].nunique()),
        "invoices": int(df["InvoiceNo"].nunique()),
        "derived_category": "Category" not in raw.columns,
    }
    return df, report


def read_uploaded_csv(uploaded) -> pd.DataFrame:
    """Read an uploaded CSV with a safe size limit and useful format errors."""
    if uploaded is None:
        raise DataValidationError("No file was supplied.")
    if hasattr(uploaded, "size") and uploaded.size > 60 * 1024 * 1024:
        raise DataValidationError("The upload is larger than 60 MB. Use a smaller CSV file.")
    try:
        raw = pd.read_csv(uploaded, encoding="utf-8-sig")
    except UnicodeDecodeError:
        try:
            if hasattr(uploaded, "seek"):
                uploaded.seek(0)
            raw = pd.read_csv(uploaded, encoding="latin-1")
        except Exception as exc:
            raise DataValidationError("The file could not be decoded as CSV.") from exc
    except pd.errors.EmptyDataError as exc:
        raise DataValidationError("The uploaded CSV is empty.") from exc
    except Exception as exc:
        raise DataValidationError("The file could not be read as a CSV table.") from exc
    return raw


def load_sales_file(uploaded) -> pd.DataFrame:
    """Read a CSV upload and return its validated, enriched transaction table."""
    raw = read_uploaded_csv(uploaded)
    clean, _report = validate_sales_data(raw)
    return clean


def read_default_dataset() -> pd.DataFrame:
    """Read the bundled transactions, preferring the compressed Parquet copy.

    The Parquet file is column-for-column identical to the original CSV extract and
    about twelve times smaller. The CSV path is kept as a fallback for a dataset
    rebuilt by an older copy of ``data/download_data.py``.
    """
    if DEFAULT_DATA_PATH.exists():
        return pd.read_parquet(DEFAULT_DATA_PATH, engine="pyarrow")
    if LEGACY_DATA_PATH.exists():
        return pd.read_csv(LEGACY_DATA_PATH, dtype={"InvoiceNo": str, "StockCode": str})
    raise DataValidationError(
        "The bundled retail dataset is missing. Run data/download_data.py or upload a CSV."
    )


@st.cache_data(show_spinner=False)
def load_default_bundle() -> tuple[pd.DataFrame, dict]:
    df = read_default_dataset()
    clean, report = validate_sales_data(df)
    return clean, report


@st.cache_data(show_spinner=False)
def load_default_sales() -> pd.DataFrame:
    clean, _ = load_default_bundle()
    return clean


def filter_sales(
    df: pd.DataFrame,
    start: date | datetime | pd.Timestamp,
    end: date | datetime | pd.Timestamp,
    categories: Iterable[str] | None = None,
    products: Iterable[str] | None = None,
) -> pd.DataFrame:
    start_ts = pd.Timestamp(start)
    end_ts = pd.Timestamp(end) + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)
    out = df[(df["InvoiceDate"] >= start_ts) & (df["InvoiceDate"] <= end_ts)]
    if categories:
        out = out[out["Category"].isin(list(categories))]
    if products:
        out = out[out["StockCode"].isin(list(products))]
    return out.copy()


def build_sqlite(df: pd.DataFrame, db_path: Path | str = SQLITE_PATH) -> Path:
    """Materialize a compact transaction table in SQLite for SQL aggregation."""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = [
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
    table = df[cols].copy()
    table["InvoiceDate"] = pd.to_datetime(table["InvoiceDate"]).dt.strftime("%Y-%m-%d %H:%M:%S")
    with sqlite3.connect(path) as con:
        table.to_sql("sales", con, if_exists="replace", index=False, chunksize=25_000)
        con.execute("CREATE INDEX IF NOT EXISTS idx_sales_date ON sales(InvoiceDate)")
        con.execute("CREATE INDEX IF NOT EXISTS idx_sales_category ON sales(Category)")
        con.execute("CREATE INDEX IF NOT EXISTS idx_sales_stock ON sales(StockCode)")
    return path


def sql_query(sql: str, db_path: Path | str = SQLITE_PATH, params: tuple = ()) -> pd.DataFrame:
    path = Path(db_path)
    if not path.exists():
        raise DataValidationError("The local SQLite warehouse is not ready.")
    with sqlite3.connect(path) as con:
        return pd.read_sql_query(sql, con, params=params)


def kpis(df: pd.DataFrame) -> dict:
    if df.empty:
        return {
            "revenue": 0.0,
            "units": 0,
            "invoices": 0,
            "products": 0,
            "customers": 0,
            "countries": 0,
            "average_order": 0.0,
            "growth": None,
            "days": 0,
        }
    order_values = df.groupby("InvoiceNo")["Revenue"].sum()
    customer_count = int(df["CustomerID"].dropna().nunique())
    last_day = df["InvoiceDate"].max().normalize()
    recent = df[df["InvoiceDate"] > last_day - pd.Timedelta(days=30)]["Revenue"].sum()
    prior = df[
        (df["InvoiceDate"] <= last_day - pd.Timedelta(days=30))
        & (df["InvoiceDate"] > last_day - pd.Timedelta(days=60))
    ]["Revenue"].sum()
    growth = float((recent - prior) / prior * 100) if prior > 0 else None
    return {
        "revenue": float(df["Revenue"].sum()),
        "units": int(df["Quantity"].sum()),
        "invoices": int(df["InvoiceNo"].nunique()),
        "products": int(df["StockCode"].nunique()),
        "customers": customer_count,
        "countries": int(df["Country"].nunique()),
        "average_order": float(order_values.mean()),
        "growth": growth,
        "days": int(df["date"].nunique()),
    }


def monthly_performance(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=["month", "month_label", "Revenue", "Units", "Orders"])
    out = (
        df.groupby("month", as_index=False)
        .agg(
            Revenue=("Revenue", "sum"),
            Units=("Quantity", "sum"),
            Orders=("InvoiceNo", "nunique"),
        )
        .sort_values("month")
    )
    labels = (
        df.drop_duplicates("month")[["month", "month_label"]]
        .sort_values("month")
        .set_index("month")["month_label"]
    )
    out["month_label"] = out["month"].map(labels)
    return out


def category_performance(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=["Category", "Revenue", "Units", "Orders"])
    return (
        df.groupby("Category", as_index=False)
        .agg(Revenue=("Revenue", "sum"), Units=("Quantity", "sum"), Orders=("InvoiceNo", "nunique"))
        .sort_values("Revenue", ascending=False)
    )


def product_performance(df: pd.DataFrame, limit: int = 15) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=["StockCode", "Description", "Category", "Revenue", "Units", "Orders"])
    names = df.groupby("StockCode")["Description"].agg(lambda s: s.mode().iloc[0] if not s.mode().empty else s.iloc[0])
    cats = df.groupby("StockCode")["Category"].agg(lambda s: s.mode().iloc[0] if not s.mode().empty else "General Merchandise")
    out = (
        df.groupby("StockCode", as_index=False)
        .agg(Revenue=("Revenue", "sum"), Units=("Quantity", "sum"), Orders=("InvoiceNo", "nunique"))
        .sort_values("Revenue", ascending=False)
        .head(limit)
    )
    out["Description"] = out["StockCode"].map(names)
    out["Category"] = out["StockCode"].map(cats)
    return out[["StockCode", "Description", "Category", "Revenue", "Units", "Orders"]]


def country_performance(df: pd.DataFrame, limit: int = 10) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=["Country", "Revenue", "Orders"])
    return (
        df.groupby("Country", as_index=False)
        .agg(Revenue=("Revenue", "sum"), Orders=("InvoiceNo", "nunique"))
        .sort_values("Revenue", ascending=False)
        .head(limit)
    )


def date_bounds(df: pd.DataFrame) -> tuple[date, date]:
    return df["InvoiceDate"].min().date(), df["InvoiceDate"].max().date()


def compact_number(value: float) -> str:
    value = float(value)
    if abs(value) >= 1_000_000:
        return f"{value / 1_000_000:.2f}M"
    if abs(value) >= 1_000:
        return f"{value / 1_000:.1f}K"
    return f"{value:,.0f}"


def currency(value: float) -> str:
    return f"£{value:,.0f}"


def chart_style(fig: go.Figure, height: int = 340, legend: bool = False) -> go.Figure:
    fig.update_layout(
        height=height,
        margin=dict(l=12, r=12, t=24, b=12),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", color=INK, size=12),
        colorway=PALETTE,
        showlegend=legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        hoverlabel=dict(bgcolor=PRIMARY, font_color="white", bordercolor=PRIMARY),
        transition=dict(duration=280, easing="cubic-in-out"),
    )
    fig.update_xaxes(showgrid=False, zeroline=False, linecolor=BORDER, tickfont=dict(size=11, color=MUTED))
    fig.update_yaxes(
        gridcolor="#EDF2F7",
        zeroline=False,
        linecolor=BORDER,
        tickfont=dict(size=11, color=MUTED),
    )
    return fig


def kpi_card(label: str, value: str, note: str = "", accent: str = ACCENT) -> str:
    note_html = f'<div class="prism-kpi-note">{escape(note)}</div>' if note else ""
    return (
        f'<div class="prism-kpi" style="--accent:{accent}">'
        f'<div class="prism-kpi-label">{escape(label)}</div>'
        f'<div class="prism-kpi-value">{escape(value)}</div>'
        f"{note_html}</div>"
    )


def page_intro(kicker: str, title: str, description: str) -> None:
    st.markdown(
        f'<div class="prism-page-intro"><div class="prism-kicker">{escape(kicker)}</div>'
        f'<h1>{escape(title)}</h1><p>{escape(description)}</p></div>',
        unsafe_allow_html=True,
    )


def section_title(title: str, description: str = "") -> None:
    desc = f"<p>{escape(description)}</p>" if description else ""
    st.markdown(
        f'<div class="prism-section"><h3>{escape(title)}</h3>{desc}</div>',
        unsafe_allow_html=True,
    )


@functools.lru_cache(maxsize=4)
def _font_data_uri(filename: str) -> str:
    path = ASSETS_DIR / "fonts" / filename
    if not path.exists():
        return ""
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:font/woff2;base64,{encoded}"


def load_css() -> str:
    manrope = _font_data_uri("Manrope.woff2")
    inter = _font_data_uri("Inter.woff2")
    return f"""
<style>
@font-face {{
  font-family: 'Manrope';
  src: url('{manrope}') format('woff2');
  font-weight: 200 800;
  font-style: normal;
  font-display: swap;
}}
@font-face {{
  font-family: 'Inter';
  src: url('{inter}') format('woff2');
  font-weight: 100 900;
  font-style: normal;
  font-display: swap;
}}
:root {{
  --prism-navy: {PRIMARY};
  --prism-blue: {ACCENT};
  --prism-teal: {TEAL};
  --prism-ink: {INK};
  --prism-muted: {MUTED};
  --prism-border: {BORDER};
}}
html, body, [class*="css"], .stApp {{
  font-family: 'Inter', 'Segoe UI', sans-serif;
  color: var(--prism-ink);
}}
.stApp {{ background: {IVORY}; }}
h1, h2, h3, h4, h5, h6 {{ font-family: 'Manrope', 'Segoe UI', sans-serif !important; color: var(--prism-navy); }}
#MainMenu, footer, [data-testid="stDecoration"] {{ display: none; }}
header[data-testid="stHeader"] {{ background: rgba(248,250,252,.9); backdrop-filter: blur(8px); }}
.block-container {{ max-width: 1500px; padding: 2.2rem 2.6rem 4rem; }}
[data-testid="stSidebar"] {{
  background: {PRIMARY};
  border-right: 1px solid rgba(255,255,255,.08);
  min-width: 272px;
}}
[data-testid="stSidebar"] > div:first-child {{ padding-top: 1.2rem; }}
[data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3,
[data-testid="stSidebar"] p, [data-testid="stSidebar"] label, [data-testid="stSidebar"] span,
[data-testid="stSidebar"] .stMarkdown {{ color: #E8F0FA !important; }}
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {{ color: #9FB3C8 !important; }}
[data-testid="stSidebar"] hr {{ border-color: rgba(255,255,255,.12); }}
.prism-brand {{ padding: 0 0 1.1rem; }}
.prism-brand-mark {{
  display: inline-flex; width: 38px; height: 38px; border-radius: 6px;
  background: linear-gradient(135deg, {ACCENT}, {TEAL}); align-items: center; justify-content: center;
  font-family: 'Manrope'; font-weight: 800; font-size: 19px; color: white; margin-right: 10px;
  vertical-align: middle; box-shadow: 0 8px 22px rgba(37,99,235,.28);
}}
.prism-brand-name {{ font-family:'Manrope'; font-size: 22px; font-weight: 800; letter-spacing:.16em; color:white; vertical-align:middle; }}
.prism-brand-sub {{ color:#9FB3C8; font-size:10px; letter-spacing:.13em; text-transform:uppercase; margin-top:4px; }}
.prism-nav-label {{ color:#6F879F; font-size:10px; letter-spacing:.16em; text-transform:uppercase; margin: 1rem 0 .4rem; font-weight:700; }}
[data-testid="stSidebar"] div[role="radiogroup"] {{ gap: 4px; }}
[data-testid="stSidebar"] div[role="radiogroup"] label {{
  background: transparent; border-left: 3px solid transparent; border-radius: 4px;
  padding: 10px 12px; margin: 0; transition: background .18s ease, border-color .18s ease;
  font-family: 'Manrope'; font-size: 13.5px; font-weight: 600;
}}
[data-testid="stSidebar"] div[role="radiogroup"] label:hover {{ background: rgba(255,255,255,.06); }}
[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {{
  background: rgba(37,99,235,.20); border-left-color: {ACCENT}; color:#fff !important;
}}
[data-testid="stSidebar"] div[role="radiogroup"] label > div:first-child {{ display:none; }}
[data-testid="stSidebar"] input, [data-testid="stSidebar"] textarea {{ color: {INK} !important; }}
[data-testid="stSidebar"] [data-baseweb="select"] * {{ color: {INK} !important; }}
[data-testid="stSidebar"] [data-baseweb="tag"] {{ background:{ACCENT} !important; }}
[data-testid="stSidebar"] .stButton > button {{
  background: rgba(255,255,255,.06); color: #E8F0FA; border: 1px solid rgba(255,255,255,.18);
}}
h1 {{ font-size: 2.25rem; line-height: 1.15; letter-spacing: -0.035em; font-weight: 800; }}
h2 {{ font-size: 1.55rem; letter-spacing: -0.02em; font-weight: 750; }}
h3 {{ font-size: 1.05rem; font-weight: 750; letter-spacing: -0.01em; }}
p, .stMarkdown p {{ line-height: 1.6; }}
.prism-page-intro {{ border-bottom: 1px solid var(--prism-border); padding: 0 0 1.2rem; margin-bottom: 1.35rem; }}
.prism-page-intro h1 {{ margin: .18rem 0 .45rem; }}
.prism-page-intro p {{ color: var(--prism-muted); max-width: 920px; margin: 0; font-size: .95rem; }}
.prism-kicker {{ color: {ACCENT}; font-family:'Manrope'; font-size: .68rem; font-weight: 800; letter-spacing: .16em; text-transform: uppercase; }}
.prism-hero {{
  background:
    radial-gradient(800px 340px at 92% -20%, rgba(37,99,235,.32), transparent 62%),
    linear-gradient(135deg, #10243F 0%, #142B4A 58%, #17385F 100%);
  border-radius: 10px; padding: 2rem 2.1rem; color: #fff; position: relative; overflow: hidden;
  margin-bottom: 1.5rem; border: 1px solid rgba(255,255,255,.08);
}}
.prism-hero:after {{
  content:''; position:absolute; right:-60px; top:-80px; width:280px; height:280px;
  border:1px solid rgba(255,255,255,.13); border-radius:50%;
}}
.prism-hero .eyebrow {{ color:#8AB4F8; font-size:11px; letter-spacing:.15em; text-transform:uppercase; font-weight:700; }}
.prism-hero h1 {{ color:#fff; font-size:2.35rem; margin:.45rem 0 .55rem; max-width:820px; }}
.prism-hero p {{ color:#C5D6E8; max-width:760px; font-size:.96rem; margin:0 0 1rem; }}
.prism-hero-meta {{ display:flex; gap:1.6rem; flex-wrap:wrap; color:#93A9BF; font-size:11px; }}
.prism-hero-meta strong {{ color:#fff; font-family:'Manrope'; }}
.prism-kpi {{
  background: #FFFFFF; border: 1px solid var(--prism-border); border-top: 3px solid var(--accent);
  border-radius: 6px; padding: 1.05rem 1.1rem 1rem; min-height: 114px; overflow:hidden;
  box-shadow: 0 4px 18px rgba(20,43,74,.04);
  animation: prismRise .42s ease both;
}}
.prism-kpi-label {{ color: var(--prism-muted); font-size: .68rem; font-weight: 700; letter-spacing:.1em; text-transform: uppercase; }}
.prism-kpi-value {{ color: var(--prism-navy); font-family:'Manrope'; font-weight: 800; font-size: clamp(1.35rem, 1.6vw, 1.8rem); letter-spacing:-.035em; margin-top:.32rem; line-height:1.12; overflow-wrap:break-word; }}
.prism-kpi-note {{ color: var(--prism-muted); font-size: .72rem; margin-top: .42rem; }}
.prism-section {{ margin: 1.55rem 0 .55rem; }}
.prism-section h3 {{ margin: 0 0 .22rem; }}
.prism-section p {{ margin:0; color:var(--prism-muted); font-size:.82rem; }}
.prism-panel {{
  background:#fff; border:1px solid var(--prism-border); border-radius:6px; padding:1.15rem 1.2rem;
  box-shadow: 0 3px 14px rgba(20,43,74,.035);
}}
.prism-note {{ background:#EFF6FF; border-left:3px solid {ACCENT}; padding:.8rem 1rem; border-radius:3px; color:#1E3A5F; font-size:.84rem; }}
.prism-disclaimer {{ background:#FFF7ED; border-left:3px solid #D97706; padding:.8rem 1rem; border-radius:3px; color:#7C2D12; font-size:.82rem; }}
.prism-tag {{ display:inline-block; padding:3px 8px; border-radius:3px; background:#EAF2FF; color:#1D4ED8; font-size:10px; font-weight:700; letter-spacing:.06em; text-transform:uppercase; }}
.prism-data-strip {{ display:flex; gap:1.2rem; flex-wrap:wrap; padding:.7rem 0 0; color:var(--prism-muted); font-size:.75rem; }}
.prism-data-strip strong {{ color:var(--prism-navy); }}
.stButton > button, .stDownloadButton > button {{
  border-radius: 5px; border: 1px solid {ACCENT}; background: {ACCENT}; color: white;
  font-family:'Manrope'; font-weight: 700; font-size:.82rem; padding:.48rem .95rem;
  transition: transform .15s ease, box-shadow .15s ease, background .15s ease;
  box-shadow: 0 2px 7px rgba(37,99,235,.16);
}}
.stButton > button:hover, .stDownloadButton > button:hover {{
  background:#1D4ED8; border-color:#1D4ED8; color:white; transform:translateY(-1px);
  box-shadow: 0 5px 13px rgba(37,99,235,.24);
}}
.stDownloadButton > button {{ background:{TEAL}; border-color:{TEAL}; box-shadow:0 2px 7px rgba(13,148,136,.16); }}
.stDownloadButton > button:hover {{ background:#0F766E; border-color:#0F766E; }}
[data-testid="stFileUploader"] {{ background: rgba(255,255,255,.05); border-radius:5px; padding:.35rem; }}
[data-testid="stFileUploader"] * {{ color:#E8F0FA !important; }}
[data-testid="stFileUploaderDropzone"] {{ background:rgba(255,255,255,.04) !important; border:1px dashed rgba(255,255,255,.24) !important; }}
[data-testid="stFileUploaderDropzone"] button {{ background:#fff !important; color:{PRIMARY} !important; border:none !important; }}
[data-baseweb="select"] > div, [data-baseweb="input"] > div, .stDateInput input, .stNumberInput input {{
  border-radius: 4px !important; border-color: {BORDER} !important; background:#fff;
}}
.stTabs [data-baseweb="tab-list"] {{ gap: 1.4rem; border-bottom: 1px solid {BORDER}; }}
.stTabs [data-baseweb="tab"] {{ background:transparent; font-family:'Manrope'; font-weight:700; color:{MUTED}; padding:.55rem 0; }}
.stTabs [aria-selected="true"] {{ color:{PRIMARY}; border-bottom:2px solid {ACCENT}; }}
[data-testid="stDataFrame"] {{ border:1px solid {BORDER}; border-radius:4px; }}
[data-testid="stMetricValue"] {{ font-family:'Manrope'; color:{PRIMARY}; }}
.stAlert {{ border-radius:5px; }}
.js-plotly-plot .plotly .modebar {{ opacity:.2; }}
.js-plotly-plot .plotly .modebar:hover {{ opacity:1; }}
@keyframes prismRise {{ from {{ opacity:0; transform:translateY(7px); }} to {{ opacity:1; transform:translateY(0); }} }}
@media (max-width: 900px) {{
  .block-container {{ padding: 1.2rem 1rem 3rem; }}
  .prism-hero {{ padding: 1.4rem; }}
  .prism-hero h1 {{ font-size:1.75rem; }}
  .prism-kpi-value {{ font-size:1.45rem; }}
}}
</style>
"""


def csv_report(df: pd.DataFrame) -> bytes:
    export = df[
        [
            "InvoiceNo",
            "StockCode",
            "Description",
            "Category",
            "Quantity",
            "UnitPrice",
            "Revenue",
            "InvoiceDate",
            "Country",
        ]
    ].copy()
    export["InvoiceDate"] = pd.to_datetime(export["InvoiceDate"]).dt.strftime("%Y-%m-%d %H:%M:%S")
    return export.to_csv(index=False).encode("utf-8-sig")


def _pdf_styles() -> dict:
    styles = getSampleStyleSheet()
    return {
        "title": ParagraphStyle(
            "PrismTitle",
            parent=styles["Title"],
            fontName="Helvetica-Bold",
            fontSize=22,
            leading=26,
            textColor=colors.HexColor(PRIMARY),
            alignment=TA_LEFT,
            spaceAfter=7,
        ),
        "kicker": ParagraphStyle(
            "PrismKicker",
            parent=styles["Normal"],
            fontName="Helvetica-Bold",
            fontSize=8,
            leading=11,
            textColor=colors.HexColor(ACCENT),
            spaceAfter=8,
        ),
        "sub": ParagraphStyle(
            "PrismSub",
            parent=styles["Normal"],
            fontName="Helvetica",
            fontSize=8.5,
            leading=13,
            textColor=colors.HexColor(MUTED),
        ),
        "h2": ParagraphStyle(
            "PrismH2",
            parent=styles["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=12,
            leading=16,
            textColor=colors.HexColor(PRIMARY),
            spaceBefore=13,
            spaceAfter=6,
        ),
        "body": ParagraphStyle(
            "PrismBody",
            parent=styles["BodyText"],
            fontName="Helvetica",
            fontSize=8.5,
            leading=12.5,
            textColor=colors.HexColor(INK),
        ),
        "small": ParagraphStyle(
            "PrismSmall",
            parent=styles["Normal"],
            fontName="Helvetica",
            fontSize=7.3,
            leading=10,
            textColor=colors.HexColor(MUTED),
        ),
    }


def build_pdf_report(
    df: pd.DataFrame,
    summary: dict,
    top_products: pd.DataFrame,
    monthly: pd.DataFrame,
    start: date,
    end: date,
    forecast_summary: pd.DataFrame | None = None,
) -> bytes:
    """Build a real PDF from the currently filtered data and computed metrics."""
    if df.empty:
        raise DataValidationError("There is no data in the selected reporting window.")
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=18 * mm,
        leftMargin=18 * mm,
        topMargin=17 * mm,
        bottomMargin=15 * mm,
        title="PRISM Business Intelligence Report",
        author="PRISM Retail Analytics",
    )
    styles = _pdf_styles()
    story = [
        Paragraph("PRISM / BUSINESS INTELLIGENCE", styles["kicker"]),
        Paragraph("Retail Performance &amp; Demand Report", styles["title"]),
        Paragraph(
            f"Reporting window: {start:%d %b %Y} to {end:%d %b %Y} &nbsp;&nbsp;|&nbsp;&nbsp; "
            f"Generated from {len(df):,} validated transaction lines",
            styles["sub"],
        ),
        Spacer(1, 9),
        Paragraph("Executive snapshot", styles["h2"]),
    ]

    kpi_data = [
        ["Revenue", "Units sold", "Invoices", "Products"],
        [
            f"£{summary['revenue']:,.2f}",
            f"{summary['units']:,}",
            f"{summary['invoices']:,}",
            f"{summary['products']:,}",
        ],
    ]
    kpi_table = Table(kpi_data, colWidths=[42 * mm, 42 * mm, 42 * mm, 42 * mm])
    kpi_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#EFF6FF")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor(MUTED)),
                ("TEXTCOLOR", (0, 1), (-1, 1), colors.HexColor(PRIMARY)),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTNAME", (0, 1), (-1, 1), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, 0), 7),
                ("FONTSIZE", (0, 1), (-1, 1), 13),
                ("TOPPADDING", (0, 0), (-1, -1), 7),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor(BORDER)),
                ("INNERGRID", (0, 0), (-1, -1), 0.35, colors.HexColor(BORDER)),
            ]
        )
    )
    story.append(kpi_table)

    growth = summary.get("growth")
    growth_text = f"{growth:+.1f}% versus the preceding 30-day period" if growth is not None else "Not enough history for a 30-day comparison"
    story.extend(
        [
            Spacer(1, 5),
            Paragraph(
                f"Average invoice value £{summary['average_order']:,.2f}. Revenue momentum: {growth_text}. "
                f"{summary.get('countries', 0)} markets represented.",
                styles["body"],
            ),
            Paragraph("Top products by revenue", styles["h2"]),
        ]
    )

    rows = [["Stock code", "Product", "Category", "Revenue", "Units"]]
    for _, row in top_products.head(10).iterrows():
        rows.append(
            [
                str(row["StockCode"]),
                Paragraph(escape(str(row["Description"]))[:90], styles["small"]),
                Paragraph(escape(str(row["Category"])), styles["small"]),
                f"£{row['Revenue']:,.0f}",
                f"{int(row['Units']):,}",
            ]
        )
    table = Table(rows, colWidths=[19 * mm, 66 * mm, 31 * mm, 23 * mm, 18 * mm], repeatRows=1)
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(PRIMARY)),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, 0), 7),
                ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
                ("FONTSIZE", (0, 1), (-1, -1), 7.5),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
                ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor(BORDER)),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.extend([table, Paragraph("Monthly trading pattern", styles["h2"])])

    month_rows = [["Month", "Revenue", "Units", "Orders"]]
    for _, row in monthly.tail(12).iterrows():
        month_rows.append(
            [
                str(row["month_label"]),
                f"£{row['Revenue']:,.0f}",
                f"{int(row['Units']):,}",
                f"{int(row['Orders']):,}",
            ]
        )
    mtable = Table(month_rows, colWidths=[42 * mm, 42 * mm, 42 * mm, 42 * mm], repeatRows=1)
    mtable.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#EFF6FF")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor(PRIMARY)),
                ("FONTNAME", (0, 0), (-1, -1), "Helvetica"),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 7.5),
                ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor(BORDER)),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    story.append(mtable)

    if forecast_summary is not None and not forecast_summary.empty:
        story.append(Paragraph("Forward demand outlook", styles["h2"]))
        frows = [["Date", "Forecast units", "Lower bound", "Upper bound"]]
        for _, row in forecast_summary.head(14).iterrows():
            frows.append(
                [
                    pd.Timestamp(row["date"]).strftime("%d %b %Y"),
                    f"{row['forecast']:.1f}",
                    f"{row['lower']:.1f}",
                    f"{row['upper']:.1f}",
                ]
            )
        ftable = Table(frows, colWidths=[42 * mm, 42 * mm, 42 * mm, 42 * mm], repeatRows=1)
        ftable.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0D9488")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTNAME", (0, 0), (-1, -1), "Helvetica"),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, -1), 7.5),
                    ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor(BORDER)),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F0FDFA")]),
                    ("TOPPADDING", (0, 0), (-1, -1), 4),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ]
            )
        )
        story.append(ftable)

    story.extend(
        [
            Spacer(1, 12),
            Paragraph(
                "Method note: Revenue is quantity x unit price for positive, non-cancelled transaction lines. "
                "Historical demand is aggregated daily. Forecast intervals are empirical residual bands from a "
                "chronological holdout and widen with the forecast horizon. Estimates support planning; they are "
                "not guaranteed outcomes.",
                styles["small"],
            ),
            Paragraph(
                "Source: UCI Online Retail (Daqing Chen, 2015), CC BY 4.0. Category labels are transparent "
                "keyword-based groupings added for analysis, not fields supplied by the source.",
                styles["small"],
            ),
        ]
    )
    doc.build(story)
    return buffer.getvalue()

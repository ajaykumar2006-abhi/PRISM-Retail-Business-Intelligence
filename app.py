"""PRISM — Business Intelligence & Demand Forecasting."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from model import (
    daily_series,
    forecast_future,
    inventory_plan,
    load_artifact,
    train_forecast_model,
)
from utils import (
    ACCENT,
    DEFAULT_MODEL_PATH,
    PRIMARY,
    SQLITE_PATH,
    TEAL,
    DataValidationError,
    build_pdf_report,
    build_sqlite,
    category_performance,
    chart_style,
    compact_number,
    country_performance,
    csv_report,
    currency,
    date_bounds,
    filter_sales,
    kpi_card,
    kpis,
    load_css,
    load_default_bundle,
    monthly_performance,
    page_intro,
    product_performance,
    read_uploaded_csv,
    section_title,
    sql_query,
    validate_sales_data,
)

st.set_page_config(
    page_title="PRISM | Retail Decision Intelligence",
    page_icon="◫",
    layout="wide",
    initial_sidebar_state="expanded",
)

PAGES = [
    "Business Overview",
    "Data Explorer",
    "Sales Intelligence",
    "Demand Forecast",
    "Business Reports",
]

st.markdown(load_css(), unsafe_allow_html=True)


@st.cache_resource(show_spinner=False)
def bundled_model():
    return load_artifact(DEFAULT_MODEL_PATH)


def db_stamp_path() -> Path:
    return SQLITE_PATH.with_suffix(".stamp")


def ensure_warehouse(df: pd.DataFrame, signature: str) -> None:
    stamp = db_stamp_path()
    if SQLITE_PATH.exists() and stamp.exists():
        try:
            if json.loads(stamp.read_text(encoding="utf-8")).get("signature") == signature:
                return
        except Exception:
            pass
    with st.spinner("Building the local SQLite warehouse..."):
        build_sqlite(df, SQLITE_PATH)
    stamp.write_text(json.dumps({"signature": signature}), encoding="utf-8")


def source_signature(df: pd.DataFrame) -> str:
    raw = f"{len(df)}|{df['InvoiceDate'].min()}|{df['InvoiceDate'].max()}|{df['Revenue'].sum():.2f}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()


def reset_filters() -> None:
    for key in ["prism_dates", "prism_categories", "prism_products"]:
        st.session_state.pop(key, None)


def use_default_source() -> None:
    df, report = load_default_bundle()
    st.session_state["prism_df"] = df
    st.session_state["prism_report"] = report
    st.session_state["prism_source"] = "UCI Online Retail (bundled)"
    st.session_state["prism_signature"] = source_signature(df)
    st.session_state.pop("prism_forecast_cache", None)


# ----------------------------- data source ---------------------------------
if "prism_df" not in st.session_state:
    try:
        use_default_source()
    except DataValidationError as exc:
        st.markdown(load_css(), unsafe_allow_html=True)
        st.error(str(exc))
        st.info("Add the bundled dataset back or choose a compatible CSV in the sidebar after restoring the app.")
        st.stop()


st.sidebar.markdown(
    '<div class="prism-brand">'
    '<span class="prism-brand-mark">P</span>'
    '<span class="prism-brand-name">PRISM</span>'
    '<div class="prism-brand-sub">Retail decision intelligence</div>'
    "</div>",
    unsafe_allow_html=True,
)
st.sidebar.markdown('<div class="prism-nav-label">Workspace</div>', unsafe_allow_html=True)
page = st.sidebar.radio("Workspace", PAGES, label_visibility="collapsed", key="prism_nav")

st.sidebar.markdown("---")
st.sidebar.markdown('<div class="prism-nav-label">Reporting window</div>', unsafe_allow_html=True)
source_df: pd.DataFrame = st.session_state["prism_df"]
bounds = date_bounds(source_df)
date_selection = st.sidebar.date_input(
    "Trading dates",
    value=bounds,
    min_value=bounds[0],
    max_value=bounds[1],
    key="prism_dates",
    help="The report window applies to every analysis page.",
)
if isinstance(date_selection, (tuple, list)):
    if len(date_selection) == 2:
        start_date, end_date = date_selection
    elif len(date_selection) == 1:
        start_date = end_date = date_selection[0]
    else:
        start_date, end_date = bounds
else:
    start_date = end_date = date_selection
if start_date > end_date:
    st.sidebar.error("The start date must be before the end date.")
    start_date, end_date = end_date, start_date

category_options = sorted(source_df["Category"].dropna().unique().tolist())
selected_categories = st.sidebar.multiselect(
    "Product category",
    category_options,
    key="prism_categories",
    placeholder="All categories",
)
product_universe = (
    source_df.groupby("StockCode")
    .agg(Revenue=("Revenue", "sum"), Description=("Description", lambda s: s.mode().iloc[0] if not s.mode().empty else s.iloc[0]))
    .sort_values("Revenue", ascending=False)
    .head(150)
)
product_labels = {
    f"{row.Description[:42]}  ·  {code}": code for code, row in product_universe.iterrows()
}
selected_labels = st.sidebar.multiselect(
    "Product",
    list(product_labels.keys()),
    key="prism_products",
    placeholder="All products",
    help="The 150 highest-revenue products are listed for fast filtering.",
)
selected_products = [product_labels[label] for label in selected_labels]

filtered = filter_sales(source_df, start_date, end_date, selected_categories, selected_products)

st.sidebar.markdown("---")
with st.sidebar.expander("Data source", expanded=False):
    st.caption(st.session_state["prism_source"])
    uploaded = st.file_uploader(
        "Upload a compatible CSV",
        type=["csv"],
        key=f"prism_upload_{st.session_state.get('prism_upload_epoch', 0)}",
        help="Required: InvoiceNo, StockCode, Description, Quantity, InvoiceDate, UnitPrice. Maximum 60 MB.",
    )
    if uploaded is not None:
        signature = f"{uploaded.name}|{getattr(uploaded, 'size', 0)}"
        if st.session_state.get("prism_upload_signature") != signature:
            try:
                raw = read_uploaded_csv(uploaded)
                clean, report = validate_sales_data(raw)
                if len(clean) < 20:
                    raise DataValidationError("The dataset must contain at least 20 valid transactions.")
                st.session_state["prism_df"] = clean
                st.session_state["prism_report"] = report
                st.session_state["prism_source"] = f"Uploaded file · {uploaded.name}"
                st.session_state["prism_signature"] = source_signature(clean)
                st.session_state["prism_upload_signature"] = signature
                st.session_state["prism_upload_epoch"] = st.session_state.get("prism_upload_epoch", 0) + 1
                st.session_state.pop("prism_forecast_cache", None)
                reset_filters()
                st.rerun()
            except DataValidationError as exc:
                st.error(str(exc))
            except Exception:
                st.error("The file could not be validated. Check that it is a readable CSV with the required columns.")
    if st.button("Restore demonstration data", use_container_width=True):
        st.session_state.pop("prism_df", None)
        st.session_state.pop("prism_upload_signature", None)
        st.session_state["prism_upload_epoch"] = st.session_state.get("prism_upload_epoch", 0) + 1
        reset_filters()
        st.session_state.pop("prism_forecast_cache", None)
        st.rerun()
    st.caption("The bundled data carries UCI's CC BY 4.0 attribution. Uploaded files stay local to this app.")

try:
    ensure_warehouse(source_df, st.session_state["prism_signature"])
except Exception:
    st.sidebar.warning("SQL warehouse unavailable in this session. Other analytics remain available.")

st.sidebar.markdown("---")
st.sidebar.caption(
    "PRISM · local analytics workspace\n\nForecasts are planning estimates, not guarantees."
)

if filtered.empty:
    st.warning("No transactions match the current filters. Widen the date range or clear a product/category filter.")
    st.stop()

summary = kpis(filtered)
monthly = monthly_performance(filtered)
categories = category_performance(filtered)
products = product_performance(filtered, limit=20)
countries = country_performance(filtered, limit=12)
report = st.session_state.get("prism_report", {})

st.markdown(
    '<div class="prism-data-strip">'
    f'<span><strong>{compact_number(len(filtered))}</strong> transaction lines</span>'
    f'<span><strong>{len(categories)}</strong> categories</span>'
    f'<span><strong>{summary["products"]:,}</strong> products</span>'
    f'<span>Window: <strong>{start_date:%d %b %Y} — {end_date:%d %b %Y}</strong></span>'
    f'<span>Source: <strong>{st.session_state["prism_source"]}</strong></span>'
    "</div>",
    unsafe_allow_html=True,
)


def render_overview() -> None:
    st.markdown(
        '<div class="prism-hero">'
        '<div class="eyebrow">Commercial intelligence / retail</div>'
        "<h1>Turn daily trading signals into a clearer commercial plan.</h1>"
        "<p>Revenue, product momentum and forward demand in one operational view. Every metric below is "
        "calculated from the validated, filtered transaction history.</p>"
        f'<div class="prism-hero-meta"><span>Reporting window <strong>{start_date:%d %b %Y} – {end_date:%d %b %Y}</strong></span>'
        f'<span>Transactions <strong>{len(filtered):,}</strong></span>'
        f'<span>Forecast horizon <strong>30 days</strong></span></div>'
        "</div>",
        unsafe_allow_html=True,
    )
    if report:
        st.caption(
            f"Quality gate: {report.get('removed_total', 0):,} invalid, duplicate or incomplete rows excluded "
            f"from {report.get('original_rows', 0):,} source records."
        )

    cols = st.columns(5)
    growth = summary.get("growth")
    growth_note = f"{growth:+.1f}% vs prior 30 days" if growth is not None else "Comparison unavailable"
    cards = [
        ("Revenue", f"£{summary['revenue'] / 1_000_000:.1f}M" if summary["revenue"] >= 1_000_000 else currency(summary["revenue"]), growth_note, ACCENT),
        ("Units sold", compact_number(summary["units"]), f"{summary['invoices']:,} invoices", TEAL),
        ("Average invoice", currency(summary["average_order"]), "Per unique invoice", PRIMARY),
        ("Active products", f"{summary['products']:,}", f"{summary['customers']:,} identifiable customers", "#60A5FA"),
        ("Markets", f"{summary['countries']:,}", f"{summary['days']} active trading days", "#0F766E"),
    ]
    for col, (label, value, note, accent) in zip(cols, cards, strict=False):
        with col:
            st.markdown(kpi_card(label, value, note, accent), unsafe_allow_html=True)

    section_title("Trading pulse", "Daily revenue with a seven-day rolling signal; category mix for the selected window.")
    left, right = st.columns([1.75, 1])
    daily = filtered.groupby("date", as_index=False).agg(Revenue=("Revenue", "sum"), Units=("Quantity", "sum"))
    daily["7-day rolling"] = daily["Revenue"].rolling(7, min_periods=1).mean()
    with left:
        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=daily["date"],
                y=daily["Revenue"],
                mode="lines",
                name="Daily revenue",
                line=dict(color="#BFDBFE", width=1.2),
                fill="tozeroy",
                fillcolor="rgba(37,99,235,.07)",
                hovertemplate="%{x|%d %b %Y}<br>£%{y:,.0f}<extra></extra>",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=daily["date"],
                y=daily["7-day rolling"],
                mode="lines",
                name="7-day average",
                line=dict(color=ACCENT, width=2.8),
                hovertemplate="%{x|%d %b %Y}<br>£%{y:,.0f}<extra></extra>",
            )
        )
        fig = chart_style(fig, 350, legend=True)
        fig.update_layout(hovermode="x unified", yaxis_title=None)
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
    with right:
        donut = categories.copy()
        fig = go.Figure(
            go.Pie(
                labels=donut["Category"],
                values=donut["Revenue"],
                hole=0.64,
                textinfo="percent",
                marker=dict(colors=["#2563EB", "#0D9488", "#142B4A", "#60A5FA", "#14B8A6", "#94A3B8", "#1D4ED8"]),
                hovertemplate="%{label}<br>£%{value:,.0f}<extra></extra>",
            )
        )
        fig = chart_style(fig, 350, legend=True)
        fig.update_layout(legend=dict(orientation="v", x=1.0, xanchor="left", y=0.5), margin=dict(r=8))
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    section_title("Product leaders", "Revenue and sell-through concentration across the current selection.")
    left, right = st.columns([1.3, 1])
    with left:
        top = products.head(10).sort_values("Revenue")
        fig = go.Figure(
            go.Bar(
                x=top["Revenue"],
                y=top["Description"].str.slice(0, 42),
                orientation="h",
                marker=dict(color=top["Revenue"], colorscale=[[0, "#93C5FD"], [1, "#1D4ED8"]], line=dict(width=0)),
                hovertemplate="%{y}<br>£%{x:,.0f}<extra></extra>",
            )
        )
        fig = chart_style(fig, 370)
        fig.update_layout(xaxis_title=None, yaxis_title=None)
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
    with right:
        view = products.head(10)[["StockCode", "Description", "Revenue", "Units"]].copy()
        view["Revenue"] = view["Revenue"].map(lambda v: f"£{v:,.0f}")
        view["Description"] = view["Description"].str.slice(0, 34)
        st.dataframe(view, hide_index=True, use_container_width=True, height=370)

    section_title("Recent transactions", "The latest validated line items in the selected reporting window.")
    recent = (
        filtered.sort_values("InvoiceDate", ascending=False)
        .head(80)[["InvoiceDate", "InvoiceNo", "Description", "Category", "Quantity", "Revenue", "Country"]]
        .copy()
    )
    recent["InvoiceDate"] = recent["InvoiceDate"].dt.strftime("%d %b %Y %H:%M")
    recent["Revenue"] = recent["Revenue"].map(lambda v: f"£{v:,.2f}")
    st.dataframe(recent, hide_index=True, use_container_width=True, height=300)


def render_explorer() -> None:
    page_intro(
        "DATA OPERATIONS",
        "Data Explorer",
        "Inspect the records behind the dashboard, audit data quality and run governed SQL aggregations "
        "against the local SQLite warehouse.",
    )
    quality_cols = st.columns(4)
    quality = [
        ("Source records", f"{report.get('original_rows', len(source_df)):,}", "Rows read at import"),
        ("Valid transactions", f"{len(source_df):,}", "Passed all quality rules"),
        ("Excluded records", f"{report.get('removed_total', 0):,}", "Missing, duplicate or invalid"),
        ("Model-ready fields", "10", "Normalized and enriched"),
    ]
    for col, item in zip(quality_cols, quality, strict=False):
        with col:
            st.markdown(kpi_card(*item, accent=TEAL if item[0] != "Excluded records" else "#D97706"), unsafe_allow_html=True)

    tabs = st.tabs(["Transaction records", "Column profile", "SQL aggregation", "Quality log"])

    with tabs[0]:
        left, right = st.columns([1, 2])
        with left:
            search = st.text_input("Search product or invoice", placeholder="e.g. lantern or 536365")
            row_limit = st.slider("Rows to display", 100, 5000, 1000, 100)
        with right:
            st.caption(
                "A trimmed view is shown for responsiveness. Use the download below to export every filtered row."
            )
        view = filtered
        if search.strip():
            needle = search.strip()
            mask = (
                view["Description"].str.contains(needle, case=False, na=False)
                | view["InvoiceNo"].astype(str).str.contains(needle, case=False, na=False)
                | view["StockCode"].astype(str).str.contains(needle, case=False, na=False)
            )
            view = view[mask]
        if view.empty:
            st.info("No records match the search. Clear the search to see the filtered dataset.")
        else:
            st.dataframe(
                view.head(row_limit)[
                    ["InvoiceNo", "StockCode", "Description", "Category", "Quantity", "UnitPrice", "Revenue", "InvoiceDate", "Country"]
                ],
                hide_index=True,
                use_container_width=True,
                height=430,
            )
        st.download_button(
            "Download filtered transactions (CSV)",
            data=csv_report(filtered),
            file_name=f"prism_transactions_{start_date}_{end_date}.csv",
            mime="text/csv",
            use_container_width=False,
        )

    with tabs[1]:
        profile_rows = []
        for col in ["InvoiceNo", "StockCode", "Description", "Category", "Quantity", "UnitPrice", "Revenue", "InvoiceDate", "CustomerID", "Country"]:
            s = filtered[col]
            sample = s.dropna().iloc[0] if not s.dropna().empty else ""
            profile_rows.append(
                {
                    "Field": col,
                    "Type": str(s.dtype),
                    "Non-null": int(s.notna().sum()),
                    "Missing": int(s.isna().sum()),
                    "Unique": int(s.nunique(dropna=True)),
                    "Example": str(sample)[:45],
                }
            )
        st.dataframe(pd.DataFrame(profile_rows), hide_index=True, use_container_width=True)
        st.caption("Revenue is calculated as Quantity × UnitPrice. Category is a transparent keyword grouping, not a source column.")

    with tabs[2]:
        st.caption(
            "These read-only queries execute in SQLite against the loaded warehouse, constrained to the selected date window."
        )
        query_map = {
            "Revenue by category": "SELECT Category, ROUND(SUM(Revenue), 2) AS Revenue, SUM(Quantity) AS Units, COUNT(DISTINCT InvoiceNo) AS Orders FROM sales WHERE InvoiceDate >= ? AND InvoiceDate <= ? GROUP BY Category ORDER BY Revenue DESC",
            "Monthly trading summary": "SELECT strftime('%Y-%m', InvoiceDate) AS Month, ROUND(SUM(Revenue), 2) AS Revenue, SUM(Quantity) AS Units, COUNT(DISTINCT InvoiceNo) AS Orders FROM sales WHERE InvoiceDate >= ? AND InvoiceDate <= ? GROUP BY Month ORDER BY Month",
            "Top markets": "SELECT Country, ROUND(SUM(Revenue), 2) AS Revenue, COUNT(DISTINCT InvoiceNo) AS Orders FROM sales WHERE InvoiceDate >= ? AND InvoiceDate <= ? GROUP BY Country ORDER BY Revenue DESC LIMIT 12",
            "Product concentration": "SELECT StockCode, Description, ROUND(SUM(Revenue), 2) AS Revenue, SUM(Quantity) AS Units FROM sales WHERE InvoiceDate >= ? AND InvoiceDate <= ? GROUP BY StockCode, Description ORDER BY Revenue DESC LIMIT 15",
        }
        query_name = st.selectbox("Aggregation", list(query_map.keys()))
        sql = query_map[query_name]
        params = (
            pd.Timestamp(start_date).strftime("%Y-%m-%d 00:00:00"),
            pd.Timestamp(end_date).strftime("%Y-%m-%d 23:59:59"),
        )
        try:
            result = sql_query(sql, SQLITE_PATH, params)
            st.dataframe(result, hide_index=True, use_container_width=True)
            st.caption(f"{len(result):,} aggregated rows returned by SQLite.")
            with st.expander("View executed SQL"):
                st.code(sql, language="sql")
                st.caption(f"Parameters: {params[0]} to {params[1]}")
        except Exception:
            st.error("The SQL aggregation could not run. Restore the data source and try again.")

    with tabs[3]:
        if report:
            log = pd.DataFrame(
                [
                    ("Rows read", report.get("original_rows", 0), "Initial CSV or bundled source"),
                    ("Missing required values", report.get("removed_missing", 0), "Removed before analysis"),
                    ("Exact duplicates", report.get("removed_duplicates", 0), "Removed"),
                    ("Invalid numeric values", report.get("removed_invalid_numeric", 0), "Unparseable date, quantity or price"),
                    ("Invalid business records", report.get("removed_invalid_business", 0), "Non-positive quantity/price or extreme outliers"),
                    ("Valid rows", report.get("valid_rows", len(source_df)), "Available for analysis and modelling"),
                ],
                columns=["Rule", "Rows", "Disposition"],
            )
            st.dataframe(log, hide_index=True, use_container_width=True)
            st.markdown(
                '<div class="prism-note">Rejected records never enter KPI, SQL or model calculations. '
                "Changing the source or uploading a new file re-runs the same validation gate.</div>",
                unsafe_allow_html=True,
            )
        else:
            st.info("Data quality detail is available for newly uploaded datasets.")


def render_sales_intelligence() -> None:
    page_intro(
        "COMMERCIAL ANALYSIS",
        "Sales Intelligence",
        "Understand where revenue is concentrated, when trading peaks and which products deserve attention.",
    )
    top_category = categories.iloc[0] if not categories.empty else None
    best_month = monthly.sort_values("Revenue", ascending=False).iloc[0] if not monthly.empty else None
    top_product = products.iloc[0] if not products.empty else None
    cards = [
        ("Leading category", top_category["Category"] if top_category is not None else "—", f"£{top_category['Revenue']:,.0f} revenue" if top_category is not None else ""),
        ("Strongest month", best_month["month_label"] if best_month is not None else "—", f"£{best_month['Revenue']:,.0f} revenue" if best_month is not None else ""),
        ("Product leader", f"£{top_product['Revenue']:,.0f}" if top_product is not None else "—", top_product["Description"][:48] if top_product is not None else ""),
        ("Average invoice", currency(summary["average_order"]), "Current reporting window"),
    ]
    cols = st.columns(4)
    for col, (label, value, note) in zip(cols, cards, strict=False):
        with col:
            st.markdown(kpi_card(label, value, note, TEAL if label != "Leading category" else ACCENT), unsafe_allow_html=True)

    section_title("Monthly revenue and order cadence", "Bars show revenue; the line tracks unique invoice volume.")
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=monthly["month_label"],
            y=monthly["Revenue"],
            name="Revenue",
            marker_color="#BFDBFE",
            hovertemplate="%{x}<br>£%{y:,.0f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=monthly["month_label"],
            y=monthly["Orders"],
            name="Invoices",
            mode="lines+markers",
            yaxis="y2",
            line=dict(color=ACCENT, width=2.4),
            marker=dict(size=6, color=ACCENT),
            hovertemplate="%{x}<br>%{y:,.0f} invoices<extra></extra>",
        )
    )
    fig = chart_style(fig, 380, legend=True)
    fig.update_layout(
        yaxis=dict(title="Revenue (£)", gridcolor="#EDF2F7"),
        yaxis2=dict(title="Invoices", overlaying="y", side="right", showgrid=False),
        hovermode="x unified",
    )
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    left, right = st.columns(2)
    with left:
        section_title("Category economics", "Revenue scale by transparent category grouping.")
        fig = px.bar(
            categories.sort_values("Revenue"),
            x="Revenue",
            y="Category",
            orientation="h",
            color="Revenue",
            color_continuous_scale=["#CCFBF1", TEAL, PRIMARY],
        )
        fig = chart_style(fig, 360)
        fig.update_layout(coloraxis_showscale=False, xaxis_title=None, yaxis_title=None)
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
    with right:
        section_title("Trading rhythm", "Revenue by weekday and hour of day, revealing operational peaks.")
        weekday_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
        heat = (
            filtered.groupby(["weekday", "hour"])["Revenue"].sum().reset_index()
            .pivot(index="weekday", columns="hour", values="Revenue")
            .reindex(weekday_order)
            .fillna(0)
        )
        fig = go.Figure(
            go.Heatmap(
                z=heat.values,
                x=heat.columns,
                y=heat.index,
                colorscale=[[0, "#F8FAFC"], [0.45, "#93C5FD"], [1, "#1D4ED8"]],
                colorbar=dict(title="Revenue", thickness=10),
                hovertemplate="%{y}, %{x}:00<br>£%{z:,.0f}<extra></extra>",
            )
        )
        fig = chart_style(fig, 360)
        fig.update_layout(xaxis_title="Hour of day", yaxis_title=None)
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    section_title("Product performance", "Rank by revenue, with unit velocity and invoice reach.")
    product_view = products.copy()
    st.dataframe(
        product_view[["StockCode", "Description", "Category", "Revenue", "Units", "Orders"]],
        hide_index=True,
        use_container_width=True,
        height=380,
        column_config={
            "Revenue": st.column_config.NumberColumn("Revenue", format="£%.0f"),
            "Units": st.column_config.NumberColumn("Units", format="%d"),
            "Orders": st.column_config.NumberColumn("Invoices", format="%d"),
        },
    )

    section_title("Market contribution", "Countries ranked by revenue in the selected window.")
    st.dataframe(
        countries.rename(columns={"Revenue": "Revenue (£)", "Orders": "Invoices"}),
        hide_index=True,
        use_container_width=True,
        height=260,
        column_config={"Revenue (£)": st.column_config.NumberColumn(format="£%.0f")},
    )


def _series_for_scope(df: pd.DataFrame, scope: str, category: str | None, product: str | None) -> tuple[pd.Series, str]:
    scoped = df
    label = "Company total"
    if scope == "By category" and category:
        scoped = df[df["Category"] == category]
        label = f"Category · {category}"
    elif scope == "By product" and product:
        scoped = df[df["StockCode"] == product]
        codes = df.groupby("StockCode")["Description"].agg(lambda s: s.mode().iloc[0] if not s.mode().empty else s.iloc[0])
        label = f"Product · {codes.get(product, product)}"
    if scoped.empty:
        raise DataValidationError("The selected forecast scope has no transactions in the reporting window.")
    return daily_series(scoped), label


def render_forecast() -> None:
    page_intro(
        "FORWARD PLANNING",
        "Demand Forecast",
        "Train a demand model on the selected history, inspect its chronological holdout performance and turn "
        "the outlook into a practical inventory position.",
    )
    st.markdown(
        '<div class="prism-note"><strong>Method.</strong> A seasonal-naive baseline and a lightweight gradient-boosted '
        "model are compared on a chronological holdout. The lower-error method produces the forward forecast. "
        "Only data available before each evaluated day is used.</div>",
        unsafe_allow_html=True,
    )
    scope = st.radio("Forecast granularity", ["Company total", "By category", "By product"], horizontal=True, key="prism_scope")
    category = None
    product = None
    if scope == "By category":
        options = sorted(filtered["Category"].unique().tolist())
        category = st.selectbox("Category series", options, key="prism_forecast_category")
    elif scope == "By product":
        prod = product_performance(filtered, limit=80)
        labels = {f"{row.Description[:52]}  ·  {row.StockCode}": row.StockCode for _, row in prod.iterrows()}
        if labels:
            chosen = st.selectbox("Product series", list(labels.keys()), key="prism_forecast_product")
            product = labels[chosen]
        else:
            st.warning("No products are available in the current window.")
            return

    try:
        series, scope_label = _series_for_scope(filtered, scope, category, product)
    except DataValidationError as exc:
        st.error(str(exc))
        return

    cache = st.session_state.setdefault("prism_forecast_cache", {})
    cache_key = (
        scope,
        category,
        product,
        str(start_date),
        str(end_date),
        len(series),
        round(float(series.sum()), 2),
    )
    artifact = cache.get(cache_key)
    if artifact is None:
        try:
            bundle_artifact = bundled_model()
            unfiltered_scope = (
                scope == "Company total"
                and not selected_categories
                and not selected_products
                and start_date == bounds[0]
                and end_date == bounds[1]
                and len(series) == len(bundle_artifact["history"])
            )
            if unfiltered_scope:
                artifact = bundle_artifact
            else:
                with st.spinner("Training the demand model for this selection..."):
                    artifact = train_forecast_model(series, scope_label=scope_label)
            cache[cache_key] = artifact
            while len(cache) > 6:
                cache.pop(next(iter(cache)))
        except DataValidationError as exc:
            st.warning(str(exc))
            st.info("Try a wider date range or the company-total forecast, which benefits from more stable daily demand.")
            return
        except Exception:
            st.error("The forecast model could not be trained for this selection. Widen the history and try again.")
            return

    metrics = artifact["metrics"]
    section_title(f"Holdout assessment · {scope_label}", f"Evaluated on the final {metrics['test_days']} days of the selected history.")
    cards = st.columns(4)
    card_data = [
        ("Selected method", metrics["selected_method"].replace("Gradient-boosted model", "Gradient boosting"), f"Through {artifact['trained_through']}", ACCENT),
        ("Model MAE", f"{metrics['model_mae']:.2f}", "Units per day", TEAL),
        ("Baseline MAE", f"{metrics['baseline_mae']:.2f}", "Seasonal naive, 7-day", "#60A5FA"),
        ("Model RMSE", f"{metrics['model_rmse']:.2f}", f"Baseline {metrics['baseline_rmse']:.2f}", "#D97706"),
    ]
    for col, data in zip(cards, card_data, strict=False):
        with col:
            st.markdown(kpi_card(*data), unsafe_allow_html=True)
    st.caption(
        f"Chronological test window: {metrics['test_start']} to {metrics['test_end']}. "
        "MAE and RMSE are computed from actual versus predicted daily units, not from training data."
    )

    controls = st.columns(4)
    with controls[0]:
        horizon = st.slider("Forecast horizon (days)", 7, 90, 30, 1)
    with controls[1]:
        lead_time = st.slider("Supplier lead time (days)", 1, 60, 14, 1)
    with controls[2]:
        service_level = st.selectbox("Service level", [0.90, 0.95, 0.99], index=1, format_func=lambda x: f"{x:.0%}")
    with controls[3]:
        current_stock = st.number_input("Current on-hand units", min_value=0, max_value=5_000_000, value=500, step=50)

    forecast = forecast_future(artifact, horizon=horizon, service_z={0.90: 1.282, 0.95: 1.645, 0.99: 2.326}[service_level])
    plan = inventory_plan(forecast, artifact["residual_std"], lead_time, service_level, current_stock)

    section_title("Demand outlook", "Shaded bands combine the selected method with empirical holdout error and widen with time.")
    history_values = np.asarray(artifact["history"], dtype=float)
    history_dates = pd.date_range(
        end=pd.Timestamp(artifact["last_date"]),
        periods=len(history_values),
        freq="D",
    )
    history_tail = min(120, len(history_values))
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=forecast["date"],
            y=forecast["upper"],
            mode="lines",
            line=dict(width=0),
            showlegend=False,
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=forecast["date"],
            y=forecast["lower"],
            mode="lines",
            line=dict(width=0),
            fill="tonexty",
            fillcolor="rgba(13,148,136,.14)",
            name="Planning interval",
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=history_dates[-history_tail:],
            y=history_values[-history_tail:],
            mode="lines",
            name="Actual daily units",
            line=dict(color="#94A3B8", width=1.4),
            hovertemplate="%{x|%d %b %Y}<br>%{y:,.0f} units<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=forecast["date"],
            y=forecast["forecast"],
            mode="lines",
            name="Forecast units",
            line=dict(color=TEAL, width=2.8),
            hovertemplate="%{x|%d %b %Y}<br>%{y:,.1f} units<extra></extra>",
        )
    )
    fig = chart_style(fig, 410, legend=True)
    fig.update_layout(hovermode="x unified", yaxis_title="Units")
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    left, right = st.columns([1.05, 1])
    with left:
        section_title("Inventory planning position", "Reorder point = expected lead-time demand + safety stock.")
        plan_cards = st.columns(2)
        with plan_cards[0]:
            st.markdown(kpi_card("Forecast demand", f"{plan['horizon_total']:,.0f}", f"Units over {horizon} days", TEAL), unsafe_allow_html=True)
            st.markdown(kpi_card("Safety stock", f"{plan['safety_stock']:,.0f}", f"{service_level:.0%} service level", ACCENT), unsafe_allow_html=True)
        with plan_cards[1]:
            st.markdown(kpi_card("Reorder point", f"{plan['reorder_point']:,.0f}", f"{lead_time}-day lead time", PRIMARY), unsafe_allow_html=True)
            st.markdown(kpi_card("Suggested replenishment", f"{plan['order_quantity']:,.0f}", f"{plan['coverage_days']:.1f} days of cover on hand", "#D97706"), unsafe_allow_html=True)
        if plan["order_quantity"] > 0:
            st.info(
                f"At the chosen service level, the current position is below the reorder point by "
                f"{plan['order_quantity']:,.0f} units. Review this against open purchase orders before acting."
            )
        else:
            st.success("Current on-hand stock covers the calculated reorder point for the selected lead time.")
    with right:
        section_title("Daily forecast detail", "Download the underlying planning table for operational use.")
        display = forecast.copy()
        display["date"] = display["date"].dt.strftime("%d %b %Y")
        st.dataframe(
            display,
            hide_index=True,
            use_container_width=True,
            height=310,
            column_config={
                "forecast": st.column_config.NumberColumn("Forecast", format="%.1f"),
                "lower": st.column_config.NumberColumn("Lower", format="%.1f"),
                "upper": st.column_config.NumberColumn("Upper", format="%.1f"),
            },
        )
        st.download_button(
            "Download forecast (CSV)",
            data=forecast.assign(date=forecast["date"].dt.strftime("%Y-%m-%d")).to_csv(index=False).encode("utf-8"),
            file_name=f"prism_forecast_{scope_label.replace(' ', '_').replace('·', '')}.csv",
            mime="text/csv",
        )
    st.caption(
        "Limitations: the model uses calendar and lagged-demand signals; promotions, stock-outs and competitor actions "
        "are not represented. Retail series with sparse or intermittent demand require wider planning buffers."
    )


def render_reports() -> None:
    page_intro(
        "REPORTING",
        "Business Reports",
        "Produce a board-ready performance pack from the current filters. Downloads contain the same validated "
        "records and calculated metrics shown in the workspace.",
    )
    section_title("Report coverage", "The PDF combines the executive snapshot, product leaders and monthly pattern.")
    meta = pd.DataFrame(
        [
            ("Reporting period", f"{start_date:%d %b %Y} – {end_date:%d %b %Y}"),
            ("Source", st.session_state["prism_source"]),
            ("Transaction lines", f"{len(filtered):,}"),
            ("Revenue", currency(summary["revenue"])),
            ("Category scope", ", ".join(selected_categories) if selected_categories else "All categories"),
            ("Product scope", f"{len(selected_products)} selected products" if selected_products else "All products"),
        ],
        columns=["Report attribute", "Value"],
    )
    st.dataframe(meta, hide_index=True, use_container_width=True)

    left, right = st.columns(2)
    with left:
        st.markdown(
            '<div class="prism-panel"><span class="prism-tag">PDF</span>'
            "<h3 style='margin:.65rem 0 .3rem'>Performance report</h3>"
            "<p style='color:#64748B;font-size:.83rem;margin:0 0 .8rem'>Executive summary, KPI table, product leaders "
            "and monthly trading pattern in a paginated A4 document.</p></div>",
            unsafe_allow_html=True,
        )
        st.write("")
        if st.button("Generate PDF report", use_container_width=True):
            try:
                with st.spinner("Composing the report..."):
                    pdf = build_pdf_report(
                        filtered,
                        summary,
                        products,
                        monthly,
                        start_date,
                        end_date,
                    )
                st.session_state["prism_pdf"] = pdf
                st.session_state["prism_pdf_signature"] = (
                    str(start_date),
                    str(end_date),
                    len(filtered),
                    round(float(filtered["Revenue"].sum()), 2),
                )
            except DataValidationError as exc:
                st.error(str(exc))
            except Exception:
                st.error("The PDF could not be generated. Try a smaller reporting window and generate again.")
        pdf_bytes = st.session_state.get("prism_pdf")
        current_signature = (
            str(start_date),
            str(end_date),
            len(filtered),
            round(float(filtered["Revenue"].sum()), 2),
        )
        if pdf_bytes and st.session_state.get("prism_pdf_signature") == current_signature:
            st.download_button(
                "Download PDF report",
                data=pdf_bytes,
                file_name=f"prism_performance_{start_date}_{end_date}.pdf",
                mime="application/pdf",
                use_container_width=True,
            )
        elif pdf_bytes:
            st.info("Filters changed after the last PDF was generated. Generate it again to match the current view.")

    with right:
        st.markdown(
            '<div class="prism-panel"><span class="prism-tag" style="background:#E6FFFA;color:#0F766E">CSV</span>'
            "<h3 style='margin:.65rem 0 .3rem'>Transaction extract</h3>"
            "<p style='color:#64748B;font-size:.83rem;margin:0 0 .8rem'>All filtered transaction lines with normalized "
            "fields, calculated revenue and category labels for further analysis.</p></div>",
            unsafe_allow_html=True,
        )
        st.write("")
        st.download_button(
            "Download transaction extract (CSV)",
            data=csv_report(filtered),
            file_name=f"prism_transactions_{start_date}_{end_date}.csv",
            mime="text/csv",
            use_container_width=True,
        )
        st.caption(f"{len(filtered):,} rows · {len(filtered.columns)} normalized fields · UTF-8 with BOM for Excel.")

    section_title("Report reconciliation", "The preview below reconciles to the PDF's source calculations.")
    left, right = st.columns(2)
    with left:
        preview = monthly.tail(12).copy()
        preview["Revenue"] = preview["Revenue"].map(lambda v: f"£{v:,.2f}")
        st.dataframe(preview, hide_index=True, use_container_width=True, height=300)
    with right:
        preview = products.head(10).copy()
        preview["Revenue"] = preview["Revenue"].map(lambda v: f"£{v:,.2f}")
        st.dataframe(preview[["StockCode", "Description", "Category", "Revenue"]], hide_index=True, use_container_width=True, height=300)
    st.markdown(
        '<div class="prism-disclaimer"><strong>Planning disclaimer.</strong> Demand estimates are statistical projections '
        "from historical transactions. They are not commitments and should be reviewed alongside promotions, "
        "supplier constraints and current stock positions.</div>",
        unsafe_allow_html=True,
    )


try:
    if page == "Business Overview":
        render_overview()
    elif page == "Data Explorer":
        render_explorer()
    elif page == "Sales Intelligence":
        render_sales_intelligence()
    elif page == "Demand Forecast":
        render_forecast()
    elif page == "Business Reports":
        render_reports()
except DataValidationError as exc:
    st.error(str(exc))
except Exception:
    if os.getenv("PRISM_DEBUG"):
        raise
    st.error(
        "This view could not be completed. The app is still running; adjust the filters or restore the data source "
        "and try again."
    )

"""
app.py  -  Streamlit dashboard for Phase-01 (ETL + EDA)

Run:  streamlit run app.py

Pages (sidebar):  Overview | Pipeline | Insights | Explorer | Model | Predict
(Overview..Explorer = Project 1 ETL + EDA, Model + Predict = Project 2 scikit-learn Pipeline)
Look and feel (CSS, cards, chart style) is in ui.py and charts.py.
The data work itself is unchanged: main.run_etl(), eda.analysis and models.schemas.
"""
import socket, subprocess, sys, time, atexit
import streamlit as st

API_HOST = "127.0.0.1"
API_PORT = 8000         # har project ke liye alag: 8000, 8001, 8002
API_APP = "api_server:app"

def _api_up():
    with socket.socket() as s:
        s.settimeout(0.5)
        return s.connect_ex((API_HOST, API_PORT)) == 0

@st.cache_resource
def start_api():
    if _api_up():
        return None
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", API_APP,
         "--host", API_HOST, "--port", str(API_PORT)],
    )
    atexit.register(proc.terminate)   # streamlit band ho to API bhi band
    for _ in range(40):               # max 20 sec wait
        if _api_up():
            return proc
        time.sleep(0.5)
    raise RuntimeError("API server start nahi hua")

start_api()

import inspect
import json
from datetime import datetime

import pandas as pd
import streamlit as st
from pydantic import ValidationError

import charts
import ui
from config import ConfigError, ETL_REPORT, MODEL_PATH, PROCESSED_CSV, REJECTED_CSV, get_settings
from eda.analysis import EDA_QUESTIONS, data_summary, load_clean_data, run_eda
from etl.extract import ExtractError, STATUS_HELP
from main import run_etl
from ml.pipeline import EXCLUDED_COLUMNS, FEATURES, PARAM_GRID, MLError, build_preprocessor
from ml.predict import EXAMPLE_HOUSE, load_model, predict_one
from ml.train import load_ml_report, train_model
from ml.viva import viva_sheet
from models.schemas import ListingRecord

st.set_page_config(page_title="House Price Prediction", page_icon="🏠", layout="wide",
                   initial_sidebar_state="auto")
# colour theme can also come from the link, e.g.  http://localhost:8501/?theme=Ocean
if "accent" not in st.session_state:
    wanted = str(st.query_params.get("theme", "")).capitalize()
    if wanted in ui.ACCENTS:
        st.session_state["accent"] = wanted
ui.inject_css()
try:
    st.logo("assets/logo.svg")
except Exception:                               # older Streamlit versions have no st.logo
    pass


# ---------------------------------------------------------------- data helpers
def load_report():
    if ETL_REPORT.exists():
        with open(ETL_REPORT, encoding="utf-8") as fh:
            return json.load(fh)
    return None


@st.cache_data
def cached_clean_data(file_stamp):
    """Reload the CSV only when the file changes (file_stamp = last modified time)."""
    return load_clean_data()


def clean_data():
    return cached_clean_data(PROCESSED_CSV.stat().st_mtime)


@st.cache_resource
def cached_model(file_stamp):
    """Load the saved Pipeline once; reload when the file changes (file_stamp = last modified time)."""
    return load_model()


def last_run_text():
    if not ETL_REPORT.exists():
        return "never"
    return datetime.fromtimestamp(ETL_REPORT.stat().st_mtime).strftime("%d %b %Y, %H:%M")


def load_or_stop():
    """Every page needs the report and the clean CSV; show a friendly message if they are missing."""
    report = load_report()
    if report is None or not PROCESSED_CSV.exists():
        ui.page_header("No data yet", "The dashboard fills itself after the first pipeline run.")
        ui.empty_state("Add your API key to the .env file, start the API (run_api.bat), "
                       "then click Run pipeline in the sidebar.")
        st.stop()
    return report, clean_data()


# ---------------------------------------------------------------- sidebar actions (visible on every page)
try:
    settings = get_settings()
    settings_error = None
except ConfigError as exc:
    settings, settings_error = None, str(exc)


def sidebar_actions():
    with st.sidebar:
        st.markdown("**Pipeline**")
        if settings_error:
            st.error(settings_error)
        else:
            st.markdown('<span class="chip ok">API key <b>loaded</b></span>', unsafe_allow_html=True)
        st.caption(f"Last run: {last_run_text()}")

        if st.button("Run pipeline", type="primary", disabled=settings is None,
                     help="Calls the API, cleans, validates and saves the data again.",
                     key="btn_run"):
            try:
                with st.spinner("Extract, transform, validate, load..."):
                    run_etl()
                cached_clean_data.clear()
                st.toast("Pipeline finished", icon="✅")
            except (ExtractError, ConfigError) as exc:
                st.error(f"Pipeline stopped: {exc}")

        if st.button("Train model", disabled=not PROCESSED_CSV.exists(),
                     help="Project 2: split, cross-validated search, test evaluation, save the Pipeline (about 1-2 minutes).",
                     key="btn_train"):
            try:
                with st.spinner("Training: baseline, 90 cross-validated fits, test evaluation... (1-2 minutes)"):
                    train_model()
                cached_model.clear()
                st.toast("Model trained and saved", icon="🤖")
            except (MLError, FileNotFoundError) as exc:
                st.error(f"Training stopped: {exc}")

        if st.button("Reload data", help="Clear the cache and read the CSV again.", key="btn_reload"):
            cached_clean_data.clear()
            st.toast("Data reloaded", icon="🔄")

        st.markdown("**Appearance**")
        st.selectbox("Colour theme", list(ui.ACCENTS), key="accent")

        if PROCESSED_CSV.exists():
            st.markdown("**Export**")
            st.download_button("Download cleaned CSV", PROCESSED_CSV.read_bytes(),
                               file_name=PROCESSED_CSV.name, mime="text/csv", key="dl_clean")
        if ETL_REPORT.exists():
            st.download_button("Download ETL report", ETL_REPORT.read_bytes(),
                               file_name=ETL_REPORT.name, mime="application/json", key="dl_report")


# ================================================================= PAGE 1: Overview
def page_overview():
    report, df = load_or_stop()
    city = f"{df['city'].mode()[0]}, {df['state'].mode()[0]}" if len(df) else "-"
    ui.page_header("House Price Prediction", "Cleaned listings from the API at a glance: prices, sizes and where the market is moving.",
                   [("Market", city, True), ("Listings", f"{len(df):,}", False),
                    ("Last run", last_run_text(), False), ("Run time", f"{report['seconds']} s", False)])

    ui.stepper(report)

    c1, c2, c3, c4, c5 = st.columns(5)
    ui.kpi(c1, "Median price", ui.money(df["price"].median()), f"Mean {ui.money(df['price'].mean())}", accent=True)
    ui.kpi(c2, "Price per sq ft", f"${df['price_per_sqft'].median():,.0f}", "Median")
    ui.kpi(c3, "Typical size", f"{df['square_footage'].median():,.0f} sq ft", f"{df['bedrooms'].median():.0f} bedrooms (median)")
    ui.kpi(c4, "Days on market", f"{df['days_on_market'].median():.0f}", "Median days")
    ui.kpi(c5, "Price outliers", f"{int(df['price_outlier'].sum()):,}", f"{df['price_outlier'].mean() * 100:.1f}% of listings")

    left, right = st.columns(2)
    with left:
        ui.section("How prices are spread", "Most homes sit on the left; a few expensive ones pull the mean up.")
        ui.show(charts.price_histogram(df))
    with right:
        ui.section("Median price by month listed")
        ui.show(charts.monthly_median(df))

    left, right = st.columns(2)
    with left:
        ui.section("Median price by bedrooms", "Only groups with at least 5 listings.")
        ui.show(charts.bar_from_table(charts.median_by(df, "bedrooms", sort_by_key=True), horizontal=False, x_title="Bedrooms"))
    with right:
        ui.section("Most expensive zip codes", "Top 10 by median price, at least 5 listings.")
        ui.show(charts.bar_from_table(charts.median_by(df, "zip_code", top=10), x_title="Zip code"))

    ui.section("Newest listings")
    latest = df.sort_values("listed_date", ascending=False).head(10)
    ui.table(latest[["address", "zip_code", "bedrooms", "bathrooms", "square_footage", "price", "listed_date"]],
             hide_index=True, column_config={
                 "price": st.column_config.NumberColumn("Price", format="$%d"),
                 "square_footage": st.column_config.NumberColumn("Sq ft", format="%d"),
                 "listed_date": st.column_config.DateColumn("Listed", format="DD MMM YYYY")})


# ================================================================= PAGE 2: Pipeline
def page_pipeline():
    report, df = load_or_stop()
    ui.page_header("Pipeline", "Every ETL step with what it did, why, and the row counts. The same report is saved in outputs/etl_report.json.")
    ui.stepper(report)

    tab_extract, tab_transform, tab_validate, tab_load = st.tabs(["Extract", "Transform", "Validate", "Load"])

    # ---- Extract
    with tab_extract:
        ex = report["extract"]
        st.write(f"**Endpoint:** `{ex['endpoint']}`")
        st.write(f"**Source used by the API in this run:** `{ex.get('source_file') or 'unknown'}`")
        st.caption("The API key is sent in a request header and is never shown or saved here.")
        c1, c2, c3, c4 = st.columns(4)
        ui.kpi(c1, "Rows", f"{ex['rows']:,}")
        ui.kpi(c2, "Columns", ex["columns"])
        ui.kpi(c3, "Missing values", f"{ex['missing_values']:,}")
        ui.kpi(c4, "Duplicate ids", f"{ex['duplicate_ids']:,}")

        ui.section("HTTP calls", "Status code of every attempt.")
        ui.table(pd.DataFrame(ex["calls"]), hide_index=True)
        if ex["columns_absent_in_response"]:
            st.warning("Not returned by the API (treated as missing): " + ", ".join(ex["columns_absent_in_response"]))

        with st.expander("Status codes and how the code handles them (etl/extract.py)"):
            st.write("**200** OK, data is read.")
            for code, text in STATUS_HELP.items():
                st.write(f"**{code}** {text} The pipeline stops with this message.")
            st.write("**429** Too many requests. The code waits (Retry-After header, or 2, 4, 8 seconds) and tries again.")
            st.write("**500 / 502 / 503 / 504** Server problem. Same wait-and-retry, up to `max_retries` times.")
        with st.expander("Why is the API key in .env and read with pydantic-settings?"):
            st.write("A key in the code would be uploaded to GitHub and anyone could use (and exhaust) it. "
                     "The .env file is listed in .gitignore, so it stays on this computer. "
                     "pydantic-settings (config.py) reads it into a typed Settings class and fails with a clear "
                     "message if the key is missing.")

        ui.section("Raw data", "First 10 rows from the API.")
        ui.table(pd.DataFrame(ex["sample"]), hide_index=True)
        ui.section("Column types and missing values")
        types = pd.DataFrame({"dtype": ex["dtypes"]})
        types["missing"] = pd.Series(ex["missing_by_column"]).reindex(types.index).fillna(0).astype(int)
        ui.table(types)

    # ---- Transform
    with tab_transform:
        tr = report["transform"]
        c1, c2, c3 = st.columns(3)
        ui.kpi(c1, "Rows before", f"{tr['rows_in']:,}")
        ui.kpi(c2, "Rows after", f"{tr['rows_out']:,}", f"{tr['rows_out'] - tr['rows_in']:+,} rows", accent=True)
        ui.kpi(c3, "Columns", f"{tr['columns_in']} to {tr['columns_out']}")
        ui.section("Cleaning steps", "What was done, why, and the row count before and after.")
        ui.table(pd.DataFrame(tr["log"]), hide_index=True)

    # ---- Validate
    with tab_validate:
        va = report["validate"]
        c1, c2, c3 = st.columns(3)
        ui.kpi(c1, "Checked", f"{va['checked']:,}")
        ui.kpi(c2, "Passed", f"{va['passed']:,}", accent=True)
        ui.kpi(c3, "Rejected", f"{va['failed']:,}")

        ui.section("ListingRecord rules", "Pydantic BaseModel and its Field constraints.")
        ui.table(pd.DataFrame(va["rules"]), hide_index=True)

        ui.section("Rejected records", "With the constraint that failed.")
        if REJECTED_CSV.exists() and va["failed"] > 0:
            ui.table(pd.read_csv(REJECTED_CSV, dtype={"zip_code": str}), hide_index=True)
            st.download_button("Download rejected records", REJECTED_CSV.read_bytes(),
                               file_name=REJECTED_CSV.name, mime="text/csv", key="dl_rejected")
        else:
            st.info("No record was rejected in this run. Use the form below to see a rejection.")

        ui.section("Try the validator", "Change a value and see which constraint fails.")
        base = df.iloc[0].to_dict()
        with st.form("validator_form"):
            a, b, c, d = st.columns(4)
            price = a.number_input("price", value=float(base.get("price", 300000)))
            bedrooms = b.number_input("bedrooms", value=int(base.get("bedrooms", 3)), step=1)
            sqft = c.number_input("square_footage", value=int(base.get("square_footage", 1500)), step=1)
            year = d.number_input("year_built", value=int(base.get("year_built", 2000)), step=1)
            zip_code = a.text_input("zip_code", value=str(base.get("zip_code", "98101")))
            submitted = st.form_submit_button("Validate this record", type="primary")
        if submitted:
            record = {**base, "price": price, "bedrooms": bedrooms, "square_footage": sqft,
                      "year_built": year, "zip_code": zip_code}
            try:
                ListingRecord.model_validate(record)
                st.success("Valid record: all constraints passed.")
            except ValidationError as exc:
                for err in exc.errors():
                    st.error(f"Field `{err['loc'][0]}` failed: {err['msg']} (got {err['input']!r})")

    # ---- Load
    with tab_load:
        lo = report["load"]
        c1, c2 = st.columns(2)
        ui.kpi(c1, "Rows loaded", f"{lo['rows_loaded']:,}", f"data/processed/{lo['csv_file']}", accent=True)
        ui.kpi(c2, "Rows rejected", f"{lo['rows_rejected']:,}", f"data/processed/{lo['rejected_file']}")
        ui.section("How the file is written")
        st.code("valid_df.to_csv(PROCESSED_CSV, index=False)", language="python")
        st.write("- `index=False` keeps pandas' row numbers (0, 1, 2, ...) out of the file, so no extra column appears.")
        st.write("- `to_csv` replaces the old file; and duplicate ids are removed in the transform step. "
                 "So running the pipeline twice does not add duplicates.")
        reloaded = pd.read_csv(PROCESSED_CSV, dtype={"zip_code": str})
        ui.section("Reloaded with pd.read_csv", f"{reloaded.shape[0]:,} rows x {reloaded.shape[1]} columns. First 20 rows:")
        ui.table(reloaded.head(20), hide_index=True)


# ================================================================= PAGE 3: Insights (EDA)
def _eda_figure(name, df, table):
    if name == "q_price_distribution":
        return charts.price_histogram(df)
    if name == "q_size_vs_price":
        return charts.size_vs_price(df)
    if name == "q_type_vs_price":
        return charts.bar_from_table(table, x_title="Property type")
    if name == "q_zip_vs_price":
        return charts.bar_from_table(table, x_title="Zip code")
    if name == "q_bedrooms_vs_price":
        return charts.bar_from_table(table, horizontal=False, x_title="Bedrooms")
    if name == "q_outliers":
        return charts.price_boxplot(df)
    return None


def page_insights():
    report, df = load_or_stop()
    s = data_summary(df)
    ui.page_header("Insights", "Six questions about the market. Each one has a chart, the numbers behind it, and a finding written from those numbers.")
    c1, c2, c3, c4 = st.columns(4)
    ui.kpi(c1, "Rows", f"{s['rows']:,}")
    ui.kpi(c2, "Columns", s["columns"])
    ui.kpi(c3, "Missing values", f"{s['missing']:,}")
    ui.kpi(c4, "Duplicate rows", f"{s['duplicates']:,}")

    results = run_eda(df)
    labels = [r["question"] for r in results]
    chosen = st.pills("Jump to a question", ["All questions"] + labels, default="All questions", key="eda_pick") \
        if hasattr(st, "pills") else "All questions"
    chosen = chosen or "All questions"

    for func, result in zip(EDA_QUESTIONS, results):
        if chosen != "All questions" and result["question"] != chosen:
            continue
        with st.container(border=True):
            st.markdown(f"#### {result['question']}")
            fig = _eda_figure(func.__name__, df, result["table"])
            left, right = st.columns([3, 2])
            with left:
                if fig is not None:
                    ui.show(fig)
            with right:
                ui.table(result["table"])
            ui.finding(result["finding"])


# ================================================================= PAGE 4: Explorer
FILTER_KEYS = ["f_price", "f_sqft", "f_year", "f_beds", "f_baths", "f_zip"]


def reset_filters():
    for key in FILTER_KEYS:
        st.session_state.pop(key, None)


def page_explorer():
    report, df = load_or_stop()
    ui.page_header("Explorer", "Filter the listings, group them with a statistic, and download exactly what you see.")

    p_lo, p_hi = int(df["price"].min()), int(df["price"].max())
    s_lo, s_hi = int(df["square_footage"].min()), int(df["square_footage"].max())
    y_lo, y_hi = int(df["year_built"].min()), int(df["year_built"].max())

    with st.container(border=True):
        a, b, c = st.columns(3)
        price_range = a.slider("Price", p_lo, p_hi, (p_lo, p_hi), step=5000, format="$%d", key="f_price")
        sqft_range = b.slider("Square footage", s_lo, s_hi, (s_lo, s_hi), step=10, key="f_sqft")
        year_range = c.slider("Year built", y_lo, y_hi, (y_lo, y_hi), key="f_year")
        d, e, f = st.columns([2, 1, 2])
        beds = d.multiselect("Bedrooms", sorted(df["bedrooms"].unique()), key="f_beds", placeholder="All")
        min_baths = e.number_input("Min bathrooms", 0.0, float(df["bathrooms"].max()), 0.0, step=0.25, key="f_baths")
        zips = f.multiselect("Zip code", sorted(df["zip_code"].unique()), key="f_zip", placeholder="All")
        st.button("Reset filters", on_click=reset_filters, key="btn_reset")

    filtered = df[df["price"].between(*price_range) & df["square_footage"].between(*sqft_range)
                  & df["year_built"].between(*year_range) & (df["bathrooms"] >= min_baths)]
    code = (f'filtered = df[df["price"].between({price_range[0]}, {price_range[1]})'
            f' & df["square_footage"].between({sqft_range[0]}, {sqft_range[1]})'
            f' & df["year_built"].between({year_range[0]}, {year_range[1]})'
            f' & (df["bathrooms"] >= {min_baths})]')
    if beds:
        filtered = filtered[filtered["bedrooms"].isin(beds)]
        code += f'\nfiltered = filtered[filtered["bedrooms"].isin({beds})]'
    if zips:
        filtered = filtered[filtered["zip_code"].isin(zips)]
        code += f'\nfiltered = filtered[filtered["zip_code"].isin({zips})]'

    if filtered.empty:
        st.warning("No listing matches these filters. Widen a range or click Reset filters.")
        st.stop()

    c1, c2, c3, c4 = st.columns(4)
    ui.kpi(c1, "Matching listings", f"{len(filtered):,}", f"{len(filtered) / len(df) * 100:.0f}% of all", accent=True)
    ui.kpi(c2, "Median price", ui.money(filtered["price"].median()))
    ui.kpi(c3, "Price per sq ft", f"${filtered['price_per_sqft'].median():,.0f}", "Median")
    ui.kpi(c4, "Median size", f"{filtered['square_footage'].median():,.0f} sq ft")

    ui.section("Size vs price", "Each dot is a listing. Hover for details, drag to zoom.")
    ui.show(charts.size_vs_price(filtered, color="bedrooms"))

    ui.section("Group and compare", "Pick what to group by, which column, and which statistic.")
    g1, g2, g3 = st.columns(3)
    group_col = g1.selectbox("Group by", ["bedrooms", "zip_code", "bathrooms", "property_type", "status"])
    value_col = g2.selectbox("Column", ["price", "price_per_sqft", "square_footage", "days_on_market"])
    agg = g3.selectbox("Statistic", ["median", "mean", "count", "min", "max"])
    result = filtered.groupby(group_col)[value_col].agg(agg)
    result = result.sort_index() if group_col in ("bedrooms", "bathrooms") else result.sort_values(ascending=False).head(20)
    code += f'\nfiltered.groupby("{group_col}")["{value_col}"].{agg}().sort_values(ascending=False)'

    left, right = st.columns([3, 2])
    with left:
        ui.show(charts.group_chart(result, agg, value_col, group_col))
    with right:
        ui.table(result.round(2).to_frame(f"{agg} of {value_col}"))
    with st.expander("Show the pandas code for this view"):
        st.code(code, language="python")

    ui.section("Listings", f"{len(filtered):,} rows, most expensive first.")
    shown = filtered.sort_values("price", ascending=False)
    ui.table(shown[["address", "zip_code", "bedrooms", "bathrooms", "square_footage", "year_built",
                    "price", "price_per_sqft", "days_on_market", "listed_date"]],
             hide_index=True, column_config={
                 "price": st.column_config.NumberColumn("Price", format="$%d"),
                 "price_per_sqft": st.column_config.NumberColumn("Price / sq ft", format="$%.0f"),
                 "square_footage": st.column_config.NumberColumn("Sq ft", format="%d"),
                 "year_built": st.column_config.NumberColumn("Year built", format="%d"),
                 "listed_date": st.column_config.DateColumn("Listed", format="DD MMM YYYY")})
    st.download_button("Download these listings (CSV)", shown.to_csv(index=False).encode("utf-8"),
                       file_name="filtered_listings.csv", mime="text/csv", type="primary", key="dl_filtered")


# ================================================================= PAGE 5: Model (Project 2)
def page_model():
    report = load_ml_report()
    if report is None:
        ui.page_header("Model", "Project 2: a scikit-learn Pipeline with cross-validated search and a held-out test set.")
        ui.empty_state("Run the pipeline first (sidebar > Run pipeline), then click Train model in the sidebar. "
                       "Or in the terminal: python main.py train")
        st.stop()
    pr, sp, se, ev = report["problem"], report["split"], report["search"], report["evaluation"]
    ts = ev["test_scores"]
    ui.page_header("Model", "Preprocessing and a gradient-boosting model in ONE Pipeline, tuned with cross-validation, "
                   "scored once on a test set that was locked away at the start.",
                   [("Task", "regression", True), ("Target", pr["target"], False),
                    ("Test MAE", f"${ts['mae']:,.0f}", False), ("Trained", report["trained_at"], False)])

    c1, c2, c3, c4, c5 = st.columns(5)
    ui.kpi(c1, "Test MAE", f"${ts['mae']:,.0f}", "typical error on unseen houses", accent=True)
    ui.kpi(c2, "Test RMSE", f"${ts['rmse']:,.0f}", "punishes big misses")
    ui.kpi(c3, "Test R2", f"{ts['r2']:.3f}", "share of price variation explained")
    ui.kpi(c4, "Baseline MAE", f"${ev['baseline_cv_mae']:,.0f}", "always predict the median")
    ui.kpi(c5, "Better than baseline", f"{ev['improvement_over_baseline_percent']:.0f}%", "test MAE vs baseline")

    t_split, t_pre, t_search, t_test, t_saved, t_viva = st.tabs(
        ["Problem and split", "Preprocessing", "Cross-validated search", "Test evaluation", "Saved model", "Viva sheet"])

    with t_split:
        ui.section("Problem", f"{pr['rows']:,} cleaned listings from Project 1. {pr['task']}.")
        stats = pd.DataFrame({"price": pr["target_stats"]}).round(2)
        a, b = st.columns([2, 3])
        with a:
            ui.table(stats)
        with b:
            ui.finding(f"Prices are right-skewed (skew {pr['target_stats']['skew']:.2f}): a few very expensive houses pull the mean "
                       f"(${pr['target_stats']['mean']:,.0f}) above the median (${pr['target_stats']['median']:,.0f}). "
                       "There are no classes to balance in regression, so the split is stratified on 10 price bands.")
        ui.section("Split first", f"test_size={sp['test_size']}, random_state={sp['random_state']}, stratified on {sp['stratified_on']}. "
                   f"{sp['rows_train']:,} rows train, {sp['rows_test']:,} rows test. The test set is not touched until the very end.")
        st.code("bands = pd.qcut(y, q=10, labels=False)\n"
                "X_train, X_test, y_train, y_test = train_test_split(\n"
                "    X, y, test_size=0.2, random_state=42, stratify=bands)", language="python")
        ui.table(pd.DataFrame(sp["band_balance"]), hide_index=True)
        ui.section("Which columns are inputs?", "The cleaned CSV has more columns than the model uses.")
        left, right = st.columns(2)
        left.write("**Inputs (" + str(len(FEATURES)) + "):** " + ", ".join(f"`{f}`" for f in FEATURES))
        right.write("**Left out and why:**")
        for col, why in EXCLUDED_COLUMNS.items():
            right.write(f"- `{col}`: {why}")

    with t_pre:
        ui.section("ColumnTransformer inside the Pipeline",
                   "Numbers: impute median, then StandardScaler. zip_code: impute most frequent, then OneHotEncoder. Then the model.")
        st.code(inspect.getsource(build_preprocessor), language="python")
        st.write("**Why inside the Pipeline?** The median, mean/std and the zip categories are LEARNED from data. "
                 "Inside GridSearchCV every fold fits them on its own training part only. If they were fitted before the split or before "
                 "the search, the validation fold (and the test set) would influence them: data leakage and a too optimistic score.")
        st.write("`handle_unknown=\"ignore\"` lets the saved model accept a zip code it never saw (all its one-hot columns become 0).")

    with t_search:
        ui.section("Baseline and simple models", "Cross-validation on the training part only.")
        cmp_df = pd.DataFrame(report["comparison"]).rename(columns={"cv_mae": "CV MAE", "cv_rmse": "CV RMSE", "cv_r2": "CV R2"})
        ui.table(cmp_df[["model", "CV MAE", "CV RMSE", "CV R2"]], hide_index=True)
        ui.section("GridSearchCV", f"scoring = {se['scoring']}, {se['folds']} folds (KFold, shuffled, random_state={sp['random_state']}).")
        d1, d2, d3, d4 = st.columns(4)
        ui.kpi(d1, "Combinations", se["combinations"])
        ui.kpi(d2, "Folds", se["folds"])
        ui.kpi(d3, "Total fits", se["total_fits"], f"{se['combinations']} x {se['folds']}, plus 1 final refit", accent=True)
        ui.kpi(d4, "Best CV MAE", f"${se['best_cv_mae']:,.0f}", f"+/- ${se['best_cv_mae_std']:,.0f} between folds")
        st.code("PARAM_GRID = {\n" + "".join(f'    "{k}": {v},\n' for k, v in PARAM_GRID.items()) + "}\n"
                "# step name + double underscore + parameter: 'model__learning_rate' = learning_rate of the step called 'model'",
                language="python")
        ui.finding("Best parameters: " + ", ".join(f"{k.replace('model__', '')} = {v}" for k, v in se["best_params"].items())
                   + f". Best CV MAE ${se['best_cv_mae']:,.0f}, CV RMSE ${se['best_cv_rmse']:,.0f}, CV R2 {se['best_cv_r2']:.3f}.")
        top = pd.DataFrame([{**{"rank": r["rank"]}, **r["params"], "CV MAE": r["cv_mae"], "std": r["cv_mae_std"],
                             "CV RMSE": r["cv_rmse"]} for r in se["top"]])
        ui.table(top, hide_index=True)
        if se.get("params_on_grid_edge"):
            st.info("The best value of " + ", ".join(se["params_on_grid_edge"]) + " is at the edge of its grid: a wider grid could do slightly better.")

    with t_test:
        ui.section("Held-out test set", "Used exactly once, on the final best Pipeline.")
        ui.finding(ev["gap_meaning"])
        left, right = st.columns(2)
        with left:
            ui.section("Actual vs predicted")
            ui.show(charts.actual_vs_predicted(ev["points"]))
        with right:
            ui.section("Residuals", "Residual = actual - predicted.")
            ui.show(charts.residual_histogram(ev["points"]))
        e1, e2, e3 = st.columns(3)
        ui.kpi(e1, "Within 10% of the real price", f"{ts['within_10_percent']:.0f}%", "of test houses")
        ui.kpi(e2, "Within 20% of the real price", f"{ts['within_20_percent']:.0f}%", "of test houses")
        ui.kpi(e3, "Mean error (MAPE)", f"{ts['mape_percent']:.1f}%", "of the real price")
        ui.section("Errors by price band", "Mean residual below 0 = the model predicts too high, above 0 = too low.")
        band_df = pd.DataFrame(ev["by_price_quartile"]).rename(columns={"band": "price band", "mean_residual": "mean residual",
                                                                          "mape_percent": "MAPE %"})
        ui.table(band_df, hide_index=True)
        ui.section("Which inputs matter?", "Computed on a sample of the training part (not the test set).")
        ui.show(charts.importance_bar(report["importance"]))

    with t_saved:
        sm = report["saved_model"]
        ui.section("Saved Pipeline", f"outputs/{sm['file']} (joblib). It contains the imputers, scaler, encoder AND the model.")
        st.code("import joblib, pandas as pd\n"
                f"model = joblib.load('outputs/{sm['file']}')\n"
                "house = pd.DataFrame([{'bedrooms': 3, 'bathrooms': 2.0, 'square_footage': 1800, 'square_footage_above': 1500,\n"
                "                       'lot_size': 5000, 'floors': 1.5, 'waterfront': 0, 'view': 0, 'condition': 3,\n"
                "                       'grade': 7, 'year_built': 1975, 'zip_code': '98103'}])\n"
                "print(model.predict(house))", language="python")
        st.write(f"**Seeds:** random_state={sm['random_state']} for the split, the KFold and the model, so the same CSV gives the same numbers.")
        st.write(f"**Versions:** trained with scikit-learn {sm['sklearn_version']}; requirements.txt lists the libraries. "
                 "A joblib file should be loaded with the same scikit-learn version.")
        st.write("The numbers change when the ETL is run again, because the API gives a new random sample of houses every run.")

    with t_viva:
        ui.section("Sample viva questions", "Answered with the numbers of the last training run.")
        for question, answer in viva_sheet(report):
            with st.expander(question):
                st.write(answer)


# ================================================================= PAGE 6: Predict (Project 2)
def page_predict():
    if not MODEL_PATH.exists() or not PROCESSED_CSV.exists():
        ui.page_header("Predict", "Price of a new house from the saved Pipeline.")
        ui.empty_state("No saved model yet. Run the pipeline, then click Train model in the sidebar.")
        st.stop()
    model = cached_model(MODEL_PATH.stat().st_mtime)
    df = clean_data()
    report = load_ml_report()
    mae = report["evaluation"]["test_scores"]["mae"] if report else None
    ui.page_header("Predict", "The saved Pipeline (joblib) loads here and predicts a house it has never seen. "
                   "Every input is checked with Pydantic first.")

    zips = sorted(df["zip_code"].unique())
    with st.form("predict_form"):
        a, b, c, d = st.columns(4)
        bedrooms = a.number_input("Bedrooms", 0, 20, EXAMPLE_HOUSE["bedrooms"], step=1)
        bathrooms = b.number_input("Bathrooms", 0.0, 20.0, float(EXAMPLE_HOUSE["bathrooms"]), step=0.25)
        floors = c.number_input("Floors", 1.0, 10.0, float(EXAMPLE_HOUSE["floors"]), step=0.5)
        year_built = d.number_input("Year built", 1800, 2030, EXAMPLE_HOUSE["year_built"], step=1)
        e, f, g, h = st.columns(4)
        sqft = e.number_input("Living area (sq ft)", 1, 100000, EXAMPLE_HOUSE["square_footage"], step=50)
        above = f.number_input("Area above ground (sq ft)", 1, 100000, EXAMPLE_HOUSE["square_footage_above"], step=50)
        lot = g.number_input("Lot size (sq ft)", 0, 5000000, EXAMPLE_HOUSE["lot_size"], step=100)
        zip_code = h.selectbox("Zip code", zips, index=zips.index(EXAMPLE_HOUSE["zip_code"]) if EXAMPLE_HOUSE["zip_code"] in zips else 0)
        i, j, k, m = st.columns(4)
        grade = i.number_input("Grade (1-13)", 1, 13, EXAMPLE_HOUSE["grade"], step=1)
        condition = j.number_input("Condition (1-5)", 1, 5, EXAMPLE_HOUSE["condition"], step=1)
        view = k.number_input("View (0-4)", 0, 4, EXAMPLE_HOUSE["view"], step=1)
        waterfront = m.selectbox("Waterfront", [0, 1], format_func=lambda v: "Yes" if v else "No")
        submitted = st.form_submit_button("Predict price", type="primary")

    if submitted:
        house = {"bedrooms": bedrooms, "bathrooms": bathrooms, "square_footage": sqft, "square_footage_above": above,
                 "lot_size": lot, "floors": floors, "waterfront": waterfront, "view": view, "condition": condition,
                 "grade": grade, "year_built": year_built, "zip_code": zip_code}
        try:
            price = predict_one(house, model)
        except MLError as exc:
            st.error(str(exc))
        else:
            c1, c2, c3 = st.columns(3)
            ui.kpi(c1, "Predicted price", f"${price:,.0f}", "from the saved Pipeline", accent=True)
            if mae:
                ui.kpi(c2, "Typical range", f"${max(price - mae, 0):,.0f} to ${price + mae:,.0f}", "prediction +/- test MAE")
            ui.kpi(c3, "Median price of all listings", ui.money(df["price"].median()), "for comparison")
            st.caption("The range is only a rough guide: the model is a little less accurate for very expensive houses.")


# ================================================================= navigation
pages = [
    st.Page(page_overview, title="Overview", icon=":material/dashboard:", url_path="overview", default=True),
    st.Page(page_pipeline, title="Pipeline", icon=":material/account_tree:", url_path="pipeline"),
    st.Page(page_insights, title="Insights", icon=":material/insights:", url_path="insights"),
    st.Page(page_explorer, title="Explorer", icon=":material/travel_explore:", url_path="explorer"),
    st.Page(page_model, title="Model", icon=":material/model_training:", url_path="model"),
    st.Page(page_predict, title="Predict", icon=":material/sell:", url_path="predict"),
]
current = st.navigation(pages)
sidebar_actions()
current.run()

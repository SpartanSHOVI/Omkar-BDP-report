import io
import sys
from typing import List, Optional
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.preprocessing import StandardScaler

# Ensure project root is on sys.path so `import pipeline` and `viz` work.
ROOT = Path(__file__).resolve().parent.parent
root_str = str(ROOT)
if root_str not in sys.path:
    sys.path.insert(0, root_str)

import pipeline
import viz


st.set_page_config(page_title="Stock Preprocessor", layout="wide")


def parse_windows(text: str) -> List[int]:
    try:
        parts = [int(x.strip()) for x in text.split(",") if x.strip()]
        return sorted(set(p for p in parts if p > 0))
    except Exception:
        return [5, 20, 50]


STEPS = [
    "Import Data",
    "Inspect & Clean",
    "Outlier Removal",
    "Feature Engineering",
    "Visualization",
    "Export & Save",
]


def sample_csv_path() -> str:
    p = ROOT / "sample_data" / "sample_stock.csv"
    return str(p)


def ensure_session_state():
    if "raw_df" not in st.session_state:
        st.session_state["raw_df"] = None
    if "stage_df" not in st.session_state:
        st.session_state["stage_df"] = None
    if "step_index" not in st.session_state:
        st.session_state["step_index"] = 0
    # Pipeline options (persist across steps)
    if "pipeline_fill_method" not in st.session_state:
        st.session_state["pipeline_fill_method"] = "ffill"
    if "pipeline_outlier_method" not in st.session_state:
        st.session_state["pipeline_outlier_method"] = "none"
    if "pipeline_iqr_k" not in st.session_state:
        st.session_state["pipeline_iqr_k"] = 1.5
    if "pipeline_drop_na_after" not in st.session_state:
        st.session_state["pipeline_drop_na_after"] = False
    if "pipeline_scale" not in st.session_state:
        st.session_state["pipeline_scale"] = False
    if "pipeline_ma_windows" not in st.session_state:
        st.session_state["pipeline_ma_windows"] = "5,20,50"
    if "pipeline_add_indicators" not in st.session_state:
        st.session_state["pipeline_add_indicators"] = True
    if "pipeline_rsi_period" not in st.session_state:
        st.session_state["pipeline_rsi_period"] = 14
    if "pipeline_n_lags" not in st.session_state:
        st.session_state["pipeline_n_lags"] = 2


def set_step(idx: int):
    # Use a requested_step flag so we modify `step_index` before widgets are
    # instantiated on the next run. Writing `step_index` after the widget with
    # the same key exists raises a StreamlitAPIException.
    req = max(0, min(len(STEPS) - 1, idx))
    st.session_state["requested_step"] = req
    st.experimental_rerun()


def reset_pipeline():
    st.session_state["raw_df"] = None
    st.session_state["stage_df"] = None
    # Request navigation to step 0 on next run to avoid modifying widget keys
    st.session_state["requested_step"] = 0
    st.experimental_rerun()


def apply_inspect_and_clean(df: pd.DataFrame, date_col: Optional[str], fill_method: str) -> pd.DataFrame:
    df2 = df.copy()
    df2 = pipeline._standardize_column_names(df2)
    if date_col is None or date_col == "":
        date_col = pipeline._guess_date_column(df2)
    if date_col and date_col in df2.columns:
        df2[date_col] = pd.to_datetime(df2[date_col], errors="coerce")
        df2 = df2.sort_values(by=date_col).reset_index(drop=True)
    df2 = df2.drop_duplicates()

    numeric_cols = df2.select_dtypes(include=[np.number]).columns.tolist()
    if fill_method == "ffill":
        df2[numeric_cols] = df2[numeric_cols].ffill().bfill()
    elif fill_method == "interpolate":
        df2[numeric_cols] = df2[numeric_cols].interpolate().bfill().ffill()
    elif fill_method == "median":
        df2[numeric_cols] = df2[numeric_cols].fillna(df2[numeric_cols].median())
    else:
        df2[numeric_cols] = df2[numeric_cols].fillna(0)

    return df2


def apply_feature_engineering(df: pd.DataFrame, ma_windows: List[int], rsi_period: int, n_lags: int, scale: bool) -> pd.DataFrame:
    df2 = df.copy()
    if "Close" in df2.columns:
        for w in (ma_windows or [5, 20, 50]):
            df2[f"SMA_{w}"] = df2["Close"].rolling(window=w, min_periods=1).mean()
            df2[f"EMA_{w}"] = df2["Close"].ewm(span=w, adjust=False).mean()
            df2[f"Vol_{w}"] = df2["Close"].pct_change().rolling(window=w, min_periods=1).std()
        df2["Return"] = df2["Close"].pct_change()
        df2["LogReturn"] = np.log(df2["Close"] / df2["Close"].shift(1))
        df2["RSI"] = pipeline.compute_rsi(df2["Close"].fillna(method="ffill"), period=rsi_period)
    for i in range(1, n_lags + 1):
        if "Close" in df2.columns:
            df2[f"Close_lag_{i}"] = df2["Close"].shift(i)
    df2 = df2.dropna().reset_index(drop=True)
    if scale:
        num_cols = df2.select_dtypes(include=[np.number]).columns.tolist()
        if num_cols:
            scaler = StandardScaler()
            df2[num_cols] = scaler.fit_transform(df2[num_cols])
    return df2


def main():
    ensure_session_state()

    # Process any requested navigation before creating widgets. This ensures
    # we assign `step_index` prior to widget instantiation and avoid the
    # StreamlitAPIException about modifying session_state after widget creation.
    if "requested_step" in st.session_state:
        try:
            req = int(st.session_state.get("requested_step"))
            st.session_state["step_index"] = max(0, min(len(STEPS) - 1, req))
        finally:
            try:
                del st.session_state["requested_step"]
            except Exception:
                pass

    st.sidebar.title("Pipeline Flow")
    col_prev, col_next = st.sidebar.columns([1, 1])
    step_idx = st.sidebar.radio("Steps", list(range(len(STEPS))), format_func=lambda i: f"{i+1}. {STEPS[i]}", index=st.session_state["step_index"], key="step_index")
    if col_prev.button("Previous"):
        set_step(step_idx - 1)
    if col_next.button("Next"):
        set_step(step_idx + 1)

    if st.sidebar.button("Reset Pipeline"):
        reset_pipeline()

    # Pipeline settings (persist across pages)
    with st.sidebar.expander("Pipeline Settings", expanded=False):
        fm_options = ["ffill", "interpolate", "median", "zero"]
        fm_index = fm_options.index(st.session_state["pipeline_fill_method"]) if st.session_state["pipeline_fill_method"] in fm_options else 0
        fill_method = st.selectbox("Missing value method", fm_options, index=fm_index)
        st.session_state["pipeline_fill_method"] = fill_method

        outlier_opts = ["none", "iqr"]
        om_index = outlier_opts.index(st.session_state["pipeline_outlier_method"]) if st.session_state["pipeline_outlier_method"] in outlier_opts else 0
        outlier_method = st.selectbox("Outlier removal method", outlier_opts, index=om_index)
        st.session_state["pipeline_outlier_method"] = outlier_method

        iqr_k = st.slider("IQR k", min_value=1.0, max_value=5.0, value=float(st.session_state["pipeline_iqr_k"]))
        st.session_state["pipeline_iqr_k"] = float(iqr_k)

        drop_na_after = st.checkbox("Drop rows with NaN after features", value=st.session_state["pipeline_drop_na_after"])
        st.session_state["pipeline_drop_na_after"] = bool(drop_na_after)

        scale = st.checkbox("Scale numeric features (StandardScaler)", value=st.session_state["pipeline_scale"])
        st.session_state["pipeline_scale"] = bool(scale)

        ma_windows_str = st.text_input("Default MA windows (comma-separated)", value=st.session_state["pipeline_ma_windows"])
        st.session_state["pipeline_ma_windows"] = ma_windows_str

        add_ind = st.checkbox("Add technical indicators (SMA/EMA/RSI)", value=st.session_state["pipeline_add_indicators"])
        st.session_state["pipeline_add_indicators"] = bool(add_ind)

        rsi_period = st.slider("RSI period", min_value=5, max_value=30, value=int(st.session_state["pipeline_rsi_period"]))
        st.session_state["pipeline_rsi_period"] = int(rsi_period)

        n_lags = st.slider("Default lag features", min_value=0, max_value=10, value=int(st.session_state["pipeline_n_lags"]))
        st.session_state["pipeline_n_lags"] = int(n_lags)

    st.title("Stock Market Preprocessing — Pipeline")
    # Inject minimal CSS to improve visuals and support the dark plotly template
    st.markdown(
        """
        <style>
        /* Use a compact, dark background and lighter text */
        .css-18e3th9 { padding-top: 1rem; }
        .reportview-container, .main, header, .block-container { background-color: #0B0D10; color: #E6EEF1; }
        .stButton>button { background-color: #1F2933; color: #E6EEF1; }
        .stSidebar { background-color: #0B0D10; }
        .stDownloadButton>button { background-color: #2F3B45; color: #E6EEF1; }
        </style>
        """,
        unsafe_allow_html=True,
    )

    # Step: Import Data
    if step_idx == 0:
        st.header("Step 1 — Import Data")
        uploaded = st.file_uploader("Upload CSV file", type=["csv"]) 
        use_sample = st.checkbox("Use sample data (provided)", value=True)
        if uploaded is not None:
            try:
                df = pipeline.load_csv(uploaded)
                st.session_state["raw_df"] = df
                st.session_state["stage_df"] = df.copy()
                st.success("Loaded CSV from upload")
            except Exception as e:
                st.error(f"Failed to load uploaded CSV: {e}")
        elif use_sample:
            try:
                sample_path = sample_csv_path()
                df = pipeline.load_csv(sample_path)
                st.session_state["raw_df"] = df
                st.session_state["stage_df"] = df.copy()
                st.info("Loaded sample data")
            except Exception as e:
                st.error(f"Failed to load sample: {e}")

        if st.session_state["raw_df"] is not None:
            st.subheader("Raw Data Preview")
            st.dataframe(st.session_state["raw_df"].head(200))
            st.markdown("**Quick stats**")
            st.write(st.session_state["raw_df"].shape)
            st.write(st.session_state["raw_df"].dtypes)

        if st.button("Go to Inspect & Clean"):
            set_step(1)

    # Step: Inspect & Clean
    elif step_idx == 1:
        st.header("Step 2 — Inspect & Clean")
        if st.session_state["raw_df"] is None:
            st.warning("Import data on the 'Import Data' step first.")
        else:
            df = st.session_state["raw_df"].copy()
            guessed = pipeline._guess_date_column(df)
            cols = df.columns.tolist()
            date_col = st.selectbox("Date column (optional)", options=[""] + cols, index=0)
            if guessed and date_col == "":
                st.info(f"Suggested date column: {guessed}")
            fm_opts = ["ffill", "interpolate", "median", "zero"]
            try:
                fm_index = fm_opts.index(st.session_state["pipeline_fill_method"]) if st.session_state["pipeline_fill_method"] in fm_opts else 0
            except Exception:
                fm_index = 0
            fill_method = st.selectbox("Missing value method", fm_opts, index=fm_index)
            if st.button("Apply Inspect & Clean (Preview)"):
                cleaned = apply_inspect_and_clean(df, date_col if date_col else None, fill_method)
                st.session_state["stage_df"] = cleaned
                st.session_state["pipeline_fill_method"] = fill_method
                st.success("Applied basic cleaning (preview)")
            if st.session_state["stage_df"] is not None:
                st.subheader("Preview after cleaning")
                st.dataframe(st.session_state["stage_df"].head(200))
                st.markdown("**Missing counts**")
                st.write(st.session_state["stage_df"].isna().sum())
        if st.button("Go to Outlier Removal"):
            set_step(2)

    # Step: Outlier Removal
    elif step_idx == 2:
        st.header("Step 3 — Outlier Removal")
        if st.session_state["stage_df"] is None:
            st.warning("Prepare data on the previous steps first.")
        else:
            df = st.session_state["stage_df"].copy()
            numeric = df.select_dtypes(include=[np.number]).columns.tolist()
            cols = st.multiselect("Select numeric columns to use for outlier detection", options=numeric, default=numeric)
            outlier_opts = ["none", "iqr"]
            try:
                om_index = outlier_opts.index(st.session_state["pipeline_outlier_method"]) if st.session_state["pipeline_outlier_method"] in outlier_opts else 0
            except Exception:
                om_index = 0
            outlier_method = st.selectbox("Outlier method", outlier_opts, index=om_index)
            iqr_k = st.slider("IQR k", min_value=1.0, max_value=5.0, value=float(st.session_state["pipeline_iqr_k"]))

            if st.button("Apply Outlier Removal"):
                st.session_state["pipeline_outlier_method"] = outlier_method
                st.session_state["pipeline_iqr_k"] = float(iqr_k)
                if outlier_method == "iqr":
                    new_df = pipeline.remove_outliers_iqr(df, cols=cols if cols else None, k=iqr_k)
                    st.session_state["stage_df"] = new_df
                    st.success("Outliers removed (IQR)")
                else:
                    st.info("No outlier removal applied (method=none)")
            if st.session_state["stage_df"] is not None:
                st.subheader("Preview after outlier removal")
                st.dataframe(st.session_state["stage_df"].head(200))
                st.write("Rows remaining:", st.session_state["stage_df"].shape[0])
        if st.button("Go to Feature Engineering"):
            set_step(3)

    # Step: Feature Engineering
    elif step_idx == 3:
        st.header("Step 4 — Feature Engineering")
        if st.session_state["stage_df"] is None:
            st.warning("Prepare data on the previous steps first.")
        else:
            df = st.session_state["stage_df"].copy()
            ma_default = st.session_state.get("pipeline_ma_windows", "5,20,50")
            ma_windows_str = st.text_input("Moving average windows (comma-separated)", value=ma_default)
            ma_windows = parse_windows(ma_windows_str)
            rsi_default = int(st.session_state.get("pipeline_rsi_period", 14))
            rsi_period = st.slider("RSI period", min_value=5, max_value=30, value=rsi_default)
            n_lags_default = int(st.session_state.get("pipeline_n_lags", 2))
            n_lags = st.slider("Number of lag features", min_value=0, max_value=10, value=n_lags_default)
            scale_default = bool(st.session_state.get("pipeline_scale", False))
            scale = st.checkbox("Scale numeric features (StandardScaler)", value=scale_default)
            if st.button("Apply Feature Engineering"):
                st.session_state["pipeline_ma_windows"] = ma_windows_str
                st.session_state["pipeline_rsi_period"] = int(rsi_period)
                st.session_state["pipeline_n_lags"] = int(n_lags)
                st.session_state["pipeline_scale"] = bool(scale)
                new_df = apply_feature_engineering(df, ma_windows, rsi_period, n_lags, scale)
                st.session_state["stage_df"] = new_df
                st.success("Features added")
            if st.session_state["stage_df"] is not None:
                st.subheader("Preview after feature engineering")
                st.dataframe(st.session_state["stage_df"].head(200))
        if st.button("Go to Visualization"):
            set_step(4)

    # Step: Visualization
    elif step_idx == 4:
        st.header("Step 5 — Visualization")
        if st.session_state["stage_df"] is None:
            st.warning("Prepare data on the previous steps first.")
        else:
            cleaned = st.session_state["stage_df"].copy()
            cleaned = pipeline._standardize_column_names(cleaned)
            available = [
                "Price & Moving Averages",
                "Candlestick",
                "Volume",
                "Returns Distribution",
                "Correlation Heatmap",
                "RSI",
                "MACD",
                "Bollinger Bands",
                "Cumulative Returns",
                "Drawdown",
                "Rolling Volatility",
                "ACF (Returns)",
                "Missing Values Heatmap",
                "Scatter Matrix",
            ]
            selected = st.multiselect("Select visualizations", options=available, default=["Price & Moving Averages", "Candlestick", "Volume"])
            for name in selected:
                with st.expander(name, expanded=True):
                    try:
                        if name == "Price & Moving Averages":
                            st.plotly_chart(viz.plot_close_with_ma(cleaned, ma_windows=parse_windows(st.session_state.get("pipeline_ma_windows", "5,20,50"))), use_container_width=True, key=name)
                        elif name == "Candlestick":
                            st.plotly_chart(viz.plot_candlestick(cleaned), use_container_width=True, key=name)
                        elif name == "Volume":
                            st.plotly_chart(viz.plot_volume(cleaned), use_container_width=True, key=name)
                        elif name == "Returns Distribution":
                            st.plotly_chart(viz.plot_returns_hist(cleaned), use_container_width=True, key=name)
                        elif name == "Correlation Heatmap":
                            st.plotly_chart(viz.plot_correlation_heatmap(cleaned), use_container_width=True, key=name)
                        elif name == "RSI":
                            st.plotly_chart(viz.plot_rsi(cleaned), use_container_width=True, key=name)
                        elif name == "MACD":
                            st.plotly_chart(viz.plot_macd(cleaned), use_container_width=True, key=name)
                        elif name == "Bollinger Bands":
                            st.plotly_chart(viz.plot_bollinger_bands(cleaned), use_container_width=True, key=name)
                        elif name == "Cumulative Returns":
                            st.plotly_chart(viz.plot_cumulative_returns(cleaned), use_container_width=True, key=name)
                        elif name == "Drawdown":
                            st.plotly_chart(viz.plot_drawdown(cleaned), use_container_width=True, key=name)
                        elif name == "Rolling Volatility":
                            st.plotly_chart(viz.plot_rolling_volatility(cleaned), use_container_width=True, key=name)
                        elif name == "ACF (Returns)":
                            st.plotly_chart(viz.plot_acf(cleaned), use_container_width=True, key=name)
                        elif name == "Missing Values Heatmap":
                            st.plotly_chart(viz.plot_missing_heatmap(cleaned), use_container_width=True, key=name)
                        elif name == "Scatter Matrix":
                            st.plotly_chart(viz.plot_scatter_matrix(cleaned), use_container_width=True, key=name)
                    except Exception as e:
                        st.error(f"Visualization failed: {e}")
        if st.button("Go to Export & Save"):
            set_step(5)

    # Step: Export & Save
    elif step_idx == 5:
        st.header("Step 6 — Export & Save")
        if st.session_state["stage_df"] is None:
            st.warning("No processed data available. Complete previous steps first.")
        else:
            final = st.session_state["stage_df"]
            st.subheader("Final preview")
            st.dataframe(final.head(200))
            csv = final.to_csv(index=False).encode("utf-8")
            st.download_button(label="Download cleaned CSV", data=csv, file_name="cleaned_stock.csv", mime="text/csv")
            if st.button("Run full pipeline from raw data (overwrite final)"):
                if st.session_state["raw_df"] is None:
                    st.warning("No raw data to run full pipeline on.")
                else:
                    opts = {
                        "fill_method": st.session_state.get("pipeline_fill_method", "ffill"),
                        "outlier_method": st.session_state.get("pipeline_outlier_method", "none"),
                        "iqr_k": float(st.session_state.get("pipeline_iqr_k", 1.5)),
                        "ma_windows": parse_windows(st.session_state.get("pipeline_ma_windows", "5,20,50")),
                        "add_indicators": bool(st.session_state.get("pipeline_add_indicators", True)),
                        "rsi_period": int(st.session_state.get("pipeline_rsi_period", 14)),
                        "n_lags": int(st.session_state.get("pipeline_n_lags", 0)),
                        "drop_na_after": bool(st.session_state.get("pipeline_drop_na_after", False)),
                        "scale": bool(st.session_state.get("pipeline_scale", False)),
                    }
                    try:
                        full = pipeline.preprocess(st.session_state["raw_df"], **opts)
                        st.session_state["stage_df"] = full
                        st.success("Ran full pipeline and updated final dataset.")
                    except Exception as e:
                        st.error(f"Failed to run full pipeline: {e}")


if __name__ == "__main__":
    main()

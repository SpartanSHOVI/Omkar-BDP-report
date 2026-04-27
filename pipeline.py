import io
from typing import List, Optional

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


def load_csv(source, parse_dates: bool = True, date_col: Optional[str] = None) -> pd.DataFrame:
    """Load CSV from path or file-like object into a DataFrame."""
    if hasattr(source, "read"):
        df = pd.read_csv(source)
    else:
        df = pd.read_csv(str(source))

    if parse_dates:
        if date_col:
            try:
                df[date_col] = pd.to_datetime(df[date_col])
            except Exception:
                pass
        else:
            # try to auto-detect a date-like column
            for c in df.columns:
                if c.lower() in ("date", "datetime", "time", "timestamp"):
                    try:
                        df[c] = pd.to_datetime(df[c])
                        break
                    except Exception:
                        continue
    return df


def _guess_date_column(df: pd.DataFrame) -> Optional[str]:
    for c in df.columns:
        if c.lower() in ("date", "datetime", "time", "timestamp"):
            return c
    return None


def _clean_numeric_strings(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col in df.columns:
        if df[col].dtype == 'object':
            if col.lower() in ("date", "datetime", "time", "timestamp"):
                continue
            
            s = df[col].astype(str).str.replace(',', '', regex=False)
            
            multiplier = pd.Series(1.0, index=s.index)
            has_m = s.str.contains(r'[Mm]$', na=False, regex=True)
            has_k = s.str.contains(r'[Kk]$', na=False, regex=True)
            has_b = s.str.contains(r'[Bb]$', na=False, regex=True)
            
            multiplier[has_k] = 1e3
            multiplier[has_m] = 1e6
            multiplier[has_b] = 1e9
            
            s = s.str.replace(r'[KkMmBb%]$', '', regex=True)
            
            num = pd.to_numeric(s, errors='coerce')
            
            non_null_original = df[col].notna().sum()
            if non_null_original > 0 and (num.notna().sum() / non_null_original) > 0.5:
                df[col] = num * multiplier
                
    return df


def _standardize_column_names(df: pd.DataFrame) -> pd.DataFrame:
    df = _clean_numeric_strings(df)
    # Strip whitespace from column names first
    cols = {c: c.strip() for c in df.columns}
    df = df.rename(columns=cols)

    mapping = {}
    for c in df.columns:
        cl = str(c).strip().lower()
        # Normalize by removing punctuation/whitespace so variants like 'Vol.', 'Vol',
        # 'volume' all map to the same token 'vol'. Similarly 'Change %' -> 'change'.
        cl_norm = "".join(ch for ch in cl if ch.isalnum())

        if any(tok in cl_norm for tok in ("date", "datetime", "time", "timestamp")):
            mapping[c] = "Date"
        elif cl_norm in ("open", "o"):
            mapping[c] = "Open"
        elif cl_norm in ("high", "h"):
            mapping[c] = "High"
        elif cl_norm in ("low", "l"):
            mapping[c] = "Low"
        elif cl_norm in ("close", "c", "price", "last") or cl_norm.endswith("close"):
            # Treat 'Price' and variants as the close price
            mapping[c] = "Close"
        elif cl_norm in ("adjclose", "adj_close", "adjclose"):
            mapping[c] = "Adj Close"
        elif cl_norm in ("volume", "vol", "v"):
            mapping[c] = "Volume"
    return df.rename(columns=mapping)


def compute_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    up = delta.clip(lower=0)
    down = -1 * delta.clip(upper=0)
    # Use min_periods=1 so RSI produces values early and preserves rows
    ma_up = up.rolling(window=period, min_periods=1).mean()
    ma_down = down.rolling(window=period, min_periods=1).mean()
    rs = ma_up / ma_down.replace({0: np.nan})
    rsi = 100 - (100 / (1 + rs))
    return rsi


def remove_outliers_iqr(df: pd.DataFrame, cols: Optional[List[str]] = None, k: float = 1.5) -> pd.DataFrame:
    if cols is None:
        cols = df.select_dtypes(include=[np.number]).columns.tolist()
    dfc = df.copy()
    mask = pd.Series(True, index=dfc.index)
    for c in cols:
        if c not in dfc.columns:
            continue
        q1 = dfc[c].quantile(0.25)
        q3 = dfc[c].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - k * iqr
        upper = q3 + k * iqr
        mask &= (dfc[c] >= lower) & (dfc[c] <= upper)
    return dfc.loc[mask]


def preprocess(
    df: pd.DataFrame,
    date_col: Optional[str] = None,
    fill_method: str = "ffill",
    outlier_method: str = "none",
    iqr_k: float = 1.5,
    ma_windows: Optional[List[int]] = None,
    add_indicators: bool = True,
    rsi_period: int = 14,
    n_lags: int = 0,
    drop_na_after: bool = False,
    scale: bool = False,
) -> pd.DataFrame:
    """Run a standard stock-market preprocessing pipeline on a DataFrame.

    Key steps:
    - parse and sort date
    - standardize column names
    - handle missing values
    - remove outliers (IQR)
    - add simple technical indicators and lag features
    - optional scaling
    """
    df = df.copy()
    if date_col is None:
        date_col = _guess_date_column(df)
    if date_col is not None and date_col in df.columns:
        df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
        df = df.sort_values(by=date_col).reset_index(drop=True)
    df = _standardize_column_names(df)

    # drop non-informative rows
    df = df.drop_duplicates()

    # ensure numeric columns exist
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

    # Fill missing values
    if fill_method == "ffill":
        df[numeric_cols] = df[numeric_cols].ffill().bfill()
    elif fill_method == "interpolate":
        df[numeric_cols] = df[numeric_cols].interpolate().bfill().ffill()
    elif fill_method == "median":
        df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())
    else:
        df[numeric_cols] = df[numeric_cols].fillna(0)

    # Remove rows with missing date if present
    if "Date" in df.columns:
        df = df.dropna(subset=["Date"])

    # Remove outliers
    if outlier_method == "iqr":
        df = remove_outliers_iqr(df, cols=numeric_cols, k=iqr_k)

    # Indicators
    if add_indicators and "Close" in df.columns:
        if ma_windows is None:
            ma_windows = [5, 20, 50]
        for w in ma_windows:
            df[f"SMA_{w}"] = df["Close"].rolling(window=w, min_periods=1).mean()
            df[f"EMA_{w}"] = df["Close"].ewm(span=w, adjust=False).mean()
            df[f"Vol_{w}"] = df["Close"].pct_change().rolling(window=w, min_periods=1).std()

        df["Return"] = df["Close"].pct_change()
        df["LogReturn"] = np.log(df["Close"] / df["Close"].shift(1))
        df["RSI"] = compute_rsi(df["Close"].ffill(), period=rsi_period)

    # Lag features
    for i in range(1, n_lags + 1):
        if "Close" in df.columns:
            df[f"Close_lag_{i}"] = df["Close"].shift(i)

    # Drop or conservatively fill NaNs introduced by rolling / shifting
    if drop_na_after:
        df = df.dropna().reset_index(drop=True)
    else:
        # Preserve rows: fill common indicator NaNs conservatively
        # Fill returns/log returns missing with 0
        if "Return" in df.columns:
            df["Return"] = df["Return"].fillna(0)
        if "LogReturn" in df.columns:
            df["LogReturn"] = df["LogReturn"].fillna(0)

        # Fill volatility features with 0 where undefined
        for c in list(df.columns):
            if str(c).startswith("Vol_"):
                df[c] = df[c].fillna(0)

        # Fill RSI by carrying forward/backward then a neutral value
        if "RSI" in df.columns:
            df["RSI"] = df["RSI"].ffill().bfill().fillna(50)

        # Fill lag features by backfilling then forward-filling to preserve rows
        for c in list(df.columns):
            if str(c).startswith("Close_lag_"):
                df[c] = df[c].bfill().ffill()

    # Scaling
    if scale:
        num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if num_cols:
            scaler = StandardScaler()
            df[num_cols] = scaler.fit_transform(df[num_cols])

    return df


def save_csv(df: pd.DataFrame, path: str) -> None:
    df.to_csv(path, index=False)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Preprocess stock CSV")
    parser.add_argument("input", help="Input CSV path")
    parser.add_argument("output", help="Output CSV path for cleaned data")
    args = parser.parse_args()
    df = load_csv(args.input)
    cleaned = preprocess(df)
    save_csv(cleaned, args.output)

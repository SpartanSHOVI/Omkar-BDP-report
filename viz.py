from __future__ import annotations
from typing import List, Optional

import numpy as np
import pandas as pd
try:
    import plotly.express as px
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    HAVE_PLOTLY = True
except Exception:
    px = None
    go = None
    make_subplots = None
    HAVE_PLOTLY = False

import plotly.io as pio

if HAVE_PLOTLY:
    try:
        # Define a reusable dark template for consistent chart styling across the app
        pio.templates["stock_dark"] = go.layout.Template(
            layout=go.Layout(
                paper_bgcolor="#0B0D10",
                plot_bgcolor="#0B0D10",
                font=dict(color="#E6EEF1", family="Inter, Arial, sans-serif"),
                colorway=["#FF6B6B", "#4ECDC4", "#FFA500", "#6A5ACD", "#C7F464", "#556270"],
                xaxis=dict(gridcolor="rgba(255,255,255,0.03)", zerolinecolor="rgba(255,255,255,0.03)"),
                yaxis=dict(gridcolor="rgba(255,255,255,0.03)", zerolinecolor="rgba(255,255,255,0.03)"),
                legend=dict(bgcolor="rgba(0,0,0,0)")
            )
        )
        pio.templates.default = "stock_dark"
    except Exception:
        # Fallback silently if template creation fails
        pass

try:
    from statsmodels.tsa.stattools import acf as sm_acf
    HAVE_STATSMODELS = True
except Exception:
    HAVE_STATSMODELS = False


def _ensure_date_index(df: pd.DataFrame, date_col: str = "Date"):
    if date_col in df.columns:
        try:
            df[date_col] = pd.to_datetime(df[date_col])
        except Exception:
            pass
    return df


def compute_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    up = delta.clip(lower=0)
    down = -1 * delta.clip(upper=0)
    ma_up = up.rolling(window=period, min_periods=period).mean()
    ma_down = down.rolling(window=period, min_periods=period).mean()
    rs = ma_up / ma_down
    rsi = 100 - (100 / (1 + rs))
    return rsi


def compute_macd(series: pd.Series, short: int = 12, long: int = 26, signal: int = 9):
    ema_short = series.ewm(span=short, adjust=False).mean()
    ema_long = series.ewm(span=long, adjust=False).mean()
    macd = ema_short - ema_long
    signal_line = macd.ewm(span=signal, adjust=False).mean()
    hist = macd - signal_line
    return macd, signal_line, hist


def compute_bollinger(series: pd.Series, window: int = 20, n_std: float = 2.0):
    sma = series.rolling(window=window, min_periods=1).mean()
    std = series.rolling(window=window, min_periods=1).std()
    upper = sma + n_std * std
    lower = sma - n_std * std
    return sma, upper, lower


def plot_candlestick(df: pd.DataFrame, date_col: str = "Date", add_bbands: bool = False) -> go.Figure:
    if not HAVE_PLOTLY:
        raise ImportError("plotly is required for visualization functions. Install it with `pip install plotly`.")
    df = _ensure_date_index(df, date_col)
    fig = go.Figure(
        data=[
            go.Candlestick(
                x=df[date_col],
                open=df["Open"],
                high=df["High"],
                low=df["Low"],
                close=df["Close"],
                name="candlestick",
            )
        ]
    )
    if add_bbands and "Close" in df.columns:
        mid, upper, lower = compute_bollinger(df["Close"])
        fig.add_trace(go.Scatter(x=df[date_col], y=upper, line=dict(color="rgba(255,0,0,0.4)"), name="BB Upper"))
        fig.add_trace(go.Scatter(x=df[date_col], y=lower, line=dict(color="rgba(0,0,255,0.4)"), name="BB Lower", fill="tonexty"))
    fig.update_layout(xaxis_rangeslider_visible=False, height=600)
    return fig


def plot_close_with_ma(df: pd.DataFrame, ma_windows: Optional[List[int]] = None, date_col: str = "Date", add_bbands: bool = False) -> go.Figure:
    if not HAVE_PLOTLY:
        raise ImportError("plotly is required for visualization functions. Install it with `pip install plotly`.")
    df = _ensure_date_index(df, date_col)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df[date_col], y=df["Close"], mode="lines", name="Close"))
    if ma_windows:
        for w in ma_windows:
            col = f"SMA_{w}"
            if col in df.columns:
                fig.add_trace(go.Scatter(x=df[date_col], y=df[col], mode="lines", name=col))
    if add_bbands and "Close" in df.columns:
        mid, upper, lower = compute_bollinger(df["Close"])
        fig.add_trace(go.Scatter(x=df[date_col], y=upper, line=dict(color="rgba(255,0,0,0.4)"), name="BB Upper"))
        fig.add_trace(go.Scatter(x=df[date_col], y=lower, line=dict(color="rgba(0,0,255,0.4)"), name="BB Lower", fill="tonexty"))
    fig.update_layout(height=500)
    return fig


def plot_volume(df: pd.DataFrame, date_col: str = "Date") -> go.Figure:
    if not HAVE_PLOTLY:
        raise ImportError("plotly is required for visualization functions. Install it with `pip install plotly`.")
    df = _ensure_date_index(df, date_col)
    fig = px.bar(df, x=date_col, y="Volume", title="Volume")
    fig.update_layout(height=300)
    return fig


def plot_returns_hist(df: pd.DataFrame) -> go.Figure:
    if not HAVE_PLOTLY:
        raise ImportError("plotly is required for visualization functions. Install it with `pip install plotly`.")
    if "Return" not in df.columns and "LogReturn" in df.columns:
        x = df["LogReturn"].dropna()
    elif "Return" in df.columns:
        x = df["Return"].dropna()
    elif "Close" in df.columns:
        x = df["Close"].pct_change().dropna()
    else:
        x = pd.Series(dtype=float)
    fig = px.histogram(x=x, nbins=60, title="Returns Distribution")
    fig.update_layout(height=350)
    return fig


def plot_correlation_heatmap(df: pd.DataFrame) -> go.Figure:
    if not HAVE_PLOTLY:
        raise ImportError("plotly is required for visualization functions. Install it with `pip install plotly`.")
    num = df.select_dtypes(include=["number"]).dropna(axis=1, how="all")
    corr = num.corr()
    fig = px.imshow(corr, text_auto=True, aspect="auto", title="Correlation Heatmap")
    fig.update_layout(height=500)
    return fig


def plot_rsi(df: pd.DataFrame, date_col: str = "Date", rsi_col: Optional[str] = None, period: int = 14) -> go.Figure:
    if not HAVE_PLOTLY:
        raise ImportError("plotly is required for visualization functions. Install it with `pip install plotly`.")
    df = _ensure_date_index(df, date_col)
    if rsi_col and rsi_col in df.columns:
        rsi = df[rsi_col]
    elif "Close" in df.columns:
        rsi = compute_rsi(df["Close"].ffill(), period=period)
    else:
        rsi = pd.Series(dtype=float)
    x = df[date_col]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=rsi, name="RSI", line=dict(color="purple")))
    if len(x) > 0:
        fig.add_trace(go.Scatter(x=[x.iloc[0], x.iloc[-1]], y=[70, 70], name="Overbought", line=dict(dash="dash", color="red")))
        fig.add_trace(go.Scatter(x=[x.iloc[0], x.iloc[-1]], y=[30, 30], name="Oversold", line=dict(dash="dash", color="green")))
    fig.update_layout(title="RSI", height=300)
    return fig


def plot_macd(df: pd.DataFrame, date_col: str = "Date", short: int = 12, long: int = 26, signal: int = 9) -> go.Figure:
    if not HAVE_PLOTLY:
        raise ImportError("plotly is required for visualization functions. Install it with `pip install plotly`.")
    df = _ensure_date_index(df, date_col)
    if "Close" not in df.columns:
        return go.Figure()
    macd, sig, hist = compute_macd(df["Close"].ffill(), short=short, long=long, signal=signal)
    x = df[date_col]
    fig = go.Figure()
    fig.add_trace(go.Bar(x=x, y=hist, name="MACD Hist", marker_color=["green" if v >= 0 else "red" for v in hist.fillna(0)]))
    fig.add_trace(go.Scatter(x=x, y=macd, name="MACD", line=dict(color="blue")))
    fig.add_trace(go.Scatter(x=x, y=sig, name="Signal", line=dict(color="orange")))
    fig.update_layout(title="MACD", height=350)
    return fig


def plot_bollinger_bands(df: pd.DataFrame, date_col: str = "Date", window: int = 20, n_std: float = 2.0) -> go.Figure:
    if not HAVE_PLOTLY:
        raise ImportError("plotly is required for visualization functions. Install it with `pip install plotly`.")
    df = _ensure_date_index(df, date_col)
    if "Close" not in df.columns:
        return go.Figure()
    mid, upper, lower = compute_bollinger(df["Close"].ffill(), window=window, n_std=n_std)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df[date_col], y=df["Close"], mode="lines", name="Close"))
    fig.add_trace(go.Scatter(x=df[date_col], y=upper, line=dict(color="rgba(255,0,0,0.4)"), name="BB Upper"))
    fig.add_trace(go.Scatter(x=df[date_col], y=lower, line=dict(color="rgba(0,0,255,0.4)"), name="BB Lower", fill="tonexty"))
    fig.update_layout(title=f"Bollinger Bands (window={window})", height=450)
    return fig


def plot_cumulative_returns(df: pd.DataFrame, date_col: str = "Date") -> go.Figure:
    if not HAVE_PLOTLY:
        raise ImportError("plotly is required for visualization functions. Install it with `pip install plotly`.")
    df = _ensure_date_index(df, date_col)
    if "Return" in df.columns:
        returns = df["Return"].fillna(0)
    elif "Close" in df.columns:
        returns = df["Close"].pct_change().fillna(0)
    else:
        returns = pd.Series(dtype=float)
    cum = (1 + returns).cumprod() - 1
    fig = px.line(x=df[date_col], y=cum, title="Cumulative Returns")
    fig.update_layout(height=350)
    return fig


def plot_drawdown(df: pd.DataFrame, date_col: str = "Date") -> go.Figure:
    if not HAVE_PLOTLY:
        raise ImportError("plotly is required for visualization functions. Install it with `pip install plotly`.")
    df = _ensure_date_index(df, date_col)
    if "Return" in df.columns:
        returns = df["Return"].fillna(0)
    elif "Close" in df.columns:
        returns = df["Close"].pct_change().fillna(0)
    else:
        returns = pd.Series(dtype=float)
    cum = (1 + returns).cumprod()
    peak = cum.cummax()
    drawdown = cum / peak - 1
    fig = px.area(x=df[date_col], y=drawdown, title="Drawdown")
    fig.update_layout(height=300)
    return fig


def plot_rolling_volatility(df: pd.DataFrame, date_col: str = "Date", window: int = 21, annualize: bool = True) -> go.Figure:
    if not HAVE_PLOTLY:
        raise ImportError("plotly is required for visualization functions. Install it with `pip install plotly`.")
    df = _ensure_date_index(df, date_col)
    if "Return" in df.columns:
        returns = df["Return"].fillna(0)
    elif "Close" in df.columns:
        returns = df["Close"].pct_change().fillna(0)
    else:
        returns = pd.Series(dtype=float)
    vol = returns.rolling(window=window).std()
    if annualize:
        vol = vol * np.sqrt(252)
    fig = px.line(x=df[date_col], y=vol, title=f"Rolling Volatility (window={window})")
    fig.update_layout(height=350)
    return fig


def plot_acf(df: pd.DataFrame, date_col: str = "Date", nlags: int = 40) -> go.Figure:
    if not HAVE_PLOTLY:
        raise ImportError("plotly is required for visualization functions. Install it with `pip install plotly`.")
    df = _ensure_date_index(df, date_col)
    if "Return" in df.columns:
        series = df["Return"].dropna()
    elif "Close" in df.columns:
        series = df["Close"].pct_change().dropna()
    else:
        series = pd.Series(dtype=float)
    if len(series) == 0:
        return go.Figure()
    if HAVE_STATSMODELS:
        acf_vals = sm_acf(series, nlags=nlags, fft=False)
    else:
        acf_vals = [series.autocorr(lag=i) for i in range(nlags + 1)]
    lags = list(range(len(acf_vals)))
    fig = px.bar(x=lags, y=acf_vals, labels={"x": "Lag", "y": "ACF"}, title="Autocorrelation (ACF)")
    fig.update_layout(height=350)
    return fig


def plot_missing_heatmap(df: pd.DataFrame, max_rows: int = 500) -> go.Figure:
    if not HAVE_PLOTLY:
        raise ImportError("plotly is required for visualization functions. Install it with `pip install plotly`.")
    sample = df if len(df) <= max_rows else df.head(max_rows)
    mask = sample.isna().T.astype(int)
    fig = px.imshow(mask, aspect="auto", labels=dict(x="Index", y="Columns", color="Missing"), title="Missing Values Heatmap")
    fig.update_layout(height=400)
    return fig


def plot_scatter_matrix(df: pd.DataFrame, cols: Optional[List[str]] = None) -> go.Figure:
    if not HAVE_PLOTLY:
        raise ImportError("plotly is required for visualization functions. Install it with `pip install plotly`.")
    if cols is None:
        cols = df.select_dtypes(include=["number"]).columns.tolist()
    if not cols:
        return go.Figure()
    fig = px.scatter_matrix(df[cols], dimensions=cols)
    fig.update_layout(height=800)
    return fig


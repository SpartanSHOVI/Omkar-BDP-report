import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pipeline
import viz

def main():
    sample = ROOT / "sample_data" / "sample_stock.csv"
    print("Loading sample:", sample)
    df = pipeline.load_csv(str(sample))
    print("Raw shape:", df.shape)

    cleaned = pipeline.preprocess(df, n_lags=2, add_indicators=True)
    print("Cleaned shape:", cleaned.shape)

    # Call each viz function to ensure no exceptions
    figs = []
    try:
        figs.append(viz.plot_close_with_ma(cleaned))
        figs.append(viz.plot_candlestick(cleaned))
        figs.append(viz.plot_volume(cleaned))
        figs.append(viz.plot_returns_hist(cleaned))
        figs.append(viz.plot_correlation_heatmap(cleaned))
        figs.append(viz.plot_rsi(cleaned))
        figs.append(viz.plot_macd(cleaned))
        figs.append(viz.plot_bollinger_bands(cleaned))
        figs.append(viz.plot_cumulative_returns(cleaned))
        figs.append(viz.plot_drawdown(cleaned))
        figs.append(viz.plot_rolling_volatility(cleaned))
        figs.append(viz.plot_acf(cleaned))
        figs.append(viz.plot_missing_heatmap(cleaned))
        figs.append(viz.plot_scatter_matrix(cleaned))
        print("All visualization functions returned figures:", len(figs))
    except Exception as e:
        print("Visualization failed:", e)

if __name__ == '__main__':
    main()

# Stock Market Preprocessing Pipeline

This project provides a complete data preprocessing pipeline for stock market CSVs, plus an interactive Streamlit UI to run the pipeline and visualize results. It also includes a FigJam UI diagram (generated separately) describing the user flow.

Getting started

1. Create a virtual environment and install requirements:

```bash
python -m venv .venv
source .venv/bin/activate   # (Windows: .venv\Scripts\activate)
pip install -r requirements.txt
```

2. Run the Streamlit app:

```bash
streamlit run app/streamlit_app.py
```

What is included

- `pipeline.py` — preprocessing functions: load CSV, clean, remove outliers, add indicators, save cleaned file.
- `viz.py` — Plotly visualization helpers (candlestick, moving averages, volume, returns, correlation heatmap).
- `app/streamlit_app.py` — Interactive UI: upload CSV, tune pipeline options, run, visualize, and export cleaned CSV.
- `sample_data/sample_stock.csv` — small sample dataset to try the pipeline.
- `requirements.txt` — Python dependencies.

Next steps

- Open the included FigJam/UI diagram link (provided after generation) for the UI layout and tweak the design in Figma.
- If you want a React/Flask frontend instead of Streamlit, I can scaffold that next.

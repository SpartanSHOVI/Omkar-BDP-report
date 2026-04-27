import pipeline, pandas as pd
p = r"Apple Stock Price History.csv"
raw = pd.read_csv(p)
print('before:', list(raw.columns))
df = pipeline.load_csv(p)
print('loaded cols:', list(df.columns))
std = pipeline._standardize_column_names(df)
print('standardized:', list(std.columns))
print('sample row:', std.head(1).to_dict())

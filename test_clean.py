import pandas as pd
import numpy as np

df = pd.read_csv('Reliance Industries Stock Price History.csv')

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

cleaned = _clean_numeric_strings(df)
print(cleaned.dtypes)
print(cleaned.head(2))

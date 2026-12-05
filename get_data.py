# Run once to (re)download the raw data. The notebook reads data/market.csv, so it never needs Yahoo.
import yfinance as yf, pandas as pd

TICKERS = {"^SP500TR": "sp500tr", "^VIX": "vix", "^IRX": "irx"}
cols = {}
for t, name in TICKERS.items():
    d = yf.download(t, start="1990-01-01", end="2025-12-01", progress=False, auto_adjust=False)
    cols[name] = d["Close"].iloc[:, 0]
df = pd.DataFrame(cols)  # outer join on dates; the notebook does the aligning
df.index.name = "date"
df.to_csv("data/market.csv", float_format="%.6f")
print(df.shape, df.index.min().date(), df.index.max().date())

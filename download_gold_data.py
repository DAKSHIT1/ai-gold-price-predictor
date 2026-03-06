import yfinance as yf
import pandas as pd

# download gold data
data = yf.download("GC=F", interval="15m", period="60d")

# save data to csv
data.to_csv("gold_data.csv")

print(data.head())

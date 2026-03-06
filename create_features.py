import pandas as pd

# load dataset with levels
df = pd.read_csv("gold_levels.csv")

# convert columns to numeric
cols = ["Close","U1","L1"]
for c in cols:
    df[c] = pd.to_numeric(df[c], errors="coerce")

# distance from levels
df["dist_U1"] = df["Close"] - df["U1"]
df["dist_L1"] = df["Close"] - df["L1"]

# price momentum
df["momentum"] = df["Close"].pct_change()

# volatility
df["volatility"] = df["momentum"].rolling(10).std()

# create prediction target
df["future_price"] = df["Close"].shift(-10)
df["target"] = (df["future_price"] > df["Close"]).astype(int)

# save dataset
df.to_csv("gold_features.csv")

print(df[["Close","dist_U1","dist_L1","momentum","volatility","target"]].head())

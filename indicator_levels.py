import pandas as pd
import numpy as np

# load gold data
df = pd.read_csv("gold_data.csv")

# convert open column to number
df["Open"] = pd.to_numeric(df["Open"], errors="coerce")

# use open price
period_open = df["Open"]

scale_factor = 1000

# replicate pine logic
calc_open = period_open * scale_factor

sqrt_open = np.sqrt(calc_open)

sqrt_trunc = np.floor(sqrt_open)

sqrt_plus_two = sqrt_trunc + 2

squared_result = sqrt_plus_two ** 2

diff = squared_result - calc_open

price_diff = (diff * 4) / scale_factor

# create levels
df["U1"] = period_open + price_diff
df["U2"] = period_open + price_diff * 2
df["U3"] = period_open + price_diff * 3
df["U4"] = period_open + price_diff * 4

df["L1"] = period_open - price_diff
df["L2"] = period_open - price_diff * 2
df["L3"] = period_open - price_diff * 3
df["L4"] = period_open - price_diff * 4

# save file
df.to_csv("gold_levels.csv")

print(df[["Open","U1","U2","L1","L2"]].head())

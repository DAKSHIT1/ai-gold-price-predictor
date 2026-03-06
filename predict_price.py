import pandas as pd
import joblib

# load saved model
model = joblib.load("gold_model.pkl")

# load feature dataset
df = pd.read_csv("gold_features.csv")
df = df.dropna()

features = ["dist_U1","dist_L1","momentum","volatility"]

# latest candle
latest = df[features].iloc[-1:]

prediction = model.predict(latest)
probability = model.predict_proba(latest)

print("Prediction:", prediction)
print("UP probability:", probability[0][1])
print("DOWN probability:", probability[0][0])

import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier

df = pd.read_csv("gold_features.csv")
df = df.dropna()

features = ["dist_U1","dist_L1","momentum","volatility"]

X = df[features]
y = df["target"]

model = RandomForestClassifier(n_estimators=100)
model.fit(X,y)

joblib.dump(model,"gold_model.pkl")

print("Model saved successfully")

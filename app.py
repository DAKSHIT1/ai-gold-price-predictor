import streamlit as st
import pandas as pd
import joblib

st.title("Gold AI Predictor")

model = joblib.load("gold_model.pkl")

df = pd.read_csv("gold_features.csv")
df = df.dropna()

features = ["dist_U1","dist_L1","momentum","volatility"]

latest = df[features].iloc[-1:]

prediction = model.predict(latest)
probability = model.predict_proba(latest)

st.metric("UP Probability", round(probability[0][1],2))
st.metric("DOWN Probability", round(probability[0][0],2))

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

# load dataset
df = pd.read_csv("gold_features.csv")

# remove rows with NaN
df = df.dropna()

# features used by AI
features = ["dist_U1","dist_L1","momentum","volatility"]

X = df[features]
y = df["target"]

# split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# create model
model = RandomForestClassifier(n_estimators=100)

# train model
model.fit(X_train, y_train)

# test accuracy
accuracy = model.score(X_test, y_test)

print("Model Accuracy:", accuracy)

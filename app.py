import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import joblib
import os

# Train model only if not saved
if not os.path.exists("model.pkl"):
    data = {
        "price": [0.01, 0.5, 2, 0.002, 5],
        "volume": [100, 10000, 50000, 50, 100000],
        "market_cap": [500, 20000, 100000, 100, 500000],
        "label": [1, 0, 0, 1, 0]
    }

    df = pd.DataFrame(data)
    X = df[["price", "volume", "market_cap"]]
    y = df["label"]

    model = RandomForestClassifier()
    model.fit(X, y)

    joblib.dump(model, "model.pkl")

# Load model
model = joblib.load("model.pkl")

# Test prediction
new_data = pd.DataFrame([[0.003, 80, 300]], 
                        columns=["price", "volume", "market_cap"])

prediction = model.predict(new_data)

print("Fake Cryptocurrency" if prediction[0] == 1 else "Real Crypto")
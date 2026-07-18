import streamlit as st
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

# ------------------------------
# Sample Dataset
# ------------------------------
data = {
    "whitepaper": [1, 0, 1, 0, 1],
    "team_verified": [1, 0, 1, 0, 1],
    "github_activity": [1, 0, 1, 0, 1],
    "market_volume": [1000000, 500, 2000000, 300, 1500000],
    "is_fake": [0, 1, 0, 1, 0]
}

df = pd.DataFrame(data)

X = df.drop("is_fake", axis=1)
y = df["is_fake"]

model = RandomForestClassifier()
model.fit(X, y)

# ------------------------------
# Streamlit UI
# ------------------------------
st.set_page_config(page_title="Crypto Detector", layout="centered")

st.title("🚨 Fake Cryptocurrency Detection")
st.markdown("### 🔍 Enter details below:")

# Inputs
whitepaper = st.selectbox("Whitepaper Available?", ["Yes", "No"])
team_verified = st.selectbox("Team Verified?", ["Yes", "No"])
github_activity = st.selectbox("GitHub Active?", ["Yes", "No"])
market_volume = st.number_input("Market Volume", min_value=0)

# Convert inputs
whitepaper = 1 if whitepaper == "Yes" else 0
team_verified = 1 if team_verified == "Yes" else 0
github_activity = 1 if github_activity == "Yes" else 0

# Button
if st.button("🚀 Check Cryptocurrency"):

    input_data = [[whitepaper, team_verified, github_activity, market_volume]]
    prediction = model.predict(input_data)[0]

    st.markdown("---")
    st.subheader("📊 Result:")

    if prediction == 1:
        st.markdown(
            "<h1 style='color:red; text-align:center;'>⚠️ FAKE CRYPTOCURRENCY</h1>",
            unsafe_allow_html=True
        )
        st.error("This project looks suspicious. Invest carefully!")

    else:
        st.markdown(
            "<h1 style='color:green; text-align:center;'>✅ GENUINE CRYPTOCURRENCY</h1>",
            unsafe_allow_html=True
        )
        st.success("This project seems trustworthy.")

    # Show input summary
    st.markdown("### 📋 Your Input Summary:")
    st.write({
        "Whitepaper": "Yes" if whitepaper else "No",
        "Team Verified": "Yes" if team_verified else "No",
        "GitHub Activity": "Yes" if github_activity else "No",
        "Market Volume": market_volume
    })
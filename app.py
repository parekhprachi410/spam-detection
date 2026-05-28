import streamlit as st
import numpy as np
import joblib

st.markdown(
"""
<style>
.stButton>button{
background-color:#ff4b4b;
color:white;
border-radius:10px;
width:100%;
height:50px;
font-size:18px;
}
</style>
""",
unsafe_allow_html=True
)

# LOAD MODEL
model = joblib.load("spam_model.pkl")

st.set_page_config(
    page_title="Spam Detector",
    page_icon="📩",
    layout="centered"
)

st.title("📩 Spam Detector App")

st.write(
    "Predict whether a message is SPAM or NOT SPAM."
)

# USER INPUTS

num_links = st.number_input(
    "Number of Links",
    min_value=0,
    value=0
)

num_words = st.number_input(
    "Number of Words",
    min_value=0,
    value=50
)

has_offer = st.selectbox(
    "Contains Offer?",
    [0,1]
)

sender_score = st.slider(
    "Sender Score",
    0.0,
    1.0,
    0.5
)

all_caps = st.selectbox(
    "Uses ALL CAPS?",
    [0,1]
)

# PREDICTION BUTTON

if st.button("Detect Spam"):

    data = np.array([[
        num_links,
        num_words,
        has_offer,
        sender_score,
        all_caps
    ]])

    prediction = model.predict(data)[0]

    probability = model.predict_proba(data)[0][1]

    st.subheader("Result")

    if prediction == 1:

        st.error("🚨 SPAM DETECTED")

    else:

        st.success("✅ LEGIT MESSAGE")

    st.write(
        f"Spam Probability: **{probability*100:.2f}%**"
    )
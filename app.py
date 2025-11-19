import streamlit as st
import pickle
import numpy as np

st.set_page_config(page_title="Fake News Classifier", layout="wide")
st.title("News Article: Fake vs Real")

# Load model and vectorizer
try:
    with open("news_fake_real_model.pkl", "rb") as f:
        vectorizer, model = pickle.load(f)
    st.success("Model loaded successfully! ✔️")
except Exception as e:
    st.error(f"ERROR: Could not load model — {e}")
    st.stop()

# Input box
text = st.text_area("Paste the article text here:", height=300)

# Clean input
def clean_text(t):
    return t.lower().strip()

if st.button("Predict"):
    if not text.strip():
        st.warning("Please paste some text.")
    else:
        clean_input = clean_text(text)

        # Transform to vector
        X_vec = vectorizer.transform([clean_input])

        # Prediction
        pred = model.predict(X_vec)[0]

        # Instead of predict_proba → use decision_function
        score = model.decision_function(X_vec)[0]

        # Convert decision_function score to confidence (0–100)
        confidence = 1 / (1 + np.exp(-abs(score)))  

        label = "REAL" if pred == 1 else "FAKE"

        st.subheader(f"Prediction: **{label}**")
        st.write(f"Confidence Score: **{confidence*100:.2f}%**")

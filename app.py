import streamlit as st
import joblib
from pathlib import Path

import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# nltk.download("stopwords")
# nltk.download("wordnet")
# nltk.download("omw-1.4")

lemmatizer = WordNetLemmatizer()

def clean_text(text):
    text = text.lower()

    text = text.translate(
        str.maketrans("", "", string.punctuation)
    )


    text = re.sub(r"\s+", " ", text).strip()

    words = text.split()

    words = [
        word
        for word in words
        if word not in stopwords.words("english")
    ]

    words = [
        lemmatizer.lemmatize(word)
        for word in words
    ]

    return " ".join(words)

BASE_DIR = Path(__file__).resolve().parent

st.set_page_config(page_title="Spam Detector", page_icon="🛡️", layout="centered")


@st.cache_resource
def load_artifacts():
    model = joblib.load(BASE_DIR / "spam_detector.pkl")
    vectorizer = joblib.load(BASE_DIR / "tfidf_vectorizer.pkl")
    return model, vectorizer


model, vectorizer = load_artifacts()

st.title("🛡️ Spam Detector")
st.write("Paste a message below to check whether it's spam or not.")

message = st.text_area("Message", height=150, placeholder="Type or paste an email/SMS message here...")

col1, col2 = st.columns([1, 3])
with col1:
    check_clicked = st.button("Check", type="primary", use_container_width=True)

if check_clicked:
    if not message.strip():
        st.warning("Please enter a message first.")
    else:
        cleaned_message = clean_text(message)

        features = vectorizer.transform([cleaned_message])
        prediction = model.predict(features)[0]

        is_spam = str(prediction).lower() in ("1", "spam", "true")

        proba = None
        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(features)[0]
            classes = list(model.classes_)
            spam_index = None
            for idx, cls in enumerate(classes):
                if str(cls).lower() in ("1", "spam", "true"):
                    spam_index = idx
                    break
            if spam_index is None:
                spam_index = int(prediction) if str(prediction).isdigit() else classes.index(prediction)
            proba = probabilities[spam_index]

        st.divider()
        if is_spam:
            st.error("🚨 This message looks like **SPAM**.")
        else:
            st.success("✅ This message looks like **NOT SPAM** (ham).")

        if proba is not None:
            st.metric("Spam probability", f"{proba * 100:.1f}%")
            st.progress(min(max(proba, 0.0), 1.0))

st.divider()
st.caption("Model: spam_detector.pkl · Vectorizer: tfidf_vectorizer.pkl")

import re
import html
from pathlib import Path

import joblib
import streamlit as st
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS


MODELS = Path(__file__).resolve().parent.parent / "models"

STOP_WORDS = set(ENGLISH_STOP_WORDS)


def clean_text(text):

    text = html.unescape(str(text)).lower()
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\\d+", " ", text)
    text = re.sub(r"[^a-z\\s]", " ", text)
    tokens = [word for word in text.split() if word not in STOP_WORDS]
    return " ".join(tokens)


@st.cache_resource
def load_part_c():
    prep = joblib.load(MODELS / "part_c_vectorizer.joblib")
    logreg = joblib.load(MODELS / "part_c_logreg.joblib")
    svm = joblib.load(MODELS / "part_c_svm.joblib")
    return prep, logreg, svm


def show_tab_c():
    prep, logreg, svm = load_part_c()
    vectorizer = prep["vectorizer"]

    st.subheader("SMS spam detection")
    st.write("Type an English message and press Classify. The saved models are loaded, not retrained.")

    text = st.text_area("Message", value="", height=150)

    if st.button("Classify message", key="predict_c"):
        if not text.strip():
            st.warning("Please type a message first.")
            return

        cleaned = clean_text(text)
        if not cleaned:
            st.warning("After cleaning, no words are left, so the result is not meaningful.")


        x = vectorizer.transform([cleaned])

        lr_label = logreg["model"].predict(x)[0]
        svm_label = svm["model"].predict(x)[0]

        spam_index = list(logreg["model"].classes_).index("spam")
        spam_prob = logreg["model"].predict_proba(x)[0][spam_index]
        svm_score = svm["model"].decision_function(x)[0]

        col1, col2 = st.columns(2)
        col1.metric("Logistic Regression", lr_label.upper())
        col1.caption("Spam probability: " + format(spam_prob, ".1%"))
        col2.metric("Linear SVM", svm_label.upper())
        col2.caption("Decision score: " + format(svm_score, ".2f") + " (above 0 means spam)")

        st.caption("Cleaned text used by the models: " + cleaned)
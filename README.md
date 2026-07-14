# Spam Detector

A Streamlit web app that classifies text messages as **spam** or **ham** using a TF-IDF vectorizer and a Logistic Regression model.

## Model Performance

Accuracy: **97.7%**

```
              precision    recall  f1-score   support

         ham       0.99      0.98      0.98       903
        spam       0.87      0.91      0.89       131

    accuracy                           0.97      1034
   macro avg       0.93      0.94      0.94      1034
weighted avg       0.97      0.97      0.97      1034
```

## Project Structure

```
spam_detector/
├── app.py                  # Streamlit UI
├── spam_detector.pkl       # Trained LogisticRegression model (joblib)
├── tfidf_vectorizer.pkl    # Fitted TfidfVectorizer (joblib)
├── requirements.txt
└── README.md
```

## Setup

```bash
pip install -r requirements.txt
python -c "import nltk; nltk.download('stopwords'); nltk.download('wordnet'); nltk.download('omw-1.4')"
```

## Run

```bash
streamlit run app.py
```

Then open the local URL Streamlit prints (usually http://localhost:8501), paste a message into the text box, and click **Check** to see the prediction and spam probability.

## How it works

1. Input text is lowercased, stripped of punctuation, and cleaned of stopwords/lemmatized (`clean_text` in `app.py`).
2. The cleaned text is transformed into TF-IDF features with `tfidf_vectorizer.pkl`.
3. `spam_detector.pkl` (Logistic Regression) predicts the label and, via `predict_proba`, a spam probability shown in the UI.

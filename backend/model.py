import pandas as pd, numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier
from sklearn.metrics import classification_report, accuracy_score
import joblib

df = pd.read_csv("C:/Users/aravi/OneDrive/Desktop/sentiment_analyis/backend/uber_reviews_translated.csv")

# --- auto-label with TextBlob (English sentiment) ---
# --- auto-label with TextBlob (English sentiment) ---
from textblob import TextBlob

def tb_sentiment_label(text):
    text = str(text)  # ensure it's a string
    pol = TextBlob(text).sentiment.polarity
    if pol > 0.1: 
        return "positive"
    elif pol < -0.1: 
        return "negative"
    else: 
        return "neutral"

# Drop rows where 'translated' is missing or empty
df = df.dropna(subset=['translated']).reset_index(drop=True)
df = df[df['translated'].str.strip() != ""].reset_index(drop=True)

df['label'] = df['translated'].apply(tb_sentiment_label)


# --- train/test split ---
X = df['translated']
y = df['label']

label_encoder = LabelEncoder()
y_enc = label_encoder.fit_transform(y)

X_train, X_test, y_train, y_test = train_test_split(
    X, y_enc, test_size=0.2, random_state=42, stratify=y_enc
)

# --- vectorize ---
vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1,2))
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec  = vectorizer.transform(X_test)

# --- train XGBoost ---
xgb_model = XGBClassifier(use_label_encoder=False, eval_metric="mlogloss", random_state=42)
xgb_model.fit(X_train_vec, y_train)

# --- evaluate ---
y_pred = xgb_model.predict(X_test_vec)
print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred, target_names=label_encoder.classes_))

# --- save artifacts ---
joblib.dump(xgb_model, "xgb_model.pkl")
joblib.dump(vectorizer, "vectorizer.pkl")
joblib.dump(label_encoder, "label_encoder.pkl")
print("✅ Model, vectorizer, and label encoder saved.")


import joblib
from deep_translator import GoogleTranslator

# Load saved artifacts
xgb_model = joblib.load("xgb_model.pkl")
vectorizer = joblib.load("vectorizer.pkl")
label_encoder = joblib.load("label_encoder.pkl")

translator = GoogleTranslator(source="auto", target="en")

def predict_sentiment(text: str) -> str:
    # Translate to English (works for any language)
    text_en = translator.translate(text)

    # Vectorize
    vec = vectorizer.transform([text_en])

    # Predict
    pred = xgb_model.predict(vec)[0]

    # Decode label
    return label_encoder.inverse_transform([pred])[0]

# ---------------------------
# 🔥 Test single-line inputs
# ---------------------------
samples = [
    "Driver was late and rude. Terrible experience.",  # English
    "El viaje fue excelente, el conductor muy amable.", # Spanish
    "Le chauffeur était en retard mais poli.",          # French
    "Die Fahrt war schrecklich, sehr unhöflicher Fahrer.", # German
    "மிகவும் நல்ல அனுபவம், நன்றி Uber!"               # Tamil
]

for s in samples:
    print(f"{s} → {predict_sentiment(s)}")

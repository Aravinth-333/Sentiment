from fastapi import FastAPI
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
import joblib
from deep_translator import GoogleTranslator
import numpy as np

# Load saved artifacts
xgb_model = joblib.load("xgb_model.pkl")
vectorizer = joblib.load("vectorizer.pkl")
label_encoder = joblib.load("label_encoder.pkl")

translator = GoogleTranslator(source="auto", target="en")

app = FastAPI()

# Enable CORS for frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # or your frontend URL
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class TextRequest(BaseModel):
    text: str

@app.post("/predict")
def predict_sentiment(request: TextRequest):
    text = request.text
    # Translate to English
    try:
        text_en = translator.translate(text)
    except:
        text_en = text  # fallback if translation fails

    # Vectorize
    vec = vectorizer.transform([text_en])

    # Predict probabilities
    probs = xgb_model.predict_proba(vec)[0]  # shape: (num_classes,)
    # Get predicted class
    pred_index = np.argmax(probs)
    sentiment = label_encoder.inverse_transform([pred_index])[0]

    # Map classes to probabilities
    class_probs = dict(zip(label_encoder.classes_, probs.round(2).tolist()))

    return {
        "text": text,
        "sentiment": sentiment,
        "probabilities": class_probs
    }

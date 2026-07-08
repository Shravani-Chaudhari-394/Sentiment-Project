"""
FASTAPI APP: SERVE THE SENTIMENT MODEL AS A WEB API
------------------------------------------------------
This file loads the trained model + tokenizer (created by 3_train_model.py)
and exposes a simple HTTP API so anyone can send review text and get
back a predicted sentiment.

Run locally with:
    uvicorn app.main:app --reload --host 0.0.0.0 --port 8000

Then open http://localhost:8000/docs to try it interactively.
"""

import pickle
import re

import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel
import nltk
from nltk.corpus import stopwords
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

# ---------------------------------------------------------
# 1. LOAD MODEL + TOKENIZER + CONFIG (done ONCE at startup, not per request)
# ---------------------------------------------------------
nltk.download("stopwords", quiet=True)
STOP_WORDS = set(stopwords.words("english"))

model = load_model("model/sentiment_model.h5")

with open("model/tokenizer.pkl", "rb") as f:
    tokenizer = pickle.load(f)

with open("model/config.pkl", "rb") as f:
    config = pickle.load(f)

MAX_LEN = config["max_len"]
LABELS = config["labels"]  # ["Negative", "Neutral", "Positive"]

# ---------------------------------------------------------
# 2. TEXT CLEANING FUNCTION
# ---------------------------------------------------------
# IMPORTANT: this must match the cleaning logic used during training
# (see 2_data_cleaning_preprocessing.py) so the model sees text in the
# same format it was trained on.
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    words = [w for w in text.split() if w not in STOP_WORDS]
    return " ".join(words)


# ---------------------------------------------------------
# 3. DEFINE REQUEST / RESPONSE SCHEMAS
# ---------------------------------------------------------
# Pydantic models describe exactly what JSON shape the API expects,
# and FastAPI uses this to auto-validate incoming requests.
class ReviewRequest(BaseModel):
    review_text: str


class SentimentResponse(BaseModel):
    review_text: str
    cleaned_text: str
    sentiment: str
    confidence: float
    probabilities: dict


# ---------------------------------------------------------
# 4. CREATE THE FASTAPI APP
# ---------------------------------------------------------
app = FastAPI(
    title="Amazon Review Sentiment Analysis API",
    description="Predicts whether a review is Negative, Neutral, or Positive.",
    version="1.0.0",
)


@app.get("/")
def root():
    """Simple health-check endpoint."""
    return {"message": "Sentiment Analysis API is running. Visit /docs to try it."}


@app.post("/predict", response_model=SentimentResponse)
def predict_sentiment(request: ReviewRequest):
    """
    Takes raw review text and returns the predicted sentiment.

    Example request body:
        {"review_text": "This product is amazing, I loved it!"}
    """
    # Step 1: clean the incoming text exactly like training data was cleaned
    cleaned = clean_text(request.review_text)

    # Step 2: convert words -> integer sequence using the SAME tokenizer
    # that was fit during training
    sequence = tokenizer.texts_to_sequences([cleaned])

    # Step 3: pad the sequence to the same length used during training
    padded = pad_sequences(sequence, maxlen=MAX_LEN, padding="post", truncating="post")

    # Step 4: run the model to get probabilities for each class
    probabilities = model.predict(padded, verbose=0)[0]

    # Step 5: pick the class with the highest probability
    predicted_index = int(np.argmax(probabilities))
    predicted_label = LABELS[predicted_index]
    confidence = float(probabilities[predicted_index])

    return SentimentResponse(
        review_text=request.review_text,
        cleaned_text=cleaned,
        sentiment=predicted_label,
        confidence=round(confidence, 4),
        probabilities={
            LABELS[i]: round(float(p), 4) for i, p in enumerate(probabilities)
        },
    )

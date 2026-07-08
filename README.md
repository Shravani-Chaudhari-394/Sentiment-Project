# Amazon Reviews Sentiment Analysis (Beginner-Friendly NLP Project)

This project trains a **Bidirectional LSTM** neural network to classify Amazon
reviews as **Negative**, **Neutral**, or **Positive**, and serves predictions
through a **FastAPI** web API that can be packaged with **Docker**.

Every script is heavily commented so you can follow exactly what's happening
and why, step by step.

---

## 1. Project Structure

```
sentiment_project/
│
├── data/
│   └── Amazon_Reviews.csv          # Your raw dataset
│
├── model/                          # Created after training (Step 3)
│   ├── sentiment_model.h5          # Trained Keras model
│   ├── tokenizer.pkl               # Fitted tokenizer (word -> number mapping)
│   └── config.pkl                  # Settings used during training (max_len, labels)
│
├── app/
│   ├── __init__.py
│   └── main.py                     # FastAPI app that serves predictions
│
├── 1_data_loading_eda.py           # Step 1: Load data + explore it
├── 2_data_cleaning_preprocessing.py# Step 2: Clean text + create sentiment labels
├── 3_train_model.py                # Step 3: Tokenize, pad, train, evaluate, save
│
├── requirements.txt                # Python dependencies
├── Dockerfile                      # Container definition for the API
├── .dockerignore
└── README.md                       # This file
```

---

## 2. How the Pipeline Works (Run in Order)

### Step 1 — `1_data_loading_eda.py`
Loads `data/Amazon_Reviews.csv` with Pandas and explores it:
- Shows row/column counts, sample rows, and missing values
- Extracts the star rating from text like `"Rated 1 out of 5 stars"` just to
  plot a distribution chart
- Plots and saves two charts: rating distribution and review length
  distribution (`eda_rating_distribution.png`, `eda_review_length.png`)

**Why:** You should always look at your data before touching it. This tells
you the class balance (are there way more 1-star than 5-star reviews?) and
typical review length (which informs the padding length we pick in Step 3).

Run:
```bash
python 1_data_loading_eda.py
```

---

### Step 2 — `2_data_cleaning_preprocessing.py`
This does three jobs:

1. **Cleans the data** — drops rows with missing `Rating` or `Review Text`.
2. **Converts Rating → Sentiment** — turns the text rating into a number
   (1-5), then buckets it into 3 classes:
   - 1-2 stars → **Negative (0)**
   - 3 stars → **Neutral (1)**
   - 4-5 stars → **Positive (2)**
3. **Cleans the review text** using NLTK:
   - Lowercases everything
   - Removes HTML tags, URLs, punctuation, and numbers
   - Removes English stopwords (e.g. "the", "is", "a") using NLTK's stopword list

The result is saved to `data/clean_reviews.csv`, which Step 3 uses directly.

**Why:** Neural networks work with clean, consistent numeric-ready text.
This is where 90% of the "hard part" of NLP happens in real projects.

Run:
```bash
python 2_data_cleaning_preprocessing.py
```

---

### Step 3 — `3_train_model.py`
This is the core machine learning script. It:

1. **Splits data** into train (80%) and test (20%) sets, stratified so all
   three sentiment classes are represented proportionally in both sets.
2. **Tokenization** — uses Keras's `Tokenizer` to convert words into integer
   IDs (e.g. `"good"` → `45`), learned only from the training set.
3. **Padding** — uses `pad_sequences` so every review becomes exactly 100
   tokens long (short reviews get zero-padded, long ones get truncated).
4. **Builds a Bidirectional LSTM model**:
   - `Embedding` layer: turns word IDs into dense vectors of meaning
   - `Bidirectional(LSTM)`: reads each review forward AND backward, so it
     understands context better than a plain one-directional LSTM
   - `Dropout` layers: randomly disable neurons during training to prevent
     overfitting
   - `Dense(3, softmax)`: outputs a probability for each of the 3 sentiment
     classes
5. **Trains** the model with `EarlyStopping` (stops automatically if the
   model stops improving, so you don't overfit or waste time).
6. **Evaluates** on the untouched test set — prints accuracy, a full
   classification report (precision/recall/F1 per class), and a confusion
   matrix.
7. **Saves** three files to `model/`:
   - `sentiment_model.h5` — the trained neural network
   - `tokenizer.pkl` — the fitted tokenizer (needed to process new text
     the exact same way at prediction time)
   - `config.pkl` — settings like `max_len` and label names, so the API
     uses identical preprocessing settings

Run:
```bash
python 3_train_model.py
```

> ⏱️ Training time depends on your machine. With ~21,000 reviews and 8
> epochs, expect a few minutes on CPU.

---

## 3. Running the API

Once `model/` contains the trained files, start the FastAPI server:

```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

Open your browser to **http://localhost:8000/docs** — this gives you an
interactive Swagger UI to test the API without writing any code.

### `app/main.py` explained
- Loads the saved model, tokenizer, and config **once** when the server
  starts (not on every request — that would be slow).
- Defines a `clean_text()` function that is **identical** to the one used
  during training, so new reviews are processed the same way the model
  learned from.
- Exposes two endpoints:
  - `GET /` — health check, confirms the API is alive
  - `POST /predict` — send `{"review_text": "your review here"}` and get
    back the predicted sentiment, confidence score, and full probability
    breakdown for all 3 classes.

Example request:
```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{"review_text": "This product is amazing, fast delivery too!"}'
```

Example response:
```json
{
  "review_text": "This product is amazing, fast delivery too!",
  "cleaned_text": "product amazing fast delivery",
  "sentiment": "Positive",
  "confidence": 0.9123,
  "probabilities": {
    "Negative": 0.021,
    "Neutral": 0.0667,
    "Positive": 0.9123
  }
}
```

---

## 4. Running with Docker

The `Dockerfile` packages the API (not the training scripts) into a
portable container, so anyone can run it without installing Python or any
dependencies locally.

### Build the image
```bash
docker build -t sentiment-api .
```

### Run the container
```bash
docker run -p 8000:8000 sentiment-api
```

Then visit **http://localhost:8000/docs** just like before.

### `Dockerfile` explained
- Starts from a lightweight `python:3.10-slim` base image
- Installs build tools needed by some Python packages
- Copies `requirements.txt` first and installs dependencies — this lets
  Docker cache this layer, so if you only change your code (not
  dependencies), rebuilds are much faster
- Pre-downloads NLTK's stopwords **during the build**, so the container
  doesn't need internet access when it actually runs
- Copies in the `app/` code and `model/` folder (your trained model files
  must exist before building the image!)
- Exposes port 8000 and starts the API with `uvicorn`

> ⚠️ You must run `3_train_model.py` locally first so `model/` contains
> the trained files — the Docker image does not train the model itself,
> it only serves an already-trained one.

---

## 5. requirements.txt explained

| Package | Purpose |
|---|---|
| `pandas` | Loading and manipulating the CSV dataset |
| `numpy` | Numeric array operations (used internally by Keras/sklearn) |
| `matplotlib` | Plotting EDA charts |
| `nltk` | Stopword removal during text cleaning |
| `scikit-learn` | Train/test splitting and evaluation metrics |
| `tensorflow` | Building and training the Bidirectional LSTM model (Keras) |
| `fastapi` | Building the web API |
| `uvicorn` | ASGI server that actually runs the FastAPI app |
| `pydantic` | Data validation for API request/response schemas |

---

## 6. Suggested Next Steps (Optional Improvements)

- Try pre-trained word embeddings (GloVe/Word2Vec) instead of training the
  Embedding layer from scratch.
- Handle class imbalance (the dataset likely has far more 1-star reviews
  than 3-star) using class weights or oversampling.
- Add a `/predict_batch` endpoint that accepts a list of reviews at once.
- Add authentication to the API before deploying publicly.
- Track experiments with tools like MLflow or Weights & Biases.

---

## 7. Quick Start Summary

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Explore the data
python 1_data_loading_eda.py

# 3. Clean data + create sentiment labels
python 2_data_cleaning_preprocessing.py

# 4. Train the Bidirectional LSTM model
python 3_train_model.py

# 5. Run the API locally
uvicorn app.main:app --reload --port 8000

# --- OR ---

# 5. Run the API with Docker
docker build -t sentiment-api .
docker run -p 8000:8000 sentiment-api
```

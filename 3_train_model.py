"""
STEP 3: TOKENIZATION + PADDING + BIDIRECTIONAL LSTM MODEL
------------------------------------------------------------
Goal:
  1. Split clean data into train/test sets.
  2. Turn words into numbers (Tokenization).
  3. Make all reviews the same length (Padding).
  4. Build a Bidirectional LSTM neural network with TensorFlow/Keras.
  5. Train it to classify sentiment: Negative / Neutral / Positive.
  6. Evaluate it on unseen test data.
  7. Save the trained model + tokenizer so the API can use them later.

Run this after 2_data_cleaning_preprocessing.py:
    python 3_train_model.py
"""
import sys

print("Python Executable:", sys.executable)
print("Python Version:", sys.version)

import pickle
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, Bidirectional, LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

# ---------------------------------------------------------
# CONFIGURATION (feel free to tweak these)
# ---------------------------------------------------------
VOCAB_SIZE = 10000      # only keep the top 10,000 most frequent words
MAX_LEN = 100           # every review is padded/truncated to 100 tokens
EMBEDDING_DIM = 64      # size of each word's vector representation
BATCH_SIZE = 64
EPOCHS = 8

# ---------------------------------------------------------
# 1. LOAD CLEANED DATA
# ---------------------------------------------------------
df = pd.read_csv("data/clean_reviews.csv")
df = df.dropna(subset=["clean_review"])

texts = df["clean_review"].astype(str).values
labels = df["sentiment"].values  # 0=Negative, 1=Neutral, 2=Positive

# ---------------------------------------------------------
# 2. TRAIN / TEST SPLIT
# ---------------------------------------------------------
# We hold out 20% of the data to test the model on reviews it has
# never seen. stratify=labels keeps the same class balance in both sets.
X_train_text, X_test_text, y_train, y_test = train_test_split(
    texts, labels, test_size=0.2, random_state=42, stratify=labels
)

print(f"Training samples: {len(X_train_text)}")
print(f"Testing samples:  {len(X_test_text)}")

# ---------------------------------------------------------
# 3. TOKENIZATION
# ---------------------------------------------------------
# A Tokenizer converts words into integer IDs, e.g. "good" -> 45.
# It learns its vocabulary ONLY from the training data (to avoid
# "leaking" information from the test set).
tokenizer = Tokenizer(num_words=VOCAB_SIZE, oov_token="<OOV>")
tokenizer.fit_on_texts(X_train_text)

X_train_seq = tokenizer.texts_to_sequences(X_train_text)
X_test_seq = tokenizer.texts_to_sequences(X_test_text)

print(f"\nExample review as text:  {X_train_text[0][:80]}...")
print(f"Same review as sequence: {X_train_seq[0][:20]}...")

# ---------------------------------------------------------
# 4. PADDING
# ---------------------------------------------------------
# Neural networks need fixed-size inputs. We pad short reviews with
# zeros and cut off long reviews so every review becomes MAX_LEN tokens.
X_train_pad = pad_sequences(X_train_seq, maxlen=MAX_LEN, padding="post", truncating="post")
X_test_pad = pad_sequences(X_test_seq, maxlen=MAX_LEN, padding="post", truncating="post")

print(f"\nPadded shape (train): {X_train_pad.shape}")
print(f"Padded shape (test):  {X_test_pad.shape}")

# ---------------------------------------------------------
# 5. BUILD THE BIDIRECTIONAL LSTM MODEL
# ---------------------------------------------------------
# Architecture explained:
#   Embedding   -> turns each word ID into a dense vector of meaning
#   Bidirectional LSTM -> reads the review both forward AND backward,
#                         so it understands context from both directions
#   Dropout     -> randomly "turns off" neurons during training to
#                  prevent overfitting (memorizing instead of learning)
#   Dense(3)    -> final output layer: 3 sentiment classes, softmax
#                  gives a probability for each class
model = Sequential([
    Embedding(input_dim=VOCAB_SIZE, output_dim=EMBEDDING_DIM, input_length=MAX_LEN),
    Bidirectional(LSTM(64, return_sequences=False)),
    Dropout(0.5),
    Dense(32, activation="relu"),
    Dropout(0.3),
    Dense(3, activation="softmax"),  # 3 classes: Negative, Neutral, Positive
])

model.compile(
    loss="sparse_categorical_crossentropy",  # labels are plain ints (0,1,2)
    optimizer="adam",
    metrics=["accuracy"],
)

model.summary()

# ---------------------------------------------------------
# 6. TRAIN THE MODEL
# ---------------------------------------------------------
# EarlyStopping stops training automatically if validation loss stops
# improving, which helps prevent overfitting and saves time.
early_stop = EarlyStopping(monitor="val_loss", patience=2, restore_best_weights=True)

history = model.fit(
    X_train_pad, y_train,
    validation_split=0.1,       # use 10% of training data to monitor progress
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    callbacks=[early_stop],
    verbose=1,
)

# ---------------------------------------------------------
# 7. EVALUATE THE MODEL ON THE TEST SET
# ---------------------------------------------------------
test_loss, test_accuracy = model.evaluate(X_test_pad, y_test, verbose=0)
print(f"\nTest Loss:     {test_loss:.4f}")
print(f"Test Accuracy: {test_accuracy:.4f}")

# Detailed per-class performance (precision/recall/F1)
y_pred_probs = model.predict(X_test_pad)
y_pred = np.argmax(y_pred_probs, axis=1)

label_names = ["Negative", "Neutral", "Positive"]
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=label_names))

print("Confusion Matrix (rows=actual, cols=predicted):")
print(confusion_matrix(y_test, y_pred))

# ---------------------------------------------------------
# 8. SAVE THE MODEL + TOKENIZER
# ---------------------------------------------------------
# We save two things:
#   1. The trained Keras model (the "brain")
#   2. The tokenizer (so we can convert new raw text the same way
#      we did during training -- the API needs this at prediction time)
model.save("model/sentiment_model.h5")
print("\nSaved model to model/sentiment_model.h5")

with open("model/tokenizer.pkl", "wb") as f:
    pickle.dump(tokenizer, f)
print("Saved tokenizer to model/tokenizer.pkl")

# Save config (MAX_LEN etc.) so the API uses identical settings
config = {"max_len": MAX_LEN, "vocab_size": VOCAB_SIZE, "labels": label_names}
with open("model/config.pkl", "wb") as f:
    pickle.dump(config, f)
print("Saved config to model/config.pkl")

print("\nTraining complete! Move on to running the FastAPI app (app/main.py)")

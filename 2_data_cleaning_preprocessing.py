"""
STEP 2: DATA CLEANING + TEXT PREPROCESSING + RATING -> SENTIMENT
------------------------------------------------------------------
Goal:
  1. Drop rows we can't use (missing text/rating).
  2. Convert the star Rating (1-5) into a Sentiment label:
        1-2 stars -> Negative (0)
        3 stars   -> Neutral  (1)
        4-5 stars -> Positive (2)
  3. Clean the review text (lowercase, remove punctuation/numbers/stopwords).
  4. Save a clean CSV that the next steps will use.

Run this file after 1_data_loading_eda.py:
    python 2_data_cleaning_preprocessing.py
"""

import re
import pandas as pd
import nltk
from nltk.corpus import stopwords

# NLTK needs its stopword list downloaded once. This is safe to run
# every time -- it skips the download if already present.
nltk.download("stopwords", quiet=True)

STOP_WORDS = set(stopwords.words("english"))

# ---------------------------------------------------------
# 1. LOAD RAW DATA
# ---------------------------------------------------------
df = pd.read_csv("data/Amazon_Reviews.csv")

# ---------------------------------------------------------
# 2. DROP ROWS WITH MISSING RATING OR REVIEW TEXT
# ---------------------------------------------------------
# We can't train on a review with no text or no rating, so we remove them.
before = len(df)
df = df.dropna(subset=["Rating", "Review Text"])
print(f"Dropped {before - len(df)} rows with missing Rating/Review Text")

# ---------------------------------------------------------
# 3. CONVERT RATING TEXT -> NUMERIC STAR (1-5)
# ---------------------------------------------------------
# Original format: "Rated 1 out of 5 stars"
# We extract just the digit using a regular expression.
df["star"] = df["Rating"].str.extract(r"Rated (\d) out of 5 stars").astype(int)


# ---------------------------------------------------------
# 4. CONVERT STAR RATING -> SENTIMENT LABEL
# ---------------------------------------------------------
def star_to_sentiment(star):
    """
    Map a 1-5 star rating to a sentiment class.
    0 = Negative, 1 = Neutral, 2 = Positive
    """
    if star <= 2:
        return 0  # Negative
    elif star == 3:
        return 1  # Neutral
    else:
        return 2  # Positive


df["sentiment"] = df["star"].apply(star_to_sentiment)

print("\nSentiment class distribution:")
print(df["sentiment"].value_counts())


# ---------------------------------------------------------
# 5. CLEAN THE REVIEW TEXT
# ---------------------------------------------------------
def clean_text(text):
    """
    Basic text cleaning pipeline:
    - Lowercase everything
    - Remove HTML tags / URLs
    - Remove punctuation and numbers
    - Remove extra whitespace
    - Remove common English stopwords (e.g. "the", "is", "a")
    """
    text = str(text).lower()
    text = re.sub(r"<.*?>", " ", text)          # remove HTML tags
    text = re.sub(r"http\S+|www\S+", " ", text)  # remove URLs
    text = re.sub(r"[^a-z\s]", " ", text)        # keep only letters
    text = re.sub(r"\s+", " ", text).strip()     # collapse extra spaces

    # Remove stopwords word by word
    words = [w for w in text.split() if w not in STOP_WORDS]
    return " ".join(words)


print("\nCleaning review text... (this may take a moment)")
df["clean_review"] = df["Review Text"].apply(clean_text)

# Drop reviews that became empty after cleaning (e.g. text was only symbols)
before = len(df)
df = df[df["clean_review"].str.len() > 0]
print(f"Dropped {before - len(df)} rows that became empty after cleaning")

# ---------------------------------------------------------
# 6. SAVE CLEAN DATA
# ---------------------------------------------------------
output_columns = ["Review Text", "clean_review", "star", "sentiment"]
df[output_columns].to_csv("data/clean_reviews.csv", index=False)

print(f"\nSaved cleaned data to data/clean_reviews.csv ({len(df)} rows)")
print("\nSample cleaned rows:")
print(df[["Review Text", "clean_review", "sentiment"]].head(3))

print("\nDone. Move on to 3_train_model.py")

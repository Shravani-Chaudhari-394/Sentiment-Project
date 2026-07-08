"""
STEP 1: DATA LOADING + EXPLORATORY DATA ANALYSIS (EDA)
--------------------------------------------------------
Goal:
Load the raw Amazon Reviews dataset and understand its structure before
performing any preprocessing.

Run:
    python 1_data_loading_eda.py
"""

import pandas as pd
import matplotlib.pyplot as plt

# ==========================================================
# 1. LOAD THE DATASET
# ==========================================================

DATA_PATH = "data/Amazon_Reviews.csv"

df = pd.read_csv(DATA_PATH)

# ==========================================================
# 2. BASIC INFORMATION
# ==========================================================

print("=" * 60)
print("DATASET INFORMATION")
print("=" * 60)

print(f"Rows    : {df.shape[0]}")
print(f"Columns : {df.shape[1]}")

print("\nColumn Names:")
print(df.columns.tolist())

# ==========================================================
# 3. DISPLAY SAMPLE RECORDS
# ==========================================================

print("\n" + "=" * 60)
print("FIRST 5 RECORDS")
print("=" * 60)

print(df.head())

# ==========================================================
# 4. CHECK MISSING VALUES
# ==========================================================

print("\n" + "=" * 60)
print("MISSING VALUES")
print("=" * 60)

print(df.isnull().sum())

# ==========================================================
# 5. INSPECT RATING COLUMN
# ==========================================================

print("\n" + "=" * 60)
print("RAW RATING VALUES")
print("=" * 60)

print(df["Rating"].unique())

# ==========================================================
# 6. RATING DISTRIBUTION
# ==========================================================

ratings = df["Rating"].str.extract(r"Rated (\d) out of 5 stars")[0]

plt.figure(figsize=(7, 5))

ratings.value_counts().sort_index().plot(
    kind="bar",
    color="steelblue"
)

plt.title("Distribution of Amazon Star Ratings")
plt.xlabel("Star Rating")
plt.ylabel("Number of Reviews")
plt.tight_layout()

plt.savefig("eda_rating_distribution.png")

print("\n✓ Saved: eda_rating_distribution.png")

# ==========================================================
# 7. REVIEW LENGTH ANALYSIS
# ==========================================================

review_lengths = (
    df["Review Text"]
    .dropna()
    .astype(str)
    .str.split()
    .apply(len)
)

print("\n" + "=" * 60)
print("REVIEW LENGTH STATISTICS")
print("=" * 60)

print(review_lengths.describe())

plt.figure(figsize=(7, 5))

review_lengths.hist(
    bins=50,
    color="darkorange"
)

plt.title("Review Length Distribution")
plt.xlabel("Number of Words")
plt.ylabel("Frequency")
plt.xlim(0, 200)
plt.tight_layout()

plt.savefig("eda_review_length.png")

print("✓ Saved: eda_review_length.png")

print("\nEDA Completed Successfully!")
print("Next Step: Run 2_data_cleaning_preprocessing.py")

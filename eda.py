
import re
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from datasets import load_dataset
from sklearn.feature_extraction.text import CountVectorizer

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

sns.set_theme(style="whitegrid")

print("Loading dataset...")

dataset = load_dataset("dair-ai/emotion", "split")
df = dataset["train"].to_pandas()

class_names = dataset["train"].features["label"].names

df["emotion"] = df["label"].map(
    lambda x: class_names[x]
)

print("\nDATASET OVERVIEW")
print(df.head())

print("\nShape:", df.shape)
print("\nColumns:", df.columns.tolist())
print("\nData types:")
print(df.dtypes)

print("\nMISSING VALUES")
print(df.isnull().sum())

print("\nTotal missing values:", df.isnull().sum().sum())

print("\nDUPLICATE TEXT ANALYSIS")

print(
    "Duplicate text rows:",
    df["text"].duplicated().sum()
)

print(
    "Exact duplicate rows:",
    df.duplicated().sum()
)

class_counts = df["emotion"].value_counts()

print("\nEMOTION DISTRIBUTION")
print(class_counts)

print("\nClass percentages:")
print(
    (class_counts / len(df) * 100).round(2)
)

plt.figure(figsize=(9, 5))

sns.countplot(
    data=df,
    x="emotion",
    order=class_names
)

plt.title("Distribution of Emotion Classes")
plt.xlabel("Emotion")
plt.ylabel("Number of Samples")
plt.xticks(rotation=30)

plt.tight_layout()
plt.savefig(
    OUTPUT_DIR / "class_distribution.png",
    dpi=300
)
plt.close()

df["character_count"] = df["text"].str.len()

df["word_count"] = df["text"].apply(
    lambda x: len(str(x).split())
)

print("\nTEXT LENGTH STATISTICS")
print(
    df[["character_count", "word_count"]].describe()
)

print("\nAverage words per emotion:")
print(
    df.groupby("emotion")["word_count"]
    .mean()
    .round(2)
)

plt.figure(figsize=(9, 5))

sns.histplot(
    data=df,
    x="word_count",
    bins=30,
    kde=True
)

plt.title("Distribution of Text Length")
plt.xlabel("Number of Words")
plt.ylabel("Frequency")

plt.tight_layout()
plt.savefig(
    OUTPUT_DIR / "text_length_distribution.png",
    dpi=300
)
plt.close()

plt.figure(figsize=(10, 5))

sns.boxplot(
    data=df,
    x="emotion",
    y="word_count",
    order=class_names
)

plt.title("Text Length Across Emotion Classes")
plt.xlabel("Emotion")
plt.ylabel("Number of Words")
plt.xticks(rotation=30)

plt.tight_layout()
plt.savefig(
    OUTPUT_DIR / "text_length_by_emotion.png",
    dpi=300
)
plt.close()

print("\nMOST COMMON WORDS BY EMOTION")

vectorizer = CountVectorizer(
    stop_words="english",
    max_features=1000
)

for emotion in class_names:

    texts = df.loc[
        df["emotion"] == emotion,
        "text"
    ].astype(str)

    matrix = vectorizer.fit_transform(texts)

    word_counts = matrix.sum(axis=0).A1

    words = vectorizer.get_feature_names_out()

    top_words = sorted(
        zip(words, word_counts),
        key=lambda x: x[1],
        reverse=True
    )[:10]

    print(f"\n{emotion.upper()}:")

    for word, count in top_words:
        print(f"{word}: {count}")

print("\nSAMPLE TEXTS BY EMOTION")

for emotion in class_names:

    print(f"\n{emotion.upper()}")

    samples = df.loc[
        df["emotion"] == emotion,
        "text"
    ].head(3)

    for sample in samples:
        print("-", sample)

print("\nEDA COMPLETED!")

print("Training samples:", len(df))
print("Number of emotion classes:", len(class_names))

print(
    "Class distribution chart saved in outputs/"
)

print(
    "Text length charts saved in outputs/"
)

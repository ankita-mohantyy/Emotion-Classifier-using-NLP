import json
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from datasets import load_dataset
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data" / "cleaned"
OUTPUT_DIR = BASE_DIR / "outputs"
MODEL_DIR = BASE_DIR / "models"

DATA_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

print("Loading dataset...")

dataset = load_dataset("dair-ai/emotion", "split")

label_names = dataset["train"].features["label"].names

frames = []

for split_name in ["train", "validation", "test"]:
    df = dataset[split_name].to_pandas()
    frames.append(df[["text", "label"]])

data = pd.concat(frames, ignore_index=True)

print("Original rows:", len(data))

label_counts = data.groupby("text")["label"].nunique()
conflicting_texts = label_counts[label_counts > 1].index

print("Conflicting texts removed:", len(conflicting_texts))

clean_data = data[~data["text"].isin(conflicting_texts)].copy()

clean_data = clean_data.drop_duplicates(subset="text")

print("Rows after cleaning:", len(clean_data))
print("\nClass distribution:")
print(clean_data["label"].value_counts().sort_index())

train_data, temp_data = train_test_split(
    clean_data,
    test_size=0.20,
    random_state=42,
    stratify=clean_data["label"]
)

val_data, test_data = train_test_split(
    temp_data,
    test_size=0.50,
    random_state=42,
    stratify=temp_data["label"]
)

train_data.to_csv(DATA_DIR / "train.csv", index=False)
val_data.to_csv(DATA_DIR / "validation.csv", index=False)
test_data.to_csv(DATA_DIR / "test.csv", index=False)

print("Cleaned datasets saved successfully!")

print("\nNew split sizes:")
print("Train:", len(train_data))
print("Validation:", len(val_data))
print("Test:", len(test_data))

model = Pipeline([
    ("tfidf", TfidfVectorizer(
        max_features=50000,
        ngram_range=(1, 2),
        min_df=2,
        sublinear_tf=True
    )),
    ("classifier", LogisticRegression(
        max_iter=1000,
        C=2.0,
        random_state=42
    ))
])

print("\nTraining cleaned model...")

model.fit(
    train_data["text"],
    train_data["label"]
)

predictions = model.predict(test_data["text"])

accuracy = accuracy_score(
    test_data["label"],
    predictions
)

macro_f1 = f1_score(
    test_data["label"],
    predictions,
    average="macro"
)

print("\nCLEANED MODEL RESULTS")
print("Test Accuracy:", round(accuracy, 4))
print("Macro F1:", round(macro_f1, 4))

print("\nClassification Report:")

print(classification_report(
    test_data["label"],
    predictions,
    labels=list(range(len(label_names))),
    target_names=label_names,
    zero_division=0
))

joblib.dump(
    model,
    MODEL_DIR / "emotion_model_clean.pkl"
)

metrics = {
    "test_accuracy": float(accuracy),
    "macro_f1": float(macro_f1),
    "train_samples": len(train_data),
    "validation_samples": len(val_data),
    "test_samples": len(test_data),
    "conflicting_texts_removed": len(conflicting_texts),
    "unique_texts_after_cleaning": len(clean_data)
}

with open(OUTPUT_DIR / "clean_model_metrics.json", "w") as f:
    json.dump(metrics, f, indent=4)

cm = confusion_matrix(
    test_data["label"],
    predictions,
    labels=list(range(len(label_names)))
)

plt.figure(figsize=(9, 7))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=label_names,
    yticklabels=label_names
)

plt.xlabel("Predicted Emotion")
plt.ylabel("Actual Emotion")
plt.title("Confusion Matrix - Cleaned Dataset")
plt.tight_layout()

plt.savefig(OUTPUT_DIR / "clean_confusion_matrix.png")
plt.close()

print("\nCleaned experiment completed!")
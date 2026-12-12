
import re
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from datasets import load_dataset

from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score
)

BASE_DIR = Path(__file__).resolve().parent

MODEL_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "outputs"

MODEL_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"@\w+", " ", text)
    text = re.sub(r"[^a-z\s']", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    return text

print("\nLoading Emotion dataset...")

dataset = load_dataset("dair-ai/emotion", "split")

train_data = dataset["train"]
val_data = dataset["validation"]
test_data = dataset["test"]

X_train = [clean_text(x) for x in train_data["text"]]
y_train = np.array(train_data["label"])

X_val = [clean_text(x) for x in val_data["text"]]
y_val = np.array(val_data["label"])

X_test = [clean_text(x) for x in test_data["text"]]
y_test = np.array(test_data["label"])

class_names = dataset["train"].features["label"].names

print("\nDataset loaded successfully!")
print("Training samples:", len(X_train))
print("Validation samples:", len(X_val))
print("Testing samples:", len(X_test))
print("Emotion classes:", class_names)

print("\nBuilding NLP model...")

model = Pipeline([
    (
        "tfidf",
        TfidfVectorizer(
            max_features=50000,
            ngram_range=(1, 2),
            min_df=2,
            sublinear_tf=True
        )
    ),
    (
        "classifier",
        LogisticRegression(
            max_iter=1000,
            C=2.0,
            random_state=42
        )
    )
])

print("\nTraining model...")

model.fit(X_train, y_train)

print("Training completed!")

val_predictions = model.predict(X_val)

val_accuracy = accuracy_score(y_val, val_predictions)
val_f1 = f1_score(
    y_val,
    val_predictions,
    average="macro"
)

print("\nVALIDATION RESULTS")
print("Accuracy:", round(val_accuracy, 4))
print("Macro F1:", round(val_f1, 4))

print("\nEvaluating on unseen test data...")

test_predictions = model.predict(X_test)

test_accuracy = accuracy_score(y_test, test_predictions)

test_f1 = f1_score(
    y_test,
    test_predictions,
    average="macro"
)

print("\n========== FINAL TEST RESULTS ==========")
print("Test Accuracy:", round(test_accuracy, 4))
print("Macro F1 Score:", round(test_f1, 4))

print("\nDetailed Classification Report:\n")

report = classification_report(
    y_test,
    test_predictions,
    labels=list(range(len(class_names))),
    target_names=class_names,
    zero_division=0
)

print(report)

with open(OUTPUT_DIR / "classification_report.txt", "w") as file:
    file.write(report)

metrics = {
    "validation_accuracy": float(val_accuracy),
    "validation_macro_f1": float(val_f1),
    "test_accuracy": float(test_accuracy),
    "test_macro_f1": float(test_f1),
    "classes": class_names
}

with open(OUTPUT_DIR / "metrics.json", "w") as file:
    json.dump(metrics, file, indent=4)

cm = confusion_matrix(
    y_test,
    test_predictions,
    labels=list(range(len(class_names)))
)

plt.figure(figsize=(9, 7))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=class_names,
    yticklabels=class_names
)

plt.title("Emotion Classification - Confusion Matrix")
plt.xlabel("Predicted Emotion")
plt.ylabel("Actual Emotion")
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "confusion_matrix.png",
    dpi=300
)

plt.close()

joblib.dump(
    {
        "model": model,
        "class_names": class_names
    },
    MODEL_DIR / "emotion_model.pkl"
)

print("\nModel saved successfully!")
print("Location:", MODEL_DIR / "emotion_model.pkl")

examples = [
    "I am extremely happy today!",
    "I feel so lonely and sad.",
    "I am terrified of what might happen.",
    "I love spending time with my family.",
    "This situation makes me so angry.",
    "Wow! I never expected this surprise."
]

print("\nCUSTOM PREDICTIONS")

for sentence in examples:
    cleaned = clean_text(sentence)
    prediction = model.predict([cleaned])[0]
    emotion = class_names[prediction]

    print(f"\nText: {sentence}")
    print(f"Predicted emotion: {emotion}")

print("\nPROJECT TRAINING COMPLETED!")

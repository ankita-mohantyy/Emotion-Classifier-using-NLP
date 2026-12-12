import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score
)

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "emotion_model_clean.pkl"
TEST_PATH = BASE_DIR / "data" / "cleaned" / "test.csv"
OUTPUT_DIR = BASE_DIR / "outputs"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("Loading model and test dataset...")

model = joblib.load(MODEL_PATH)
test_data = pd.read_csv(TEST_PATH)

label_names = [
    "sadness",
    "joy",
    "love",
    "anger",
    "fear",
    "surprise"
]

X_test = test_data["text"]
y_actual = test_data["label"]

y_pred = model.predict(X_test)

print("\nERROR ANALYSIS RESULTS")

print("Test samples:", len(test_data))
print("Correct predictions:", (y_actual == y_pred).sum())
print("Incorrect predictions:", (y_actual != y_pred).sum())

print("Accuracy:", round(
    accuracy_score(y_actual, y_pred), 4
))

cm = confusion_matrix(
    y_actual,
    y_pred,
    labels=list(range(len(label_names)))
)

plt.figure(figsize=(10, 8))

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
plt.title("Confusion Matrix - Cleaned Emotion Model")

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "error_analysis_confusion_matrix.png",
    dpi=300
)

plt.close()

print("\nConfusion matrix saved!")

report = classification_report(
    y_actual,
    y_pred,
    labels=list(range(len(label_names))),
    target_names=label_names,
    output_dict=True,
    zero_division=0
)

report_df = pd.DataFrame(report).transpose()

report_df.to_csv(
    OUTPUT_DIR / "error_analysis_classification_report.csv"
)

print("\nCLASSIFICATION REPORT")

print(classification_report(
    y_actual,
    y_pred,
    labels=list(range(len(label_names))),
    target_names=label_names,
    zero_division=0
))

results = test_data.copy()

results["actual_label"] = y_actual
results["predicted_label"] = y_pred

results["actual_emotion"] = results[
    "actual_label"
].map(dict(enumerate(label_names)))

results["predicted_emotion"] = results[
    "predicted_label"
].map(dict(enumerate(label_names)))

errors = results[
    results["actual_label"] != results["predicted_label"]
].copy()

probabilities = model.predict_proba(X_test)

errors["prediction_confidence"] = [
    probabilities[i, list(model.classes_).index(pred)]
    for i, pred in zip(errors.index, y_pred[errors.index])
]

errors.to_csv(
    OUTPUT_DIR / "misclassified_samples.csv",
    index=False
)

print("\nIncorrect predictions saved!")
print("Total errors:", len(errors))

confusion_pairs = (
    errors.groupby(
        ["actual_emotion", "predicted_emotion"]
    )
    .size()
    .reset_index(name="count")
    .sort_values("count", ascending=False)
)

confusion_pairs.to_csv(
    OUTPUT_DIR / "emotion_confusion_pairs.csv",
    index=False
)

print("\nMOST COMMON CONFUSIONS")
print(confusion_pairs.head(15).to_string(index=False))

print("\nSAMPLE MISCLASSIFIED SENTENCES")

for _, row in errors.head(20).iterrows():

    print("\nText:", row["text"])
    print("Actual:", row["actual_emotion"])
    print("Predicted:", row["predicted_emotion"])
    print(
        "Prediction confidence:",
        round(row["prediction_confidence"], 4)
    )

print("\n================================")
print("ERROR ANALYSIS COMPLETED")
print("================================")

print("Total test samples:", len(test_data))
print("Correct predictions:", len(test_data) - len(errors))
print("Incorrect predictions:", len(errors))

print("\nGenerated files:")
print("1. error_analysis_confusion_matrix.png")
print("2. error_analysis_classification_report.csv")
print("3. misclassified_samples.csv")
print("4. emotion_confusion_pairs.csv")
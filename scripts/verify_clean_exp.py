
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "cleaned"

train = pd.read_csv(DATA_DIR / "train.csv")
validation = pd.read_csv(DATA_DIR / "validation.csv")
test = pd.read_csv(DATA_DIR / "test.csv")

splits = {
    "Train": train,
    "Validation": validation,
    "Test": test
}

print("\n===== CLEANED DATASET VERIFICATION =====")

for name, df in splits.items():
    print(f"{name} rows: {len(df)}")

print("\nMISSING VALUES")

for name, df in splits.items():
    print(name)
    print(df[["text", "label"]].isnull().sum())

print("\nDUPLICATES WITHIN SPLITS")

for name, df in splits.items():
    print(name, ":", df.duplicated(subset=["text"]).sum())

train_texts = set(train["text"])
val_texts = set(validation["text"])
test_texts = set(test["text"])

print("\nCROSS-SPLIT OVERLAP")

print("Train-Validation:", len(train_texts & val_texts))
print("Train-Test:", len(train_texts & test_texts))
print("Validation-Test:", len(val_texts & test_texts))

combined = pd.concat(
    [train, validation, test],
    ignore_index=True
)

conflicts = combined.groupby("text")["label"].nunique()
conflicts = conflicts[conflicts > 1]

print("\nCONFLICTING LABELS:", len(conflicts))

print("\n===== VERIFICATION COMPLETED =====")

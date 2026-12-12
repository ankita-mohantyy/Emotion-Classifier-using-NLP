
from datasets import load_dataset
import pandas as pd
import re

print("Loading dataset...")

dataset = load_dataset("dair-ai/emotion", "split")

frames = []

for split_name in ["train", "validation", "test"]:
    temp = dataset[split_name].to_pandas()
    temp["split"] = split_name
    frames.append(temp)

df = pd.concat(frames, ignore_index=True)

print("\nEXACT DUPLICATE ANALYSIS")

duplicates = df[
    df.duplicated(subset=["text"], keep=False)
].sort_values("text")

print("Total duplicate rows:", len(duplicates))

if not duplicates.empty:
    print(
        duplicates[
            ["text", "label", "split"]
        ].to_string(index=False)
    )

print("\nCONFLICTING LABEL ANALYSIS")

label_counts = (
    df.groupby("text")["label"]
    .nunique()
)

conflicts = label_counts[label_counts > 1]

print("Texts with conflicting labels:", len(conflicts))

if len(conflicts) > 0:
    print(
        df[df["text"].isin(conflicts.index)]
        [["text", "label", "split"]]
        .to_string(index=False)
    )

print("\nDATA SPLIT OVERLAP")

train_texts = set(dataset["train"]["text"])
val_texts = set(dataset["validation"]["text"])
test_texts = set(dataset["test"]["text"])

print("Train-validation overlap:", len(train_texts & val_texts))
print("Train-test overlap:", len(train_texts & test_texts))
print("Validation-test overlap:", len(val_texts & test_texts))

def normalize(text):
    text = str(text).lower()
    text = re.sub(r"\s+", " ", text).strip()
    return text

df["normalized_text"] = df["text"].apply(normalize)

normalized_duplicates = df[
    df.duplicated(
        subset=["normalized_text"],
        keep=False
    )
]

print(
    "\nNormalized duplicate rows:",
    len(normalized_duplicates)
)

print("\nDUPLICATE INVESTIGATION COMPLETED!")

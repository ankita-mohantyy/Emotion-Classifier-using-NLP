# Emotion Classification from Text

A Natural Language Processing (NLP) project that classifies text into six emotion categories using TF-IDF feature extraction and Logistic Regression.

## Project Overview

The goal of this project is to identify the emotion expressed in a given text.

The model predicts one of six emotions:

- Sadness
- Joy
- Love
- Anger
- Fear
- Surprise

The project covers the complete machine learning workflow, including data exploration, data cleaning, model training, evaluation, error analysis, and an interactive Streamlit application.

## Tech Stack

- **Language:** Python
- **NLP:** TF-IDF Vectorization
- **Machine Learning:** Scikit-learn, Logistic Regression
- **Data Processing:** Pandas, NumPy
- **Visualization:** Matplotlib, Seaborn
- **Application:** Streamlit
- **Dataset:** [Dair-AI Emotion Dataset](https://huggingface.co/datasets/dair-ai/emotion)

## Model Architecture

The classification pipeline consists of:

1. Text preprocessing and cleaning.
2. TF-IDF feature extraction using unigrams and bigrams.
3. Logistic Regression for six-class emotion classification.
4. Prediction of the emotion associated with the input text.

## Dataset and Preprocessing

The project uses the Dair-AI Emotion Dataset, which contains text samples labelled with six emotion categories.

Data preparation included:

- Exploratory data analysis.
- Missing-value and duplicate checks.
- Identification of identical texts with conflicting emotion labels.
- Removal of conflicting and repeated text entries.
- Stratified splitting into training, validation, and test datasets.
- Verification of missing values, duplicates, and text overlap across splits.

## Model Performance

The cleaned dataset experiment achieved the following results:

| Metric | Score |
|---|---:|
| Test Accuracy | **87.19%** |
| Macro F1-score | **0.8187** |
| Weighted F1-score | **0.87** |

### Class-wise F1-score

| Emotion | F1-score |
|---|---:|
| Sadness | 0.91 |
| Joy | 0.89 |
| Love | 0.78 |
| Anger | 0.84 |
| Fear | 0.85 |
| Surprise | 0.64 |

The model performs comparatively well on sadness and joy. Surprise has the lowest recall, indicating that some actual surprise samples are classified as other emotions.

*Evaluation note: The original training, validation, and test splits were combined for duplicate/conflicting-label cleaning and then re-split. Therefore, these results represent a held-out split of the cleaned combined dataset, not an untouched original test benchmark.*

## Error Analysis

Error analysis was performed to understand where the model struggles.

The analysis includes:

- Confusion matrix.
- Classification report.
- Misclassified text samples.
- Most frequent actual-versus-predicted emotion pairs.

This helped identify confusion between emotionally related categories, particularly love and joy, and the weaker detection of surprise.

## Project Structure

```text
Emotion_Classification/
├── README.md
├── requirements.txt
├── train.py
├── eda.py
├── app.py
├── scripts/
├── data/
│   └── cleaned/
├── models/
└── outputs/
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd Emotion_Classification
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

### 3. Activate the environment

**Windows PowerShell:**

```powershell
.\venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

## Running the Project

### Run Exploratory Data Analysis

```bash
python eda.py
```

### Run the Streamlit application

```bash
streamlit run app.py
```

### Run analysis scripts

Run these commands from the project root:

```bash
python scripts/duplicate_analysis.py
python scripts/verify_clean_exp.py
python scripts/error_analysis.py
```

The cleaned-data experiment can be run using:

```bash
python scripts/clean_exp.py
```

## Future Improvements

- Experiment with class-weighted Logistic Regression.
- Compare Logistic Regression with Linear SVM.
- Explore word and character-level TF-IDF features.
- Experiment with transformer-based models such as BERT.
- Improve detection of underrepresented emotions, particularly surprise.
- Evaluate performance on additional real-world text samples.

## Author

Developed as an NLP and machine learning project to explore text preprocessing, emotion classification, model evaluation, and error analysis.
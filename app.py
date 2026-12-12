import streamlit as st
import joblib
import re
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "emotion_model_clean.pkl"

EMOTION_LABELS = {
    0: "sadness",
    1: "joy",
    2: "love",
    3: "anger",
    4: "fear",
    5: "surprise"
}

st.set_page_config(
    page_title="Emotion Classifier",
    page_icon="😊",
    layout="centered"
)

st.title("😊 Emotion Classification using NLP")

st.write(
    "Enter a sentence and the machine learning model "
    "will predict the emotion expressed in it."
)

st.divider()


def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"@\w+", " ", text)
    text = re.sub(r"[^a-z\s']", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


@st.cache_resource
def load_model():
    artifact = joblib.load(MODEL_PATH)

    if isinstance(artifact, dict):
        trained_model = artifact["model"]
        saved_class_names = artifact.get("class_names")
    else:
        trained_model = artifact
        saved_class_names = None

    return trained_model, saved_class_names


if not MODEL_PATH.exists():
    st.error("Cleaned model not found. Check models/emotion_model_clean.pkl.")
    st.stop()

try:
    model, saved_class_names = load_model()
except Exception as error:
    st.error(f"Unable to load the model: {error}")
    st.stop()


if hasattr(model, "classes_"):
    model_classes = list(model.classes_)
else:
    model_classes = list(range(6))


def get_emotion_name(label):
    if isinstance(saved_class_names, dict):
        return saved_class_names.get(
            label,
            saved_class_names.get(str(label), str(label))
        )

    if isinstance(saved_class_names, list):
        try:
            return saved_class_names[int(label)]
        except (ValueError, IndexError, TypeError):
            pass

    try:
        return EMOTION_LABELS[int(label)]
    except (ValueError, KeyError, TypeError):
        return str(label)


user_text = st.text_area(
    "Enter your sentence:",
    placeholder="Example: I am feeling very happy today!",
    height=120
)

if st.button("Predict Emotion", type="primary"):

    if not user_text.strip():
        st.warning("Please enter some text.")

    else:
        cleaned_text = clean_text(user_text)

        if not cleaned_text:
            st.warning("Please enter meaningful English text.")

        else:
            try:
                prediction = model.predict([cleaned_text])[0]

                if not hasattr(model, "predict_proba"):
                    st.error("This model does not support probability predictions.")
                    st.stop()

                probabilities = model.predict_proba([cleaned_text])[0]

                predicted_index = model_classes.index(prediction)
                emotion = get_emotion_name(prediction)
                confidence = probabilities[predicted_index]

                st.success(f"Predicted Emotion: {emotion.upper()}")

                st.metric(
                    "Model probability score",
                    f"{confidence * 100:.2f}%"
                )

                st.subheader("Emotion Probability Distribution")

                for label, probability in zip(
                    model_classes,
                    probabilities
                ):
                    name = get_emotion_name(label)

                    st.write(
                        f"**{name.capitalize()}** — "
                        f"{probability * 100:.2f}%"
                    )

                    st.progress(float(probability))

                st.caption(
                    "These are model-estimated probabilities, "
                    "not guaranteed measures of emotional certainty."
                )

            except Exception as error:
                st.error(f"Prediction failed: {error}")

st.divider()

st.caption(
    "Built using Python, TF-IDF and Logistic Regression."
)
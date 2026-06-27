"""
src/streamlit_app.py

Webbapplikation för Heart Disease Prediction.

Starta med:

    streamlit run src/streamlit_app.py
"""

from pathlib import Path

import pandas as pd
import streamlit as st

from config import (
    APP_TITLE,
    CONFUSION_MATRIX,
    FEATURE_IMPORTANCE,
    MODEL_PATH,
    NEGATIVE_CLASS,
    POSITIVE_CLASS,
    ROC_CURVE,
)
from data_processing import DataProcessor
from model_training import ModelTrainer

st.set_page_config(
    page_title=APP_TITLE,
    page_icon="❤️",
    layout="wide",
)

processor = DataProcessor()
processor.load_data()

trainer = ModelTrainer()


def load_model() -> bool:
    """
    Laddar modellen om den finns.
    """

    if MODEL_PATH.exists():
        trainer.load_model()
        return True

    return False

LABELS = {
    "age": "Ålder",
    "sex": "Kön (0 = Kvinna, 1 = Man)",
    "cp": "Typ av bröstsmärta (0–3)",
    "trestbps": "Viloblodtryck (mmHg)",
    "chol": "Kolesterol (mg/dL)",
    "fbs": "Fastesocker (0 = Nej, 1 = Ja)",
    "restecg": "EKG i vila (0–2)",
    "thalach": "Maximal hjärtfrekvens",
    "exang": "Kärlkramp vid ansträngning (0 = Nej, 1 = Ja)",
    "oldpeak": "Oldpeak",
    "slope": "ST-segmentets lutning (0–2)",
    "ca": "Antal stora kärl (0–4)",
    "thal": "Thalassemia (0–3)",
}

RANGES = {
    "age": (29, 77),
    "sex": (0, 1),
    "cp": (0, 3),
    "trestbps": (94, 200),
    "chol": (126, 564),
    "fbs": (0, 1),
    "restecg": (0, 2),
    "thalach": (71, 202),
    "exang": (0, 1),
    "oldpeak": (0.0, 6.2),
    "slope": (0, 2),
    "ca": (0, 4),
    "thal": (0, 3),
}

def patient_form() -> pd.DataFrame:
    """
    Skapar formulär för patientdata.
    """

    columns = list(processor.data.columns)
    columns.remove("target")

    defaults = processor.data.drop(columns=["target"]).median()

    values = {}

    col1, col2 = st.columns(2)

    for index, feature in enumerate(columns):

        column = col1 if index % 2 == 0 else col2

        minimum, maximum = RANGES[feature]

        if feature == "oldpeak":

            values[feature] = column.number_input(
                LABELS[feature],
                min_value=float(minimum),
                max_value=float(maximum),
                value=float(defaults[feature]),
                step=0.1,
            )

        else:

            values[feature] = column.number_input(
                LABELS[feature],
                min_value=int(minimum),
                max_value=int(maximum),
                value=int(defaults[feature]),
                step=1,
            )

    return pd.DataFrame([values])


def show_plots() -> None:
    """
    Visar sparade diagram.
    """

    tabs = st.tabs(
        [
            "Confusion Matrix",
            "ROC Curve",
            "Feature Importance",
        ]
    )

    figures = [
        CONFUSION_MATRIX,
        ROC_CURVE,
        FEATURE_IMPORTANCE,
    ]

    for tab, figure in zip(tabs, figures):

        with tab:

            if figure.exists():
                st.image(figure)
            else:
                st.info("Diagram saknas.")


# =========================================================

st.title(APP_TITLE)

st.write("""
Denna applikation använder en
**Random Forest Classifier**
för att uppskatta risken
för hjärtsjukdom.
""")

# =========================================================

st.sidebar.header("Meny")

choice = st.sidebar.radio(
    "Välj",
    (
        "Ladda modell",
        "Träna modell",
        "Prediktion",
    ),
)

# =========================================================

if choice == "Träna modell":

    st.header("Träna modell")

    if st.button("Starta träning"):

        with st.spinner("Modellen tränas..."):

            X_train, X_test, y_train, y_test = processor.process()

            trainer.train_pipeline(
                X_train,
                X_test,
                y_train,
                y_test,
            )

        st.success("Modellen har sparats.")

# =========================================================

elif choice == "Ladda modell":

    st.header("Ladda modell")

    if load_model():

        st.success("Modellen är laddad.")

    else:

        st.error("Ingen tränad modell hittades.")

# =========================================================

elif choice == "Prediktion":

    st.header("Ny prediktion")

    if not load_model():

        st.warning("Träna eller ladda först en modell.")

        st.stop()

    patient = patient_form()

    if st.button("Predict"):

        prediction, probability = trainer.predict(patient)

        st.divider()

        if prediction == 1:

            st.error(POSITIVE_CLASS)

        else:

            st.success(NEGATIVE_CLASS)

        st.metric(
            "Sannolikhet",
            f"{probability:.2%}",
        )

# =========================================================

with st.expander("Om modellen"):

    st.write("""
Modellen är tränad med
Random Forest Classifier.

Utvärdering sker med:

- Accuracy
- F1-score
- ROC-AUC
- Confusion Matrix
- Feature Importance
""")

st.divider()

st.header("Resultat")

show_plots()

st.caption("Heart Disease AI • Version 1.0")

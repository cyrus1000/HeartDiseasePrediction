"""
src/config.py

Central konfiguration för Heart Disease AI-projektet.
"""

from pathlib import Path

# ==================================================
# Projektstruktur
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

SRC_DIR = PROJECT_ROOT / "src"
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

# ==================================================
# Dataset
# ==================================================

DATASET_NAME = "heart.csv"
DATASET_PATH = DATA_DIR / DATASET_NAME

TARGET_COLUMN = "target"

# ==================================================
# Modell
# ==================================================

MODEL_NAME = "heart_disease_model.pkl"
MODEL_PATH = MODELS_DIR / MODEL_NAME

MODEL_VERSION = "1.0"

MODEL_TYPE = "Random Forest"

RANDOM_STATE = 42
TEST_SIZE = 0.20

N_ESTIMATORS = 200
MAX_DEPTH = None

TOP_FEATURES = 10

# ==================================================
# Applikation
# ==================================================

APP_TITLE = "Prediktion av hjärtsjukdom"

POSITIVE_CLASS = "Risk för hjärtsjukdom"
NEGATIVE_CLASS = "Ingen hjärtsjukdom"

# ==================================================
# Feature Metadata
# ==================================================

FEATURES = {
    "age": {
        "label": "Age",
        "description": "Patient age (years)",
        "datatype": int,
        "min": 29,
        "max": 77,
        "default_value": 55,
    },
    "sex": {
        "label": "Sex",
        "description": "0 = Female, 1 = Male",
        "datatype": int,
        "min": 0,
        "max": 1,
        "default_value": 1,
    },
    "cp": {
        "label": "Chest Pain Type",
        "description": (
            "0 = Typical Angina\n"
            "1 = Atypical Angina\n"
            "2 = Non-anginal Pain\n"
            "3 = Asymptomatic"
        ),
        "datatype": int,
        "min": 0,
        "max": 3,
        "default_value": 1,
    },
    "trestbps": {
        "label": "Resting Blood Pressure",
        "description": "Resting blood pressure (mmHg)",
        "datatype": int,
        "min": 94,
        "max": 200,
        "default_value": 130,
    },
    "chol": {
        "label": "Serum Cholesterol",
        "description": "Serum cholesterol (mg/dL)",
        "datatype": int,
        "min": 126,
        "max": 564,
        "default_value": 240,
    },
    "fbs": {
        "label": "Fasting Blood Sugar",
        "description": "0 = <=120 mg/dL, 1 = >120 mg/dL",
        "datatype": int,
        "min": 0,
        "max": 1,
        "default_value": 0,
    },
    "restecg": {
        "label": "Resting ECG",
        "description": (
            "0 = Normal\n"
            "1 = ST-T Wave Abnormality\n"
            "2 = Left Ventricular Hypertrophy"
        ),
        "datatype": int,
        "min": 0,
        "max": 2,
        "default_value": 1,
    },
    "thalach": {
        "label": "Maximum Heart Rate",
        "description": "Maximum heart rate achieved",
        "datatype": int,
        "min": 71,
        "max": 202,
        "default_value": 150,
    },
    "exang": {
        "label": "Exercise Induced Angina",
        "description": "0 = No, 1 = Yes",
        "datatype": int,
        "min": 0,
        "max": 1,
        "default_value": 0,
    },
    "oldpeak": {
        "label": "Oldpeak",
        "description": "ST depression induced by exercise",
        "datatype": float,
        "min": 0.0,
        "max": 6.2,
        "default_value": 1.0,
    },
    "slope": {
        "label": "Slope",
        "description": (
            "Slope of the peak exercise ST segment\n"
            "0 = Upsloping\n"
            "1 = Flat\n"
            "2 = Downsloping"
        ),
        "datatype": int,
        "min": 0,
        "max": 2,
        "default_value": 1,
    },
    "ca": {
        "label": "Major Vessels",
        "description": "Number of major vessels (0-4)",
        "datatype": int,
        "min": 0,
        "max": 4,
        "default_value": 0,
    },
    "thal": {
        "label": "Thalassemia",
        "description": (
            "0 = Unknown\n" "1 = Fixed Defect\n" "2 = Normal\n" "3 = Reversible Defect"
        ),
        "datatype": int,
        "min": 0,
        "max": 3,
        "default_value": 2,
    }
}


# ==================================================
# Diagram
# ==================================================

PLOT_STYLE = "ggplot"

FIGURE_SIZE = (10, 6)
DPI = 120

CORRELATION_MATRIX = FIGURES_DIR / "correlation_matrix.png"
TARGET_DISTRIBUTION = FIGURES_DIR / "target_distribution.png"
CONFUSION_MATRIX = FIGURES_DIR / "confusion_matrix.png"
ROC_CURVE = FIGURES_DIR / "roc_curve.png"
FEATURE_IMPORTANCE = FIGURES_DIR / "feature_importance.png"

# ==================================================
# Terminal
# ==================================================

MENU_SEPARATOR = "=" * 45

# ==================================================
# Skapa mappar automatiskt
# ==================================================

for directory in (
    DATA_DIR,
    MODELS_DIR,
    REPORTS_DIR,
    FIGURES_DIR,
):
    directory.mkdir(parents=True, exist_ok=True)

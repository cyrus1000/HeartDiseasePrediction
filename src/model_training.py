"""
src/model_training.py

Ansvarar för:
- Träning av Random Forest-modellen
- Utvärdering
- Sparande/Laddning av modell
- Prediktion av nya patienter
"""

from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    f1_score,
    roc_auc_score,
    RocCurveDisplay,
)

try:
    from src.config import (
        CONFUSION_MATRIX,
        FEATURE_IMPORTANCE,
        FIGURE_SIZE,
        MAX_DEPTH,
        MODEL_PATH,
        N_ESTIMATORS,
        RANDOM_STATE,
        ROC_CURVE,
        TOP_FEATURES,
    )
except ImportError:
    from config import (
        CONFUSION_MATRIX,
        FEATURE_IMPORTANCE,
        FIGURE_SIZE,
        MAX_DEPTH,
        MODEL_PATH,
        N_ESTIMATORS,
        RANDOM_STATE,
        ROC_CURVE,
        TOP_FEATURES,
    )


class ModelTrainer:
    """
    Ansvarar för träning, utvärdering
    och användning av modellen.
    """

    def __init__(self):

        self.model = RandomForestClassifier(
            n_estimators=N_ESTIMATORS,
            max_depth=MAX_DEPTH,
            random_state=RANDOM_STATE,
        )

        self.is_trained = False

    def train(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
    ) -> None:
        """
        Tränar modellen.
        """

        self.model.fit(X_train, y_train)

        self.is_trained = True

    def evaluate(
        self,
        X_test: pd.DataFrame,
        y_test: pd.Series,
    ) -> None:
        """
        Utvärderar modellen.
        """

        if not self.is_trained:
            raise RuntimeError("Modellen är inte tränad.")

        predictions = self.model.predict(X_test)
        probabilities = self.model.predict_proba(X_test)[:, 1]

        accuracy = accuracy_score(
            y_test,
            predictions,
        )

        f1 = f1_score(
            y_test,
            predictions,
        )

        roc_auc = roc_auc_score(
            y_test,
            probabilities,
        )

        print("\n========== RESULTAT ==========")
        print(f"Accuracy : {accuracy:.4f}")
        print(f"F1-score : {f1:.4f}")
        print(f"ROC-AUC  : {roc_auc:.4f}")

        print("\nClassification Report")
        print("------------------------------")
        print(
            classification_report(
                y_test,
                predictions,
            )
        )

        self.plot_confusion_matrix(
            y_test,
            predictions,
        )

        self.plot_roc_curve(
            X_test,
            y_test,
        )

        self.plot_feature_importance(
            X_test.columns,
        )

    def plot_confusion_matrix(
        self,
        y_test: pd.Series,
        predictions,
    ) -> None:
        """
        Sparar confusion matrix.
        """

        cm = confusion_matrix(
            y_test,
            predictions,
        )

        fig, ax = plt.subplots(figsize=FIGURE_SIZE)

        ConfusionMatrixDisplay(confusion_matrix=cm).plot(
            cmap="Blues",
            ax=ax,
        )

        fig.tight_layout()
        fig.savefig(CONFUSION_MATRIX)

        plt.close(fig)

    def plot_roc_curve(
        self,
        X_test: pd.DataFrame,
        y_test: pd.Series,
    ) -> None:
        """
        Sparar ROC-kurva.
        """

        fig, ax = plt.subplots(figsize=FIGURE_SIZE)

        RocCurveDisplay.from_estimator(
            self.model,
            X_test,
            y_test,
            ax=ax,
        )

        fig.tight_layout()
        fig.savefig(ROC_CURVE)

        plt.close(fig)

    def plot_feature_importance(
        self,
        feature_names,
    ) -> None:
        """
        Sparar Feature Importance.
        """

        importance = pd.DataFrame(
            {
                "Feature": feature_names,
                "Importance": self.model.feature_importances_,
            }
        )

        importance = importance.sort_values(
            by="Importance",
            ascending=False,
        ).head(TOP_FEATURES)

        fig, ax = plt.subplots(figsize=(10, 6))

        sns.barplot(
            data=importance,
            x="Importance",
            y="Feature",
            ax=ax,
        )

        ax.set_title(f"Top {TOP_FEATURES} Feature Importance")

        fig.tight_layout()
        fig.savefig(FEATURE_IMPORTANCE)

        plt.close(fig)

    def predict(
        self,
        patient_data: pd.DataFrame,
    ) -> tuple[int, float]:
        """
        Predikterar en ny patient.
        """

        if not self.is_trained:
            raise RuntimeError("Ingen modell är laddad eller tränad.")

        prediction = self.model.predict(patient_data)[0]

        probability = self.model.predict_proba(patient_data)[0][prediction]

        return prediction, probability

    def save_model(
        self,
        model_path: Path = MODEL_PATH,
    ) -> None:
        """
        Sparar modellen.
        """

        joblib.dump(
            self.model,
            model_path,
        )

    def load_model(
        self,
        model_path: Path = MODEL_PATH,
    ) -> None:
        """
        Läser in sparad modell.
        """

        self.model = joblib.load(model_path)

        self.is_trained = True

    def train_pipeline(
        self,
        X_train,
        X_test,
        y_train,
        y_test,
    ) -> None:
        """
        Kör hela träningsflödet.
        """

        self.train(
            X_train,
            y_train,
        )

        self.evaluate(
            X_test,
            y_test,
        )

        self.save_model()

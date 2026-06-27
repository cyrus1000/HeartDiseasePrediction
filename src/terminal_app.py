"""
src/terminal_app.py

Terminalbaserad applikation för Heart Disease AI.
"""

import pandas as pd

from config import (
    APP_TITLE,
    FEATURES,
    MENU_SEPARATOR,
    NEGATIVE_CLASS,
    POSITIVE_CLASS,
)
from data_processing import DataProcessor
from model_training import ModelTrainer
from utils import format_probability, print_section

PROMPTS = {
    "age": "Ålder (29–77 år)",
    "sex": "Kön (0 = Kvinna, 1 = Man)",
    "cp": (
        "Typ av bröstsmärta\n"
        "  0 = Typisk angina\n"
        "  1 = Atypisk angina\n"
        "  2 = Icke-anginös smärta\n"
        "  3 = Symtomfri"
    ),
    "trestbps": "Viloblodtryck (94–200 mmHg)",
    "chol": "Kolesterol (126–564 mg/dL)",
    "fbs": ("Fastesocker > 120 mg/dL\n" "  0 = Nej\n" "  1 = Ja"),
    "restecg": (
        "EKG i vila\n"
        "  0 = Normal\n"
        "  1 = ST-T-avvikelse\n"
        "  2 = Vänsterkammarhypertrofi"
    ),
    "thalach": "Maximal hjärtfrekvens (71–202)",
    "exang": ("Kärlkramp vid ansträngning\n" "  0 = Nej\n" "  1 = Ja"),
    "oldpeak": "Oldpeak / ST-sänkning (0.0–6.2)",
    "slope": ("ST-segmentets lutning\n" "  0 = Uppåt\n" "  1 = Plan\n" "  2 = Nedåt"),
    "ca": "Antal stora kärl (0–4)",
    "thal": (
        "Thalassemia\n"
        "  0 = Okänd\n"
        "  1 = Fast defekt\n"
        "  2 = Normal\n"
        "  3 = Reversibel defekt"
    ),
}

VALID_RANGES = {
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

class TerminalApp:
    """
    Terminalbaserat användargränssnitt.
    """

    def __init__(self) -> None:
        self.processor = DataProcessor()
        self.trainer = ModelTrainer()

    @property
    def model_ready(self) -> bool:
        """
        Returnerar True om modellen är tränad eller laddad.
        """
        return self.trainer.is_trained

    def train_model(self) -> None:
        """
        Tränar en ny modell.
        """

        print_section("Träning")

        try:
            X_train, X_test, y_train, y_test = self.processor.process()

            self.trainer.train_pipeline(
                X_train,
                X_test,
                y_train,
                y_test,
            )

            print("\n✓ Modellen har tränats och sparats.")

        except Exception as error:
            print(f"\nFel: {error}")

    def load_model(self) -> None:
        """
        Läser in en tidigare sparad modell.
        """

        print_section("Ladda modell")

        try:
            self.processor.load_data()
            self.trainer.load_model()

            print("\n✓ Modellen har laddats.")

        except FileNotFoundError:
            print("\nIngen sparad modell hittades.\n" "Träna först en modell.")

    def get_patient_data(self) -> pd.DataFrame:
        """
        Läser in patientens värden.
        """

        if self.processor.data is None:
            self.processor.load_data()

        patient = {}

        features = list(self.processor.data.columns)
        features.remove("target")

        print()

        for feature in features:

            while True:

                try:

                    minimum, maximum = VALID_RANGES[feature]

                    print(f"\n{PROMPTS[feature]}")
                    value = float(input("Ange värde: "))

                    if minimum <= value <= maximum:

                        patient[feature] = value
                        break

                    print(
                        f"\nFel! Ange ett värde mellan "
                        f"{minimum} och {maximum}."
                    )

                except ValueError:

                    print("\nFel! Ange ett numeriskt värde.")

        return pd.DataFrame([patient])

    def predict(self) -> None:
        """
        Gör en prediktion.
        """

        if not self.model_ready:

            print("\nIngen modell är tillgänglig.\n" "Välj alternativ 1 eller 2 först.")

            return

        print_section("Prediktion")

        try:

            patient = self.get_patient_data()

            prediction, probability = self.trainer.predict(patient)

            print()

            if prediction == 1:
                print(f"Prediktion : {POSITIVE_CLASS}")
            else:
                print(f"Prediktion : {NEGATIVE_CLASS}")

            print(f"Sannolikhet : " f"{format_probability(probability)}")

        except Exception as error:
            print(f"\nFel: {error}")

    @staticmethod
    def show_menu() -> None:
        """
        Skriver ut huvudmenyn.
        """

        print("\n")
        print(MENU_SEPARATOR)
        print(APP_TITLE)
        print(MENU_SEPARATOR)

        print("1. Träna ny modell")
        print("2. Ladda sparad modell")
        print("3. Gör prediktion")
        print("4. Avsluta")

    def run(self) -> None:
        """
        Startar applikationen.
        """

        actions = {
            "1": self.train_model,
            "2": self.load_model,
            "3": self.predict,
        }

        while True:

            self.show_menu()

            choice = input("\nVälj alternativ: ").strip()

            if choice == "4":
                print("\nProgrammet avslutas.")
                break

            action = actions.get(choice)

            if action:
                action()
            else:
                print("\nOgiltigt val. Försök igen.")

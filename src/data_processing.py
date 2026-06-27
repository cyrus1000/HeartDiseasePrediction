"""
src/data_processing.py

Ansvarar för:
- Inläsning av Heart Disease-datasetet
- Datarensning
- Exploratory Data Analysis (EDA)
- Förberedelse av data inför modellträning
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.model_selection import train_test_split

try:
    from src.config import (
        CORRELATION_MATRIX,
        DATASET_PATH,
        FIGURE_SIZE,
        PLOT_STYLE,
        RANDOM_STATE,
        TARGET_COLUMN,
        TARGET_DISTRIBUTION,
        TEST_SIZE,
    )
except ImportError:
    from config import (
        CORRELATION_MATRIX,
        DATASET_PATH,
        FIGURE_SIZE,
        PLOT_STYLE,
        RANDOM_STATE,
        TARGET_COLUMN,
        TARGET_DISTRIBUTION,
        TEST_SIZE,
    )


class DataProcessor:
    """
    Klass för inläsning, analys och förbehandling av Heart Disease-datasetet.
    """

    def __init__(self, dataset_path: Path = DATASET_PATH):
        self.dataset_path = dataset_path
        self.data: pd.DataFrame | None = None

    def load_data(self) -> pd.DataFrame:
        """
        Läser in datasetet från CSV-fil.
        """

        if not self.dataset_path.exists():
            raise FileNotFoundError(f"Dataset kunde inte hittas:\n{self.dataset_path}")

        self.data = pd.read_csv(self.dataset_path)

        return self.data

    def clean_data(self) -> pd.DataFrame:
        """
        Utför grundläggande datarensning.
        """

        if self.data is None:
            raise ValueError("Datasetet är inte inläst.")

        # Ta bort dubbletter
        self.data = self.data.drop_duplicates().reset_index(drop=True)

        # Konvertera objektkolumner till numeriska där det är möjligt
        object_columns = self.data.select_dtypes(include="object").columns

        for column in object_columns:
            try:
                self.data[column] = pd.to_numeric(self.data[column])
            except (TypeError, ValueError):
                pass

        # Hantera saknade värden
        numeric_columns = self.data.select_dtypes(include="number").columns

        for column in numeric_columns:
            if self.data[column].isnull().any():
                median = self.data[column].median()
                self.data[column] = self.data[column].fillna(median)

        return self.data

    def dataset_summary(self) -> None:
        """
        Skriver ut information om datasetet.
        """

        if self.data is None:
            raise ValueError("Datasetet är inte inläst.")

        print("\n========== DATASET ==========")
        print(self.data.head())

        print("\n========== INFO ==========")
        self.data.info()

        print("\n========== DESCRIBE ==========")
        print(self.data.describe())

        print("\n========== MISSING VALUES ==========")
        print(self.data.isnull().sum())

    def plot_target_distribution(self) -> None:
        """
        Sparar fördelningen av target-klassen.
        """

        if self.data is None:
            raise ValueError("Datasetet är inte inläst.")

        plt.style.use(PLOT_STYLE)

        plt.figure(figsize=FIGURE_SIZE)

        sns.countplot(
            data=self.data,
            x=TARGET_COLUMN,
        )

        plt.title("Target Distribution")
        plt.xlabel("Target")
        plt.ylabel("Count")

        plt.tight_layout()
        plt.savefig(TARGET_DISTRIBUTION)
        plt.close()

    def plot_correlation_matrix(self) -> None:
        """
        Sparar korrelationsmatrisen.
        """

        if self.data is None:
            raise ValueError("Datasetet är inte inläst.")

        plt.style.use(PLOT_STYLE)

        plt.figure(figsize=(12, 10))

        correlation = self.data.corr(numeric_only=True)

        sns.heatmap(
            correlation,
            cmap="coolwarm",
            annot=False,
            square=True,
            linewidths=0.5,
        )

        plt.title("Correlation Matrix")

        plt.tight_layout()
        plt.savefig(CORRELATION_MATRIX)
        plt.close()

    def exploratory_data_analysis(self) -> None:
        """
        Utför samtliga EDA-steg.
        """

        self.dataset_summary()
        self.plot_target_distribution()
        self.plot_correlation_matrix()

    def prepare_data(
        self,
    ) -> tuple[
        pd.DataFrame,
        pd.DataFrame,
        pd.Series,
        pd.Series,
    ]:
        """
        Delar upp datasetet i tränings- och testdata.
        """

        if self.data is None:
            raise ValueError("Datasetet är inte inläst.")

        if TARGET_COLUMN not in self.data.columns:
            raise ValueError(f"Kolumnen '{TARGET_COLUMN}' saknas.")

        X = self.data.drop(columns=[TARGET_COLUMN])
        y = self.data[TARGET_COLUMN]

        return train_test_split(
            X,
            y,
            test_size=TEST_SIZE,
            random_state=RANDOM_STATE,
            stratify=y,
        )

    def process(
        self,
    ) -> tuple[
        pd.DataFrame,
        pd.DataFrame,
        pd.Series,
        pd.Series,
    ]:
        """
        Kör hela dataflödet.
        """

        self.load_data()
        self.clean_data()
        self.exploratory_data_analysis()

        return self.prepare_data()

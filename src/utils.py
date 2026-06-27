"""
src/utils.py

Gemensamma hjälpfunktioner för projektet.
"""

from pathlib import Path

import pandas as pd


def file_exists(path: Path) -> bool:
    """
    Kontrollerar om en fil existerar.

    Parametrar
    ----------
    path : Path
        Sökväg till filen.

    Returnerar
    ----------
    bool
    """
    return path.exists()


def print_section(title: str):
    """
    Skriver ut en rubrik i terminalen.
    """

    print("\n" + "=" * 50)
    print(title.upper())
    print("=" * 50)


def save_dataframe(df: pd.DataFrame, path: Path):
    """
    Sparar en DataFrame till CSV.
    """

    df.to_csv(path, index=False)


def load_dataframe(path: Path) -> pd.DataFrame:
    """
    Läser in en CSV-fil som DataFrame.
    """

    return pd.read_csv(path)


def format_probability(probability: float) -> str:
    """
    Formaterar sannolikheten till procent.

    Exempel:
        0.87342 -> 87.34 %
    """

    return f"{probability * 100:.2f} %"

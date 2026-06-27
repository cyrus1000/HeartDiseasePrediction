# Heart Disease AI Prediction

Detta projekt utvecklades som en del av en kurs i artificiell intelligens och maskininlärning. Projektet demonstrerar ett komplett arbetsflöde – från dataanalys och modellträning till prediktion via både en terminalbaserad applikation och en webbapplikation byggd med Streamlit.

---

# Projektbeskrivning

Projektet har utvecklats som en del av kursen i AI och maskininlärning.

Syftet är att:

- läsa in och analysera Heart Disease Dataset
- utföra datarensning
- genomföra Exploratory Data Analysis (EDA)
- träna en maskininlärningsmodell
- utvärdera modellens prestanda
- använda modellen för att göra prediktioner på nya patienter

Projektet är uppbyggt enligt objektorienterade principer där varje klass har ett tydligt ansvar.

---

# Projektstruktur

```
project/
│
├── data/
│   └── heart.csv
│
├── models/
│   └── heart_disease_model.pkl
│
├── reports/
│   └── figures/
│       ├── confusion_matrix.png
│       ├── correlation_matrix.png
│       ├── feature_importance.png
│       ├── roc_curve.png
│       └── target_distribution.png
│
├──src/
    ├── config.py
    ├── data_processing.py
    ├── main.py
    ├── model_training.py
    ├── streamlit_app.py
    ├── terminal_app.py
    └── utils.py
│
├── requirements.txt
├── README.md
└── report.pdf
```

---

# Installation

Klona projektet

```bash
git clone <repository-url>
```

Gå till projektmappen

```bash
cd project
```

Installera beroenden

```bash
pip install -r requirements.txt
```

---

# Starta programmet

Starta terminalapplikationen

```bash
python src/main.py
```

# Starta Streamlit

Projektet innehåller även en webbapplikation byggd med Streamlit.

Starta den med:

```bash
streamlit run src/streamlit_app.py
```

Webbapplikationen gör det möjligt att:

- träna modellen
- ladda en sparad modell
- göra prediktioner
- visa resultat i ett grafiskt gränssnitt
- visa modellens utvärderingsdiagram

---

# Notebookar

Projektet innehåller två Jupyter Notebookar:

- HeartDiseaseEDA.ipynb
- analysis.ipynb

Notebookarna används för att:

- utföra Exploratory Data Analysis (EDA)
- visualisera datasetet
- analysera modellens prestanda
- dokumentera arbetsprocessen

---

# Funktioner

Programmet kan:

- läsa in Heart Disease Dataset
- rensa data
- analysera datasetet
- skapa diagram
- dela upp tränings- och testdata
- träna en Random Forest-modell
- utvärdera modellen
- spara modellen
- ladda en tidigare sparad modell
- göra prediktioner för nya patienter

---

# Maskininlärningsmodell

Projektet använder:

**Random Forest Classifier**

Anledningen till valet är att modellen:

- fungerar mycket bra på klassificeringsproblem
- kräver liten dataskalning
- är robust mot brus
- hanterar många variabler effektivt
- kan visa feature importance

---

# Utvärdering

Modellen utvärderas med:

- Accuracy
- Classification Report
- Confusion Matrix
- F1-score
- ROC-AUC
- Feature Importance

Diagram sparas automatiskt i mappen:

```
reports/figures/
```

---

# Objektorienterad struktur

Projektet använder följande klasser:

### DataProcessor

Ansvarar för:

- inläsning
- datarensning
- EDA
- uppdelning av tränings- och testdata

### ModelTrainer

Ansvarar för:

- träning
- utvärdering
- prediktion
- sparande av modell

### TerminalApp

Ansvarar för:

- terminalmeny
- användarinmatning
- presentation av resultat

---

# Använda bibliotek

- pandas
- matplotlib
- seaborn
- scikit-learn
- joblib
- numpy

---

# Resultat

Efter träning genereras bland annat:

- Correlation Matrix
- Target Distribution
- Confusion Matrix
- ROC Curve
- Feature Importance

Den tränade modellen sparas automatiskt för framtida användning.

---

# Framtida förbättringar

Projektet kan vidareutvecklas genom att:

- distribuera Streamlit-applikationen i molnet
- testa fler maskininlärningsmodeller (t.ex. XGBoost)
- optimera hyperparametrar med GridSearchCV
- lägga till korsvalidering (Cross Validation)
- utveckla ett REST API för prediktioner

---

# Författare

AI-projekt i Python – Heart Disease Prediction.

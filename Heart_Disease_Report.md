
##                    Heart Disease Prediction med hjälp av maskininlärning
Cyrus Bandani
Python Programmering med AI
20260627

## 1. Introduktion

Artificiell intelligens (AI) och maskininlärning används idag inom många områden för att analysera data och stödja beslutsfattande. Inom hälso- och sjukvården kan maskininlärning användas för att identifiera mönster i patientdata och bidra till en tidigare upptäckt av olika sjukdomar.

Syftet med detta projekt var att utveckla en AI-baserad applikation som kan förutsäga risken för hjärtsjukdom med hjälp av maskininlärning. Projektet omfattade hela arbetsflödet, från dataanalys och dataförbehandling till modellträning, utvärdering och prediktion. Som en del av projektkraven skulle ett användargränssnitt implementeras med hjälp av ett av de alternativ som angavs i kursuppgiften. I detta projekt implementerades två av dessa alternativ: en terminalbaserad applikation och en webbapplikation utvecklad med Streamlit.

## 1. Dataset

Datasetet tillhandahölls av kursens lärare som en del av projektuppgiften. Det består av 302 observationer och 14 variabler, där 13 variabler används som indata (features) och en variabel (target) används som målvariabel för att ange om en patient har hjärtsjukdom eller inte.

Variablerna beskriver medicinska och fysiologiska egenskaper såsom ålder, kön, blodtryck, kolesterolnivå, maximal hjärtfrekvens och andra kliniska parametrar. Innan modellen tränades analyserades datasetet genom att kontrollera datatyper, statistiska sammanfattningar samt förekomsten av saknade värden. Denna analys låg till grund för den fortsatta dataförbehandlingen och modellutvecklingen.

## 3. Val av modell

I detta projekt valdes Random Forest Classifier som maskininlärningsmodell. Random Forest är en klassificeringsmodell som bygger flera beslutsträd och kombinerar deras resultat för att skapa en stabil och tillförlitlig prediktion.

Modellen valdes eftersom den är robust, fungerar väl för klassificeringsproblem och kan hantera både numeriska och kategoriska variabler utan omfattande dataförbehandling. En ytterligare fördel är att modellen kan visa vilka variabler som har störst betydelse för prediktionen genom så kallad Feature Importance.

Datasetet delades upp i 80 % träningsdata och 20 % testdata. Modellen tränades med träningsdatan och utvärderades därefter med testdatan för att bedöma dess prestanda.

## 4. Resultat och utvärdering

Efter träningen utvärderades modellen med hjälp av Accuracy, F1-score och ROC-AUC. Resultaten visar att modellen har en god förmåga att klassificera patienter med och utan hjärtsjukdom.

| Utvärderingsmått | Resultat |
| ---------------- | -------: |
| Accuracy         |   75,4 % |
| F1-score         |     0,78 |
| ROC-AUC          |     0,87 |

Utöver dessa nyckeltal genererades även en Confusion Matrix och ett diagram över Feature Importance. Dessa visualiseringar användes för att analysera modellens prestanda och identifiera vilka variabler som hade störst betydelse för prediktionen.

## 5. Etisk reflektion

Det dataset som användes i projektet tillhandahölls av kursens lärare och innehåller medicinska uppgifter om patienter. Vid användning av sådana data är det viktigt att beakta frågor som datakvalitet, integritet och risken för bias. Om datasetet inte är representativt för olika grupper av patienter kan modellen ge mindre tillförlitliga prediktioner för vissa individer.

AI-modeller kan fungera som ett värdefullt beslutsstöd inom hälso- och sjukvården, men de bör inte användas som ersättning för medicinsk expertis. En felaktig prediktion kan påverka både patientens behandling och vårdpersonalens beslut. Därför bör modellens resultat alltid tolkas tillsammans med medicinsk bedömning och annan relevant information.

Det är också viktigt att patientdata hanteras på ett säkert sätt och att gällande regler för dataskydd och integritet följs. En ansvarsfull användning av AI innebär att modellen används som ett stöd för beslutsfattande, samtidigt som den slutliga bedömningen alltid görs av kvalificerad vårdpersonal.

## 6. Slutsats

Syftet med projektet var att utveckla en AI-baserad applikation för att prediktera hjärtsjukdom med hjälp av maskininlärning. Genom att analysera ett dataset med patientinformation tränades och utvärderades en Random Forest-modell som uppnådde goda resultat utifrån de valda utvärderingsmåtten.

Projektet resulterade i en fungerande lösning där både en terminalbaserad applikation och en webbapplikation med Streamlit implementerades. Arbetet visar hur maskininlärning kan användas för att skapa ett beslutsstöd inom hälsoområdet, samtidigt som det är viktigt att modellens resultat alltid används tillsammans med medicinsk expertis. Projektet har gett en ökad förståelse för hela processen – från dataanalys och modellträning till utveckling av en färdig applikation.

## Referenser

Scikit-learn Documentation
Pandas Documentation
Streamlit Documentation

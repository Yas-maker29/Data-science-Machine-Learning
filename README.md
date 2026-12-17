# 🔎 Berufsgruppen-Klassifikation von Stellenanzeigen mit Machine Learning

Ein Machine-Learning-Projekt, das Stellenanzeigen **automatisch einer Berufsgruppe zuordnet**, nur anhand des Jobtitels.
Beispiel: *„MINIJOB als Kommissionierer (m/w/d)“* → **Lagerlogistik**

> **Semesterarbeit** im Fach Data Science an der HTW Berlin
> **Allein entwickelt** von Yasmine (Aya) Bergaoui

---

## 📊 Ergebnis auf einen Blick

| Sprint | Ansatz | Accuracy |
|---|---|---|
| 2 | TF-IDF + Logistic Regression (einzelne Berufe) | 37 % |
| 4 | TF-IDF + K-Nearest Neighbors (einzelne Berufe) | 47 % |
| 3 | **Sentence Embeddings + Logistic Regression** (30 Berufsgruppen) | **89 %** |
| 5 | Sentence Embeddings + K-Nearest Neighbors (30 Berufsgruppen) | 86 % |

**Wichtigste Erkenntnis:** Die schwachen Ergebnisse am Anfang lagen nicht am Modell, sondern an den Daten: Viele Berufe hatten nur 1–2 Beispiele. Mit semantischen Embeddings und einer sinnvollen Gruppierung in Berufsgruppen stieg die Accuracy von 37 % auf 89 %.

---

## 🎯 Problemstellung

Stellenanzeigen haben sehr unterschiedliche Titel, z. B. mit Ortsnamen, Gender-Zusätzen oder Werbung („MINIJOB“, „ab sofort“). Für Jobportale und Arbeitsmarkt-Analysen ist es nützlich, jede Anzeige automatisch einer einheitlichen Berufsgruppe zuzuordnen.

**Ziel:** Vorhersage der Berufsgruppe (`beruf`) aus dem Jobtitel (`titel`).

---

## 🔄 Vorgehen (CRISP-DM, 5 Sprints)

### Sprint 1: Business & Data Understanding
- Datenerhebung über die **Jobsuche-API der Bundesagentur für Arbeit** (`/pc/v4/jobs`)
- ca. **5.000 Stellenanzeigen** mit Jobtitel und Berufsbezeichnung
- Explorative Analyse: Datentypen, fehlende Werte, Klassenverteilung, Baseline (häufigste Klasse)
- Datenbereinigung: fehlende Werte und Duplikate entfernen

### Sprint 2: Erstes Modell (Logistic Regression)
- Text-Vektorisierung mit **TF-IDF** (max. 5.000 Features)
- Train/Test-Split 80/20
- Ergebnis: **37 % Accuracy**
- Analyse: sehr viele Klassen mit nur 1–2 Beispielen → Precision/Recall oft 0

### Sprint 3: NLP-Pipeline mit Embeddings ⭐
- Preprocessing: Kleinschreibung, Entfernen von Gender-Zusätzen (`(m/w/d)`) und Sonderzeichen per Regex
- **Sentence Embeddings** mit `paraphrase-multilingual-MiniLM-L12-v2`: Das Modell versteht die *Bedeutung* der Titel, nicht nur einzelne Wörter
- **KMeans-Clustering** (45 Cluster) gruppiert ähnliche Berufe automatisch
- Automatische Benennung der Cluster über die häufigsten Wörter (mit Stopword-Filter)
- Entfernen kleiner Cluster (< 10 Beispiele) → **30 Berufsgruppen**
- Logistic Regression auf den Embeddings → **89 % Accuracy** (Macro-F1: 0,88)
- Modell wird mit `joblib` gespeichert und kann neue Jobtitel vorhersagen

### Sprint 4: Modellvergleich mit KNN
- TF-IDF + **K-Nearest Neighbors** auf den ursprünglichen Berufen
- Ergebnis: **47 % Accuracy**

### Sprint 5: KNN mit Embeddings
- Gleiche Pipeline wie Sprint 3, aber mit KNN als Klassifikator
- Ergebnis: **86 % Accuracy** (Macro-F1: 0,84), also etwas schlechter als Logistic Regression

---

## 🛠️ Technologien

| Bereich | Werkzeuge |
|---|---|
| Sprache | Python 3 |
| Datenerhebung | `requests`, REST-API der Bundesagentur für Arbeit |
| Datenverarbeitung | pandas, NumPy, Regex |
| NLP | sentence-transformers (multilingual MiniLM), TF-IDF |
| Machine Learning | scikit-learn: Logistic Regression, KNN, KMeans, LabelEncoder |
| Evaluation | Accuracy, Precision, Recall, F1-Score, Classification Report |
| Umgebung | Jupyter Notebook |
| Methode | CRISP-DM |

---

## 📁 Dateien

| Datei | Inhalt |
|---|---|
| `sprint1_data_understanding-checkpoint.ipynb` | Datenerhebung, Exploration, Bereinigung |
| `sprint1_jobs.csv` | Datensatz (ca. 5.000 Stellenanzeigen) |
| `Sprint2_LogisticRegression-checkpoint.ipynb` | TF-IDF + Logistic Regression |
| `Sprint3_new_version_of_LogisticRegression-checkpoint.ipynb` | Embeddings + Clustering + Logistic Regression ⭐ |
| `Sprint4_KNN_Textklassifikation.ipynb-checkpoint.ipynb` | TF-IDF + KNN |
| `Sprint5_new_version_of_KNNmodell-checkpoint.ipynb` | Embeddings + Clustering + KNN |

---

## 🚀 Ausführen

```bash
git clone https://github.com/Yas-maker29/data-science-semesterarbeit.git
cd data-science-semesterarbeit
pip install pandas numpy scikit-learn sentence-transformers joblib requests jupyter
jupyter notebook
```

Dann die Notebooks in der Reihenfolge der Sprints öffnen. Der Datensatz `sprint1_jobs.csv` ist enthalten, Sprint 1 muss also nicht erneut ausgeführt werden.

---

## 💡 Ausblick

- Hyperparameter-Optimierung (z. B. Anzahl der Cluster, `k` bei KNN) mit Cross-Validation
- Weitere Modelle testen (z. B. SVM, Fine-Tuning eines Transformer-Modells)
- Zusätzliche Merkmale wie die Stellenbeschreibung nutzen
- Bereitstellung als kleine Web-API

---

## 📌 Datenquelle

Die Daten stammen aus der öffentlichen Jobsuche-API der Bundesagentur für Arbeit und werden hier nur zu Studienzwecken verwendet.

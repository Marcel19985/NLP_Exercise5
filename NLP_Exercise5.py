
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns

def read_lyrics_linewise(path):
    with open(path, encoding="utf-8") as f:
        lines = [line.strip() for line in f.readlines()] # jede Zeile = ein Song, leere Zeilen entfernen
    return [l for l in lines if l]  # nur nicht-leere Zeilen

def plot_confusion_matrix(cm, labels, title): # plot von confusion matrix
    plt.figure(figsize=(6,4)) # neue Figure mit fester Größe (6x4 Inch)
    sns.heatmap(
        cm, #Confusion-Matrix als 2D-Array
        annot=True, # Zahlen in den Zellen anzeigen
        fmt="d", # Format der Zahlen: 'd' = integer
        cmap="Blues", # Farbschema (Blau-Töne)
        xticklabels=labels, # Beschriftung der Spalten (Predicted)
        yticklabels=labels # Beschriftung der Zeilen
    )
    # Achsenbeschriftungen für bessere Lesbarkeit:
    plt.xlabel("Predicted")
    plt.ylabel("True")

    plt.title(title) # Titel des Plots, z. B. "Confusion Matrix – Experiment A"
    plt.tight_layout() # Layout automatisch optimieren (Abstände anpassen)
    plt.show()

taylor_file = "swift_corpus.txt"
dylan_file = "dylan_corpus.txt"

taylor_lyrics = read_lyrics_linewise(taylor_file)
dylan_lyrics = read_lyrics_linewise(dylan_file)

print(f"Länge Taylor-Songs: {len(taylor_lyrics)}")
print(f"Länge Dylan-Songs:  {len(dylan_lyrics)}")

texts  = taylor_lyrics + dylan_lyrics # Liste der Songtexte beider Künstler: zuerst taylor songs und dann dylan
labels = (["taylor"] * len(taylor_lyrics)) + (["dylan"] * len(dylan_lyrics)) # Liste der gleichen Länge wie texts, ["taylor", "taylor", "taylor", ...]

print(f"Länge Gesamt-Dokumente (Taylor und Dylan: {len(texts)}")
print("Erster Dylan-Song:\n", dylan_lyrics[0][:200], "...")

# ---------- 2) Train/Test-Split ----------

X_train, X_test, y_train, y_test = train_test_split(
    texts,
    labels,
    test_size=0.2,
    random_state=42, # Reproduzierbarkeit
    stratify=labels
)

# ---------- 3) Hilfsfunktion für ein Experiment ----------

def run_experiment(vectorizer, name):
    print(f"\n=== Experiment: {name} ===")

    # Texte vektorisieren: Texte in numerische Feature-Vektoren umwandeln:
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    # Naive Bayes trainieren:
    clf = MultinomialNB()
    clf.fit(X_train_vec, y_train)

    # Vorhersagen
    y_pred = clf.predict(X_test_vec) # Vorhersagen für die Testdaten

    # Metriken
    acc = accuracy_score(y_test, y_pred)
    print(f"Accuracy: {acc:.3f}")

    # Confusion Matrix in Konsole:
    cm = confusion_matrix(y_test, y_pred, labels=["taylor", "dylan"])
    print("Confusion Matrix (Zeilen = true, Spalten = predicted)")
    print("Labels-Reihenfolge: ['taylor', 'dylan']")
    print(cm)

    # Confusion Matrix schöner als Bild:
    plot_confusion_matrix(
        cm,
        labels=["taylor", "dylan"],
        title=f"Confusion Matrix – {name}"
    )

    print("\nClassification report:")
    print(classification_report(y_test, y_pred, target_names=["taylor", "dylan"]))


# ---------- 4) Experiment A: ohne Stopwörter ----------
# # CountVectorizer wandelt Text in ein Bag-of-Words-Modell um
vectorizer_a = CountVectorizer(
    lowercase=True,   # Standard: alles klein
    # keine Stopwörter → reine Bag-of-Words
)

run_experiment(vectorizer_a, "A: Ohne Stopwörter")


# ---------- 5) Experiment B: mit englischen Stopwörtern ----------

vectorizer_b = CountVectorizer(
    lowercase=True,
    stop_words='english' # englische Stopwörter entfernen
)

run_experiment(vectorizer_b, "B: Mit englischen Stopwörtern")
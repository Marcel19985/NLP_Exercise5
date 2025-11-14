
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns

def read_lyrics_linewise(path):
    with open(path, encoding="utf-8") as f:
        # jede Zeile = ein Song, leere Zeilen werden entfernt
        lines = [line.strip() for line in f.readlines()]
    return [l for l in lines if l]  # nur nicht-leere Zeilen

def plot_confusion_matrix(cm, labels, title): # plot von confusion matrix
    plt.figure(figsize=(6,4))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels
    )
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title(title)
    plt.tight_layout()
    plt.show()

taylor_file = "swift_corpus.txt"
dylan_file = "dylan_corpus.txt"

taylor_lyrics = read_lyrics_linewise(taylor_file)
dylan_lyrics = read_lyrics_linewise(dylan_file)

print(f"Taylor-Songs: {len(taylor_lyrics)}")
print(f"Dylan-Songs:  {len(dylan_lyrics)}")

texts  = taylor_lyrics + dylan_lyrics
labels = (["taylor"] * len(taylor_lyrics)) + (["dylan"] * len(dylan_lyrics))

print(f"Gesamt-Dokumente: {len(texts)}")
print("Erster Dylan-Song:\n", dylan_lyrics[0][:200], "...")

# ---------- 2) Train/Test-Split ----------

X_train, X_test, y_train, y_test = train_test_split(
    texts,
    labels,
    test_size=0.2,
    random_state=42,
    stratify=labels
)

# ---------- 3) Hilfsfunktion für ein Experiment ----------

def run_experiment(vectorizer, name):
    print(f"\n=== Experiment: {name} ===")

    # Texte vektorisieren
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    # Naive Bayes trainieren
    clf = MultinomialNB()
    clf.fit(X_train_vec, y_train)

    # Vorhersagen
    y_pred = clf.predict(X_test_vec)

    # Metriken
    acc = accuracy_score(y_test, y_pred)
    print(f"Accuracy: {acc:.3f}")

    cm = confusion_matrix(y_test, y_pred, labels=["taylor", "dylan"])
    print("Confusion Matrix (Zeilen = true, Spalten = predicted)")
    print("Labels-Reihenfolge: ['taylor', 'dylan']")
    print(cm)

    plot_confusion_matrix(
        cm,
        labels=["taylor", "dylan"],
        title=f"Confusion Matrix – {name}"
    )

    print("\nClassification report:")
    print(classification_report(y_test, y_pred, target_names=["taylor", "dylan"]))


# ---------- 4) Experiment A: ohne Stopwörter ----------

vectorizer_a = CountVectorizer(
    lowercase=True,   # Standard: alles klein
    # keine Stopwörter → reine Bag-of-Words
)

run_experiment(vectorizer_a, "A: Ohne Stopwörter")


# ---------- 5) Experiment B: mit englischen Stopwörtern ----------

vectorizer_b = CountVectorizer(
    lowercase=True,
    stop_words='english'   # englische Stopwörter entfernen
)

run_experiment(vectorizer_b, "B: Mit englischen Stopwörtern")


# ---------- 6) Beispielvorhersage ----------

def predict_example(text, vectorizer, clf):
    """
    Kleines Helferlein, um einen einzelnen Songtext zu klassifizieren.
    Achtung: vectorizer und clf müssen vom selben Experiment stammen.
    """
    X_vec = vectorizer.transform([text])
    return clf.predict(X_vec)[0]
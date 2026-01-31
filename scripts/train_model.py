# scripts/train_model.py
import pandas as pd
import numpy as np
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    roc_auc_score
)
from sklearn.utils.class_weight import compute_class_weight

import warnings
warnings.filterwarnings("ignore")

# ─── CONFIG ────────────────────────────────────────────────────────────────
INPUT_PATH = r"C:\Users\amand\Desktop\feedback_analysis_system\data\processed\cleaned_feedback.csv"
MODEL_DIR = "models/"
VECTORIZER_PATH = f"{MODEL_DIR}tfidf_vectorizer.pkl"
MODEL_PATH = f"{MODEL_DIR}best_sentiment_model.pkl"

# ─── Load cleaned data ─────────────────────────────────────────────────────
print("Loading cleaned dataset...")
df = pd.read_csv(INPUT_PATH)

# Drop any bad rows
df = df[df['cleaned_text'].notna() & (df['cleaned_text'].str.strip() != '')]

X = df['cleaned_text']
y = df['Sentiment']

print(f"Dataset size: {len(X)} samples")
print("Sentiment distribution:\n", y.value_counts(normalize=True).round(3))

# ─── TF-IDF Vectorization ──────────────────────────────────────────────────
print("\nCreating TF-IDF features (uni-grams + bi-grams)...")
vectorizer = TfidfVectorizer(
    #max_features=10000,          # limit vocabulary size to avoid overfitting
    ngram_range=(1, 2),         # uni-grams + bi-grams (e.g. "very good")
    #min_df=1,                   # ← CHANGE THIS: 1 instead of 2 (allow single occurrence)
    stop_words=None             # already removed in preprocessing
)


X_tfidf = vectorizer.fit_transform(X)

# ─── Train / Test Split ────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X_tfidf, y,
    test_size=0.25,             # 75% train, 25% test
    random_state=42,
    stratify=y                  # keep same class ratio in train/test
)

print(f"\nTrain size: {X_train.shape[0]} | Test size: {X_test.shape[0]}")

class_weights = compute_class_weight('balanced', classes=np.unique(y_train), y=y_train)
class_weight_dict = dict(zip(np.unique(y_train), class_weights))

# ─── Train & Evaluate Models ───────────────────────────────────────────────
models = {
    "Random Forest": RandomForestClassifier(n_estimators=300,class_weight=class_weight_dict, random_state=42),
    "Logistic Regression": LogisticRegression(max_iter=2000,class_weight=class_weight_dict, random_state=42),
    "Decision Tree": DecisionTreeClassifier(random_state=42)
}

best_model = None
best_accuracy = 0
best_name = ""

for name, model in models.items():
    print(f"\nTraining {name}...")
    model.fit(X_train, y_train)

    # Predict on test set
    y_pred = model.predict(X_test)

    # Metrics
    acc = accuracy_score(y_test, y_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(y_test, y_pred, average='weighted')
    report = classification_report(y_test, y_pred)

    print(f"{name} Results:")
    print(f"  Accuracy: {acc:.4f}")
    print(f"  Precision: {prec:.4f} | Recall: {rec:.4f} | F1: {f1:.4f}")
    print("\nClassification Report:\n", report)

    # ROC-AUC (binary classification)
    y_prob = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else None
    if y_prob is not None:
        auc = roc_auc_score(y_test.map({'Positive': 1, 'Negative': 0}), y_prob)
        print(f"  ROC-AUC: {auc:.4f}")

    # Track best model
    if acc > best_accuracy:
        best_accuracy = acc
        best_model = model
        best_name = name

# ─── Save best model & vectorizer ──────────────────────────────────────────
print(f"\nBest model: {best_name} with accuracy {best_accuracy:.4f}")
joblib.dump(vectorizer, VECTORIZER_PATH)
joblib.dump(best_model, MODEL_PATH)
print("Saved:")
print(f"  Vectorizer → {VECTORIZER_PATH}")
print(f"  Model      → {MODEL_PATH}")
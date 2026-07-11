"""
models.py

Trains several different classification algorithms on the same data
so they can be fairly compared, instead of relying on just one model.
This is the "backend" logic — no UI code lives here.
"""
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
import pandas as pd


def get_models():
    """Returns a dictionary of untrained models to compare."""
    return {
        "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=5),
        "Logistic Regression": LogisticRegression(max_iter=200),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Support Vector Machine": SVC(probability=True, random_state=42),
    }


def train_all_models(X_train, y_train):
    """Trains every model in get_models() and returns them trained."""
    models = get_models()
    for name, model in models.items():
        model.fit(X_train, y_train)
    return models


def compare_models(models, X_test, y_test):
    """Evaluates every trained model and returns a comparison table,
    sorted by accuracy so the best model shows first."""
    rows = []
    for name, model in models.items():
        preds = model.predict(X_test)
        rows.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test, preds),
            "Precision": precision_score(y_test, preds, average='macro'),
            "Recall": recall_score(y_test, preds, average='macro'),
            "F1 Score": f1_score(y_test, preds, average='macro'),
        })
    return pd.DataFrame(rows).sort_values("Accuracy", ascending=False).reset_index(drop=True)

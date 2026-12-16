"""Train/evaluate a demo credit-default classifier with a held-out test set."""
from pathlib import Path
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = ["LIMIT_BAL", "PAY_0", "BILL_AMT1", "PAY_AMT1"]
TARGET = "DEFAULT_NEXT_MONTH"
DATA = Path(__file__).resolve().parent / "data" / "credit.csv"
CASES = {
    "On-time example": [200000, -1, 12000, 12000],
    "Two-month delay example": [30000, 2, 28500, 1000],
}


def run_model():
    data = pd.read_csv(DATA)
    train_x, test_x, train_y, test_y = train_test_split(
        data[FEATURES], data[TARGET], test_size=0.2, random_state=42, stratify=data[TARGET]
    )
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    models = {"Majority baseline": DummyClassifier(strategy="most_frequent"),
              "Logistic regression": model}
    metrics, matrix = {}, None
    for name, estimator in models.items():
        estimator.fit(train_x, train_y)
        scores = estimator.predict_proba(test_x)[:, 1]
        labels = (scores >= 0.50).astype(int)
        metrics[name] = {
            "Accuracy": accuracy_score(test_y, labels),
            "ROC-AUC": roc_auc_score(test_y, scores),
            "Average precision": average_precision_score(test_y, scores),
            "Default recall": recall_score(test_y, labels),
        }
        if estimator is model:
            matrix = confusion_matrix(test_y, labels, labels=[0, 1])
    return model, metrics, matrix


def estimate(model, values):
    return float(model.predict_proba(pd.DataFrame([values], columns=FEATURES))[0, 1])


if __name__ == "__main__":
    model, metrics, matrix = run_model()
    print("Held-out test set: 6,000 records; threshold 0.50")
    print(pd.DataFrame(metrics).T.round(4).to_string())
    print("Confusion matrix (actual rows, predicted columns, 0 then 1):")
    print(matrix)
    for name, values in CASES.items():
        print(f"{name}: model score {estimate(model, values):.1%}")

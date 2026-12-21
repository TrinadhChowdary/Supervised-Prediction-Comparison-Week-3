from pathlib import Path
import sys

import numpy as np
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)

def main():
    data = load_wine()
    X, y = data.data, data.target

    # Keep a final test set untouched during model selection.
    X_dev, X_test, y_dev, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_dev, y_dev, test_size=0.25, random_state=42, stratify=y_dev
    )

    models = {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=3000, random_state=42))
        ]),
        "KNN (k=5)": Pipeline([
            ("scaler", StandardScaler()),
            ("model", KNeighborsClassifier(n_neighbors=5))
        ]),
        "SVM (RBF)": Pipeline([
            ("scaler", StandardScaler()),
            ("model", SVC(kernel="rbf"))
        ])
    }

    lines = [
        "WEEK 03 – CLASSIFICATION RESULTS",
        f"Dataset: sklearn Wine dataset | samples={len(y)} | features={X.shape[1]} | classes={len(np.unique(y))}",
        f"Split: development={len(y_dev)}, held-out test={len(y_test)}; development split into train={len(y_train)}, validation={len(y_val)}",
        "Validation accuracy:"
    ]

    fitted = {}
    scores = {}
    for name, pipeline in models.items():
        pipeline.fit(X_train, y_train)
        pred = pipeline.predict(X_val)
        score = accuracy_score(y_val, pred)
        fitted[name] = pipeline
        scores[name] = score
        lines.append(f"  {name}: {score:.4f}")

    selected_name = max(scores, key=scores.get)
    selected_model = fitted[selected_name]
    # Refit selected pipeline on all development data before final test evaluation.
    selected_model.fit(X_dev, y_dev)
    test_pred = selected_model.predict(X_test)
    lines += [
        f"Selected by validation accuracy: {selected_name}",
        f"Held-out test accuracy: {accuracy_score(y_test, test_pred):.4f}",
        "Held-out test confusion matrix:",
        str(confusion_matrix(y_test, test_pred)),
        "Held-out test classification report:",
        classification_report(y_test, test_pred, target_names=data.target_names, zero_division=0)
    ]

    content = "\n".join(lines)
    print(content)
    (OUT / "classification_results.txt").write_text(content, encoding="utf-8")

if __name__ == "__main__":
    main()

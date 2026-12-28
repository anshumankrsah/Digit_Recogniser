"""A reproducible 8x8 handwritten digit classifier using scikit-learn."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
from sklearn.datasets import load_digits
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def evaluate(random_state: int = 42):
    dataset = load_digits()
    x_train, x_test, y_train, y_test = train_test_split(
        dataset.data, dataset.target, test_size=0.2,
        random_state=random_state, stratify=dataset.target
    )
    # Fit both scaler and classifier on the training split only.
    model = make_pipeline(StandardScaler(), SVC(C=10, gamma="scale"))
    model.fit(x_train, y_train)
    predicted = model.predict(x_test)
    report = {
        "dataset": "sklearn.datasets.load_digits (8x8 images)",
        "seed": random_state,
        "train_samples": len(x_train),
        "test_samples": len(x_test),
        "accuracy": float(accuracy_score(y_test, predicted)),
        "classification_report": classification_report(y_test, predicted, output_dict=True, zero_division=0),
        "confusion_matrix": confusion_matrix(y_test, predicted, labels=np.arange(10)).tolist(),
    }
    return model, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("digit_metrics.json"))
    args = parser.parse_args()
    _, report = evaluate()
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Test accuracy: {report['accuracy']:.2%} ({report['test_samples']} test samples)")
    print(f"Metrics saved to {args.output}")


if __name__ == "__main__":
    main()

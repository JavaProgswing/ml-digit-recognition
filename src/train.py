"""Train and evaluate the random-forest digit classifier."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import ConfusionMatrixDisplay

from src.evaluate import classification_metrics
from src.preprocess import PROJECT_ROOT, load_train_test

FIGURE_PATH = PROJECT_ROOT / "reports" / "figures" / "confusion_matrix.png"


def build_model() -> RandomForestClassifier:
    """Create an unfitted random-forest classifier.

    Pixel values need no scaling for a tree model, so there is no preprocessor.
    """
    return RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)


def save_confusion_matrix(y_true, y_pred, output_path: Path = FIGURE_PATH) -> None:
    """Save the final test confusion matrix as a portfolio figure."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ConfusionMatrixDisplay.from_predictions(y_true, y_pred, cmap="Blues")
    plt.title("MNIST Digit Classification")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()


def main() -> None:
    """Run the complete, reproducible baseline experiment."""
    X_train, y_train, X_test, y_test = load_train_test()

    model = build_model()
    model.fit(X_train, y_train)
    test_predictions = model.predict(X_test)

    metrics = pd.DataFrame(
        [classification_metrics(y_test, test_predictions)],
        index=["Test"],
    )

    dummy = DummyClassifier(strategy="most_frequent")
    dummy.fit(X_train, y_train)
    dummy_accuracy = dummy.score(X_test, y_test)

    save_confusion_matrix(y_test, test_predictions)

    print(f"Train images: {len(X_train):,}")
    print(f"Test images: {len(X_test):,}")
    print("\nRandom forest metrics (test)")
    print(metrics.round(3).to_string())
    print(f"\nDummy test accuracy: {dummy_accuracy:.3f}")
    print(f"Confusion matrix saved to: {FIGURE_PATH}")

"""Reproducible *synthetic* binary classification demo; not a deployed failure predictor."""
from __future__ import annotations

import argparse
import json
import os
import tempfile
import platform
import warnings
import math
from numbers import Real
from importlib.metadata import version
from pathlib import Path

from sklearn.datasets import make_classification
from sklearn.exceptions import ConvergenceWarning
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, balanced_accuracy_score, brier_score_loss, confusion_matrix, precision_recall_fscore_support, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEATURE_NAMES = [f"synthetic_feature_{i}" for i in range(10)]


def make_demo_data(n_samples: int = 1000, seed: int = 42):
    """Generate abstract features; these are NOT actual temperature or vibration sensors."""
    if n_samples < 100:
        raise ValueError("n_samples must be at least 100")
    return make_classification(
        n_samples=n_samples, n_features=len(FEATURE_NAMES), n_informative=5,
        n_redundant=2, weights=[0.85, 0.15], flip_y=0.02, random_state=seed,
    )


def evaluate(y_true, predicted, scores, *, include_predictions=False):
    if set(y_true) != {0, 1}:
        raise ValueError("Evaluation requires both target classes 0 and 1")
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, predicted, average="binary", zero_division=0
    )
    matrix = confusion_matrix(y_true, predicted, labels=[0, 1])
    true_negatives, false_positives = matrix[0]
    result = {
        "accuracy": round(float(accuracy_score(y_true, predicted)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, predicted)), 4),
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "false_positive_rate": round(float(false_positives / (true_negatives + false_positives)), 4),
        "f1": round(float(f1), 4),
        "average_precision": round(float(average_precision_score(y_true, scores)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, scores)), 4),
        "brier_loss": round(float(brier_score_loss(y_true, scores)), 4),
        "confusion_matrix": matrix.tolist(),
    }
    if include_predictions:
        result["predictions"] = [{"actual": int(actual), "predicted": int(label), "probability": float(score)}
                                 for actual, label, score in zip(y_true, predicted, scores)]
    return result


def run_experiment(n_samples: int = 1000, seed: int = 42, *, include_predictions: bool = False, threshold: float = 0.5) -> dict:
    if isinstance(threshold, bool) or not isinstance(threshold, Real) or not math.isfinite(threshold) or not 0 < threshold < 1:
        raise ValueError("threshold must be a finite number strictly between 0 and 1")
    threshold = float(threshold)
    X, y = make_demo_data(n_samples=n_samples, seed=seed)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.30, random_state=seed, stratify=y
    )
    # Fit the scaler ONLY on training rows, preventing preprocessing leakage.
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=seed))
    baseline = DummyClassifier(strategy="most_frequent")
    prior_baseline = DummyClassifier(strategy="prior")
    with warnings.catch_warnings(record=True) as fit_warnings:
        warnings.simplefilter('always', ConvergenceWarning)
        model.fit(X_train, y_train)
    # Keep warnings visible while also preserving the optimizer status in saved reports.
    for warning in fit_warnings:
        warnings.warn(warning.message, warning.category, stacklevel=2)
    classifier = model.named_steps['logisticregression']
    baseline.fit(X_train, y_train)
    prior_baseline.fit(X_train, y_train)
    model_scores = model.predict_proba(X_test)[:, 1]
    return {
        "dataset": "scikit-learn make_classification (synthetic, not sensor data)",
        "seed": seed,
        "model_decision_threshold": threshold,
        "fit_status": {
            "convergence_warning": any(issubclass(item.category, ConvergenceWarning) for item in fit_warnings),
            "iterations": [int(value) for value in classifier.n_iter_],
            "max_iterations": classifier.max_iter,
        },
        "software_versions": {"python": platform.python_version(),
                              **{name: version(name) for name in ("numpy", "scipy", "scikit-learn")}},
        "samples": n_samples,
        "train_rows": len(y_train),
        "train_positive_count": int(y_train.sum()),
        "test_rows": len(y_test),
        "test_positive_count": int(y_test.sum()),
        "feature_names": FEATURE_NAMES.copy(),
        "model": evaluate(y_test, (model_scores > threshold).astype(int), model_scores, include_predictions=include_predictions),
        "majority_baseline": evaluate(
            y_test, baseline.predict(X_test), baseline.predict_proba(X_test)[:, 1], include_predictions=include_predictions
        ),
        "class_prior_baseline": evaluate(
            y_test, prior_baseline.predict(X_test), prior_baseline.predict_proba(X_test)[:, 1], include_predictions=include_predictions
        ),
        "limitations": [
            "Artificial independent rows are not equipment histories.",
            "Random split does not test generalization to future time periods or unseen machines.",
            "Metrics are not evidence of real-world predictive maintenance performance.",
        ],
    }


def save_report(path: Path, payload: str) -> None:
    """Replace the report only after writing a complete temporary file beside it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         prefix=".maintenance-", suffix=".tmp", delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(payload)
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threshold", type=float, default=0.5, help="Model positive-class cutoff, strictly between 0 and 1; baselines keep their standard decisions")
    parser.add_argument("--include-predictions", action="store_true", help="Include synthetic holdout labels, predictions and probabilities for each predictor")
    parser.add_argument("--output", type=Path, help="Optional local JSON report path")
    args = parser.parse_args(argv)
    try:
        result = run_experiment(args.samples, args.seed, include_predictions=args.include_predictions, threshold=args.threshold)
    except ValueError as exc:
        parser.error(str(exc))
    payload = json.dumps(result, indent=2) + "\n"
    if args.output:
        try:
            save_report(args.output, payload)
        except OSError as exc:
            parser.error(f"Could not save report: {exc}")
        print(f"Saved evaluation to {args.output}")
    else:
        print(payload)


if __name__ == "__main__":
    main()

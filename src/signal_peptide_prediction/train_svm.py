"""Refit the SVM with chosen settings and evaluate one held-out fold."""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.metrics import confusion_matrix
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .features import fit_composition_length
from .metrics import classification_metrics
from .prepare_data import FOLD_COUNT
from .select_features import feature_matrix, rank_features
from .training_data import load_training


@dataclass(frozen=True)
class FittedSVM:
    composition_length: int
    selected_columns: np.ndarray
    selected_features: list[str]
    model: Pipeline


def fit_svm(fit_proteins, *, k, c, gamma):
    n = fit_composition_length(protein.cleavage_after for protein in fit_proteins if protein.positive)
    names, fit_features, fit_labels = feature_matrix(fit_proteins, n)
    if not 1 <= k <= len(names):
        raise ValueError(f"k must be between 1 and {len(names)}.")

    ranking, _ = rank_features(fit_features, fit_labels)
    selected = ranking[:k]
    model = make_pipeline(StandardScaler(), SVC(kernel="rbf", C=c, gamma=gamma))
    model.fit(fit_features[:, selected], fit_labels)
    return FittedSVM(n, selected, [names[index] for index in selected], model)


def evaluate_svm(fitted, test_proteins):
    # predict reuses the fitted scaler on the same ordered columns.
    _, test_features, test_labels = feature_matrix(test_proteins, fitted.composition_length)
    predictions = fitted.model.predict(test_features[:, fitted.selected_columns])
    tn, fp, fn, tp = map(int, confusion_matrix(test_labels, predictions, labels=[False, True]).ravel())
    return predictions, {
        "confusion_matrix": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
        "metrics": classification_metrics(tp, fp, fn, tn),
    }


def fit_and_evaluate(fit_proteins, test_proteins, *, k, c, gamma):
    fitted = fit_svm(fit_proteins, k=k, c=c, gamma=gamma)
    _, results = evaluate_svm(fitted, test_proteins)
    return {
        "parameters": {"k": k, "C": c, "gamma": gamma, "kernel": "rbf"},
        "composition_length": fitted.composition_length,
        "selected_features": fitted.selected_features,
        "fit_proteins": len(fit_proteins),
        "test_proteins": len(test_proteins),
        **results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=Path("data/processed/prepared"))
    parser.add_argument("--test-fold", type=int, choices=range(1, FOLD_COUNT + 1), required=True)
    parser.add_argument("--k", type=int, required=True, help="Feature count chosen by inner validation.")
    parser.add_argument("--c", type=float, required=True, help="SVM penalty chosen by inner validation.")
    parser.add_argument("--gamma", type=float, required=True, help="RBF gamma chosen by inner validation.")
    args = parser.parse_args()

    try:
        folds = load_training(args.input_dir)
        fit_folds = sorted(fold for fold in folds if fold != args.test_fold)
        fit_proteins = [protein for fold in fit_folds for protein in folds[fold]]
        report = fit_and_evaluate(
            fit_proteins, folds[args.test_fold], k=args.k, c=args.c, gamma=args.gamma,
        )
    except (OSError, ValueError) as error:
        parser.exit(1, f"SVM evaluation failed: {error}\n")

    print(json.dumps({"fit_folds": fit_folds, "test_fold": args.test_fold, **report}, indent=2))

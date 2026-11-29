"""Tune a Random Forest feature selector using the four inner validation folds."""

import argparse
import json
from collections import defaultdict
from dataclasses import dataclass
from itertools import groupby, product
from math import ceil
from operator import itemgetter
from pathlib import Path
from statistics import mean

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import matthews_corrcoef
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .features import extract_features, fit_composition_length
from .prepare_data import FOLD_COUNT
from .training_data import load_training


C_VALUES = (1, 4, 16)
GAMMA_FACTORS = (0.5, 1.0, 2.0)
MAX_GRID_EXTENSIONS = 2


@dataclass(frozen=True)
class ValidationData:
    fit_features: np.ndarray
    fit_labels: np.ndarray
    validation_features: np.ndarray
    validation_labels: np.ndarray
    ranking: np.ndarray


def feature_matrix(proteins, composition_length):
    rows = [extract_features(protein.sequence, composition_length) for protein in proteins]
    names = tuple(rows[0])
    features = np.array([list(row.values()) for row in rows])
    labels = np.array([protein.positive for protein in proteins])
    return names, features, labels


def rank_features(features, labels):
    """Return the column indices and Gini importances after fitting the forest."""
    forest = RandomForestClassifier(n_estimators=500, criterion="gini", random_state=0, n_jobs=-1)
    forest.fit(features, labels)
    importance = forest.feature_importances_
    return np.argsort(-importance, kind="stable"), importance


def prepare_validation_split(fit_proteins, validation_proteins):
    n = fit_composition_length(protein.cleavage_after for protein in fit_proteins if protein.positive)
    names, fit_features, fit_labels = feature_matrix(fit_proteins, n)
    _, validation_features, validation_labels = feature_matrix(validation_proteins, n)
    ranking, importance = rank_features(fit_features, fit_labels)
    data = ValidationData(fit_features, fit_labels, validation_features, validation_labels, ranking)
    details = {
        "composition_length": n,
        "fit_proteins": len(fit_proteins),
        "validation_proteins": len(validation_proteins),
        "ranking": [
            {"feature": names[index], "importance": float(importance[index])}
            for index in ranking
        ],
    }
    return data, details


def score_validation_split(data, candidates):
    for k, settings in groupby(candidates, key=itemgetter(0)):
        selected = data.ranking[:k]
        scaler = StandardScaler().fit(data.fit_features[:, selected])
        fit_scaled = scaler.transform(data.fit_features[:, selected])
        validation_scaled = scaler.transform(data.validation_features[:, selected])
        for candidate in settings:
            _, c, gamma_factor = candidate
            model = SVC(kernel="rbf", C=c, gamma=gamma_factor / k).fit(fit_scaled, data.fit_labels)
            predictions = model.predict(validation_scaled)
            yield candidate, float(matthews_corrcoef(data.validation_labels, predictions))


def extend_range(values, winner, factor):
    if winner == min(values):
        return values | {winner / factor}
    if winner == max(values):
        return values | {winner * factor}
    return values


def select_features(training_folds, c_values=C_VALUES, *, extend_grid=False):
    """Choose k, C and gamma by rotating validation over the supplied training folds."""
    if len(training_folds) not in (FOLD_COUNT - 1, FOLD_COUNT):
        raise ValueError("Feature selection needs four or five training folds.")

    splits = []
    validation_data = []
    for validation_fold, validation_proteins in sorted(training_folds.items()):
        fit_folds = sorted(fold for fold in training_folds if fold != validation_fold)
        fit_proteins = [protein for fold in fit_folds for protein in training_folds[fold]]
        data, details = prepare_validation_split(fit_proteins, validation_proteins)
        validation_data.append(data)
        splits.append({"fit_folds": fit_folds, "validation_fold": validation_fold, **details})

    total_features = len(validation_data[0].ranking)
    feature_counts = {ceil(total_features / 4), ceil(total_features / 2), total_features}
    penalties = set(c_values)
    gamma_factors = set(GAMMA_FACTORS)
    scores_by_candidate = defaultdict(list)
    rounds = 1 + MAX_GRID_EXTENSIONS if extend_grid else 1
    for round_index in range(rounds):
        unscored = sorted(set(product(feature_counts, penalties, gamma_factors)) - scores_by_candidate.keys())
        if not unscored:
            break
        # The same inner splits and RF rankings score every candidate, including extensions.
        for data in validation_data:
            for candidate, score in score_validation_split(data, unscored):
                scores_by_candidate[candidate].append(score)

        if round_index + 1 < rounds:
            best_k, best_c, best_gamma_factor = min(
                scores_by_candidate, key=lambda option: (-mean(scores_by_candidate[option]), *option),
            )
            if best_k == min(feature_counts) and best_k > 1:
                feature_counts.add(ceil(best_k / 2))
            penalties = extend_range(penalties, best_c, 4)
            gamma_factors = extend_range(gamma_factors, best_gamma_factor, 2)

    candidates = [
        {"k": k, "C": c, "gamma": factor / k, "validation_mcc": scores, "mean_mcc": mean(scores)}
        for (k, c, factor), scores in scores_by_candidate.items()
    ]
    candidates.sort(key=lambda row: (-row["mean_mcc"], row["k"], row["C"], row["gamma"]))
    return {"best": candidates[0], "splits": splits, "candidates": candidates}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=Path("data/processed/prepared"))
    parser.add_argument("--test-fold", type=int, choices=range(1, FOLD_COUNT + 1), required=True,
                        help="Outer fold held out of feature selection.")
    parser.add_argument("--c-values", type=float, nargs="+", default=C_VALUES,
                        help="SVM penalties to try, for example when extending the default grid.")
    args = parser.parse_args()

    try:
        folds = load_training(args.input_dir)
        training_folds = {fold: proteins for fold, proteins in folds.items() if fold != args.test_fold}
        report = select_features(training_folds, args.c_values)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Feature selection failed: {error}\n")

    print(json.dumps({"held_out_fold": args.test_fold, **report}, indent=2))

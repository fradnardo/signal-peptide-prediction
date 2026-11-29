"""Fix both models on the training data, then evaluate the independent benchmark."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from .prepare_data import write_tsv
from .select_features import select_features
from .train_svm import evaluate_svm, fit_svm
from .train_von_heijne import evaluate_test, fit_training_matrix, threshold_curve
from .training_data import load_benchmark, load_training
from .von_heijne import best_candidate


def calibrate_von_heijne(folds):
    scored, splits = [], []
    for validation_fold, validation_proteins in sorted(folds.items()):
        fit_folds = [fold for fold in folds if fold != validation_fold]
        fit_proteins = [protein for fold in fit_folds for protein in folds[fold]]
        matrix, _, window_count = fit_training_matrix(fit_proteins)
        scored.extend(
            (best_candidate(protein.sequence, matrix)[0], protein.positive)
            for protein in validation_proteins
        )
        splits.append({
            "fit_folds": fit_folds,
            "validation_fold": validation_fold,
            "matrix_windows": window_count,
            "validation_proteins": len(validation_proteins),
        })

    # Pool one score per training protein, computed with its own fold held out.
    _, best = threshold_curve(scored)
    return {"splits": splits, "scored_proteins": len(scored), "best": best}


def evaluate_benchmark(input_dir, output):
    folds = load_training(input_dir)
    training = [protein for proteins in folds.values() for protein in proteins]

    calibration = calibrate_von_heijne(folds)
    threshold = calibration["best"]["threshold"]
    matrix, _, window_count = fit_training_matrix(training)
    print(f"von Heijne | training-only threshold {threshold:.6f}", flush=True)

    print("SVM | selecting k, C and gamma on the five training folds", flush=True)
    selection = select_features(folds, extend_grid=True)
    best_svm = selection["best"]
    svm = fit_svm(training, k=best_svm["k"], c=best_svm["C"], gamma=best_svm["gamma"])

    # Open the benchmark after both model fits and all selection are complete.
    benchmark = load_benchmark(input_dir)
    overlap = {protein.accession for protein in training} & {protein.accession for protein in benchmark}
    if overlap:
        raise ValueError(f"Training and benchmark share {len(overlap)} accessions.")

    vh_predictions, vh_metrics = evaluate_test(benchmark, matrix, threshold)
    svm_predictions, svm_results = evaluate_svm(svm, benchmark)
    paired_predictions = [
        {
            "accession": vh["accession"],
            "label": vh["label"],
            "cleavage_after": vh["cleavage_after"],
            "von_heijne_score": vh["score"],
            "von_heijne_prediction": vh["predicted_label"],
            "von_heijne_predicted_cleavage_after": vh["predicted_cleavage_after"],
            "svm_prediction": "positive" if predicted else "negative",
        }
        for vh, predicted in zip(vh_predictions, svm_predictions, strict=True)
    ]
    write_tsv(output / "predictions.tsv", paired_predictions, tuple(paired_predictions[0]))

    positives = sum(protein.positive for protein in benchmark)
    return {
        "training": {
            "proteins": len(training),
            "von_heijne": {
                "threshold_criterion": "Maximum pooled out-of-fold F1; ties choose the higher threshold",
                "calibration": calibration,
                "final_matrix_windows": window_count,
            },
            "svm": {
                "selection_metric": "Mean validation MCC",
                "selection": selection,
                "composition_length": svm.composition_length,
                "selected_features": svm.selected_features,
            },
        },
        "benchmark": {
            "proteins": len(benchmark),
            "positives": positives,
            "negatives": len(benchmark) - positives,
            "von_heijne": vh_metrics,
            "svm": {**svm_results["confusion_matrix"], **svm_results["metrics"]},
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=Path("data/processed/prepared"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed/models/benchmark"))
    args = parser.parse_args()
    destination = args.output_dir.resolve()
    if destination.exists():
        parser.error(f"Output directory already exists: {destination}")

    try:
        destination.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".benchmark-", dir=destination.parent) as temporary:
            output = Path(temporary) / "output"
            output.mkdir()
            report = evaluate_benchmark(args.input_dir, output)
            (output / "benchmark.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            output.rename(destination)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Benchmark failed: {error}\n")

    print(f"Saved benchmark results to {destination}")

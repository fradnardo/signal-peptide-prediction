"""Run nested cross-validation of the SVM on the five predefined folds."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from .metrics import summarize_metrics
from .select_features import select_features
from .train_svm import fit_and_evaluate
from .training_data import load_training


def cross_validate(folds):
    runs = []
    for test_fold, test_proteins in sorted(folds.items()):
        fit_folds = {fold: proteins for fold, proteins in folds.items() if fold != test_fold}
        print(f"Test fold {test_fold} | selecting settings on folds {', '.join(map(str, fit_folds))}", flush=True)

        selection = select_features(fit_folds, extend_grid=True)
        best = selection["best"]
        fit_proteins = [protein for proteins in fit_folds.values() for protein in proteins]
        test = fit_and_evaluate(fit_proteins, test_proteins, k=best["k"], c=best["C"], gamma=best["gamma"])
        runs.append({
            "fit_folds": list(fit_folds),
            "test_fold": test_fold,
            "inner_cv": selection,
            **test,
        })
        print(
            f"Test fold {test_fold} | k={best['k']} | C={best['C']} | gamma={best['gamma']:.6g} "
            f"| inner MCC {best['mean_mcc']:.4f} | test MCC {test['metrics']['mcc']:.4f}",
            flush=True,
        )

    return {"selection_metric": "mcc", "folds": runs,
            "summary": summarize_metrics([run["metrics"] for run in runs])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=Path("data/processed/prepared"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed/models/svm_cv"))
    args = parser.parse_args()
    destination = args.output_dir.resolve()
    if destination.exists():
        parser.error(f"Output directory already exists: {destination}")

    try:
        folds = load_training(args.input_dir)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".svm-cv-", dir=destination.parent) as temporary:
            output = Path(temporary) / "output"
            output.mkdir()
            report = cross_validate(folds)
            (output / "cross_validation.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            output.rename(destination)
    except (OSError, ValueError) as error:
        parser.exit(1, f"SVM cross-validation failed: {error}\n")

    print(f"Saved nested cross-validation results to {destination}")

"""Evaluate the von Heijne classifier on rotating fit, validation, and test folds."""

import argparse
import json
from dataclasses import dataclass
from itertools import groupby
from math import sqrt
from pathlib import Path
from statistics import mean, stdev
from tempfile import TemporaryDirectory

from .cleavage import RESIDUE_POSITIONS, cleavage_window
from .prepare_data import FOLD_COUNT, read_fasta, read_tsv, write_tsv
from .swissprot import SWISSPROT_RELEASE, SWISSPROT_SOURCE
from .von_heijne import PSEUDOCOUNT, SCAN_RESIDUES, best_candidate, fit_matrix


METRICS = ("precision", "recall", "accuracy", "mcc", "f1")


@dataclass(frozen=True)
class Protein:
    accession: str
    sequence: str
    label: str
    fold: int
    cleavage_after: int | None

    @property
    def positive(self):
        return self.label == "positive"


def load_training(input_dir):
    columns = ("accession", "protein_length", "label", "cv_fold", "cleavage_after")
    annotations = read_tsv(input_dir / "training.tsv", columns)
    sequences = read_fasta(input_dir / "training.fasta")
    if annotations.keys() != sequences.keys():
        raise ValueError("The training FASTA and TSV have different accessions.")

    folds = {fold: [] for fold in range(1, FOLD_COUNT + 1)}
    for accession, row in annotations.items():
        label = row["label"]
        sequence = sequences[accession]
        fold = int(row["cv_fold"])
        if fold not in folds or label not in ("positive", "negative"):
            raise ValueError(f"Invalid fold or label for {accession}")
        if int(row["protein_length"]) != len(sequence):
            raise ValueError(f"Sequence length mismatch for {accession}")
        cut = int(row["cleavage_after"]) if row["cleavage_after"] else None
        if label == "positive":
            if cut is None or cleavage_window(sequence, cut) is None:
                raise ValueError(f"Missing or incomplete cleavage window for {accession}")
        elif cut is not None:
            raise ValueError(f"Negative protein has a cleavage annotation: {accession}")
        folds[fold].append(Protein(accession, sequence, label, fold, cut))

    for fold, proteins in folds.items():
        if {protein.label for protein in proteins} != {"positive", "negative"}:
            raise ValueError(f"Fold {fold} needs both positive and negative proteins.")
    return folds


def classification_metrics(tp, fp, fn, tn):
    denominator = sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return {
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "accuracy": (tp + tn) / (tp + fp + fn + tn),
        "mcc": (tp * tn - fp * fn) / denominator if denominator else 0.0,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
    }


def validation_curve(proteins, matrix):
    scored = [(best_candidate(protein.sequence, matrix)[0], protein.positive) for protein in proteins]
    ranked = sorted(scored, key=lambda row: row[0], reverse=True)
    positives = sum(protein.positive for protein in proteins)
    negatives = len(proteins) - positives
    tp = fp = 0
    curve = []

    # Moving the threshold down admits every protein with the same score together.
    for threshold, tied in groupby(ranked, key=lambda row: row[0]):
        for _, positive in tied:
            tp += positive
            fp += not positive
        fn = positives - tp
        values = classification_metrics(tp, fp, fn, negatives - fp)
        curve.append({
            "threshold": threshold, "tp": tp, "fp": fp, "fn": fn,
            "precision": values["precision"], "recall": values["recall"], "f1": values["f1"],
        })

    # Equally good F1 scores favor the stricter (higher) threshold.
    best = max(curve, key=lambda point: (point["f1"], point["threshold"]))
    return curve, best


def evaluate_test(proteins, matrix, threshold):
    tp = fp = fn = tn = exact = 0
    predictions = []
    for protein in proteins:
        score, candidate = best_candidate(protein.sequence, matrix)
        detected = score >= threshold
        tp += detected and protein.positive
        fp += detected and not protein.positive
        fn += not detected and protein.positive
        tn += not detected and not protein.positive
        exact += detected and candidate == protein.cleavage_after
        predictions.append({
            "accession": protein.accession, "test_fold": protein.fold, "label": protein.label,
            "score": score, "threshold": threshold,
            "predicted_label": "positive" if detected else "negative",
            "cleavage_after": protein.cleavage_after, "best_candidate_after": candidate,
            "predicted_cleavage_after": candidate if detected else None,
        })
    return predictions, {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn, "exact_cleavage_sites": exact,
        **classification_metrics(tp, fp, fn, tn),
    }


def plot_first_validation(output, curve, best, fold):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, (pr_axis, f1_axis) = plt.subplots(1, 2, figsize=(9.2, 3.8), layout="constrained")
    pr_axis.step([0, *(point["recall"] for point in curve)],
                 [1, *(point["precision"] for point in curve)], where="pre", color="#116489")
    f1_axis.step([point["threshold"] for point in reversed(curve)],
                 [point["f1"] for point in reversed(curve)], where="pre", color="#116489")
    pr_axis.scatter(best["recall"], best["precision"], color="#ba4e24", zorder=3)
    f1_axis.scatter(best["threshold"], best["f1"], color="#ba4e24", zorder=3,
                    label=f"Threshold {best['threshold']:.3f}")
    pr_axis.set(xlabel="Recall", ylabel="Precision", xlim=(0, 1.02), ylim=(0, 1.04),
                title="Precision–recall curve")
    f1_axis.set(xlabel="Score threshold", ylabel="F1", ylim=(0, 1.04), title="F1 at each threshold")
    f1_axis.legend(frameon=False)
    for axis in (pr_axis, f1_axis):
        axis.grid(alpha=0.2)
    figure.suptitle(f"Validation fold {fold}")
    figure.savefig(output / "validation_threshold.png", dpi=220)
    plt.close(figure)


def cross_validate(folds, output):
    runs, weights, curves, predictions = [], [], [], []
    for test_fold in folds:
        validation_fold = test_fold % FOLD_COUNT + 1
        fit_folds = [fold for fold in folds if fold not in (test_fold, validation_fold)]
        windows = [
            cleavage_window(protein.sequence.upper(), protein.cleavage_after)
            for fold in fit_folds for protein in folds[fold] if protein.positive
        ]
        matrix, fit_details = fit_matrix(windows)
        curve, best = validation_curve(folds[validation_fold], matrix)
        test_predictions, test_metrics = evaluate_test(folds[test_fold], matrix, best["threshold"])
        weights.extend({"test_fold": test_fold, **cell} for cell in fit_details)
        curves.extend({"validation_fold": validation_fold, **point} for point in curve)
        predictions.extend(test_predictions)
        runs.append({
            "fit_folds": fit_folds, "validation_fold": validation_fold, "test_fold": test_fold,
            "matrix_windows": len(windows), "validation": best, "test": test_metrics,
        })
        if test_fold == 1:
            plot_first_validation(output, curve, best, validation_fold)
        print(
            f"Test {test_fold} | validation {validation_fold} | "
            f"threshold {best['threshold']:.3f} | validation F1 {best['f1']:.3f} | "
            f"test F1 {test_metrics['f1']:.3f}",
            flush=True,
        )

    write_tsv(output / "weights.tsv", weights, tuple(weights[0]))
    write_tsv(output / "validation_curves.tsv", curves, tuple(curves[0]))
    write_tsv(output / "out_of_fold_predictions.tsv", predictions, tuple(predictions[0]))
    summary = {}
    for metric in METRICS:
        values = [run["test"][metric] for run in runs]
        summary[metric] = {"mean": mean(values), "standard_error": stdev(values) / sqrt(len(values))}
    return {"folds": runs, "summary": summary}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=Path("data/processed/prepared"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed/models/von_heijne_cv"))
    args = parser.parse_args()
    destination = args.output_dir.resolve()
    if destination.exists():
        parser.error(f"Output directory already exists: {destination}")

    try:
        folds = load_training(args.input_dir)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".von-heijne-", dir=destination.parent) as temporary:
            output = Path(temporary) / "output"
            output.mkdir()
            report = {
                "positions": RESIDUE_POSITIONS, "scan_residues": SCAN_RESIDUES,
                "pseudocount": PSEUDOCOUNT, "log_base": "natural",
                "background_release": SWISSPROT_RELEASE, "background_source": SWISSPROT_SOURCE,
                "threshold_criterion": "Maximum validation F1; ties choose the higher threshold",
                **cross_validate(folds, output),
            }
            (output / "cross_validation.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            output.rename(destination)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Training failed: {error}\n")

    print(f"Saved cross-validation results to {destination}")


if __name__ == "__main__":
    main()

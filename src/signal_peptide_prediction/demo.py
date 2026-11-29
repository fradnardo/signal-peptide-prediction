"""Score a query FASTA with a von Heijne matrix fitted on toy examples."""

import argparse
import csv
import sys
from pathlib import Path

from .prepare_data import FOLD_COUNT, read_fasta
from .train_von_heijne import fit_training_matrix, validation_curve
from .training_data import load_split
from .von_heijne import best_candidate


def main():
    demo_dir = Path("examples/demo")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fasta", type=Path, nargs="?", default=demo_dir / "queries.fasta",
                        help="Query FASTA. Defaults to the bundled example.")
    args = parser.parse_args()

    try:
        sequences = read_fasta(args.fasta)
        if not sequences:
            raise ValueError("The query FASTA has no records.")

        training = load_split(demo_dir, "training")
        fit = [protein for protein in training if protein.fold != FOLD_COUNT]
        validation = [protein for protein in training if protein.fold == FOLD_COUNT]
        matrix, _, _ = fit_training_matrix(fit)
        _, best = validation_curve(validation, matrix)
        threshold = best["threshold"]

        rows = []
        for accession, sequence in sequences.items():
            try:
                score, cut = best_candidate(sequence, matrix)
            except ValueError as error:
                raise ValueError(f"{accession}: {error}") from error
            detected = score >= threshold
            rows.append((accession, f"{score:.6f}", f"{threshold:.6f}",
                         "positive" if detected else "negative", cut if detected else ""))
    except (OSError, ValueError) as error:
        parser.exit(1, f"Demo failed: {error}\n")

    writer = csv.writer(sys.stdout, delimiter="\t", lineterminator="\n")
    writer.writerow(("accession", "score", "threshold", "prediction", "cleavage_after"))
    writer.writerows(rows)

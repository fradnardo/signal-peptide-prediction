"""Load the prepared protein records and their split annotations."""

from dataclasses import dataclass

from .cleavage import cleavage_window
from .prepare_data import FOLD_COUNT, read_fasta, read_tsv


@dataclass(frozen=True)
class Protein:
    accession: str
    sequence: str
    label: str
    fold: int | None
    cleavage_after: int | None

    @property
    def positive(self):
        return self.label == "positive"


def load_split(input_dir, split):
    columns = ("accession", "protein_length", "label", "cv_fold", "cleavage_after")
    annotations = read_tsv(input_dir / f"{split}.tsv", columns)
    sequences = read_fasta(input_dir / f"{split}.fasta")
    if annotations.keys() != sequences.keys():
        raise ValueError(f"The {split} FASTA and TSV have different accessions.")

    proteins = []
    for accession, row in annotations.items():
        label = row["label"]
        sequence = sequences[accession]
        fold = int(row["cv_fold"]) if row["cv_fold"] else None
        if label not in ("positive", "negative"):
            raise ValueError(f"Invalid label for {accession}")
        if int(row["protein_length"]) != len(sequence):
            raise ValueError(f"Sequence length mismatch for {accession}")
        cut = int(row["cleavage_after"]) if row["cleavage_after"] else None
        if label == "positive":
            if cut is None or not 1 <= cut <= len(sequence):
                raise ValueError(f"Missing or invalid cleavage annotation for {accession}")
        elif cut is not None:
            raise ValueError(f"Negative protein has a cleavage annotation: {accession}")
        proteins.append(Protein(accession, sequence, label, fold, cut))
    return proteins


def load_training(input_dir):
    folds = {fold: [] for fold in range(1, FOLD_COUNT + 1)}
    for protein in load_split(input_dir, "training"):
        if protein.fold not in folds:
            raise ValueError(f"Invalid training fold for {protein.accession}")
        if protein.positive and cleavage_window(protein.sequence, protein.cleavage_after) is None:
            raise ValueError(f"Incomplete cleavage window for {protein.accession}")
        folds[protein.fold].append(protein)

    for fold, proteins in folds.items():
        if {protein.label for protein in proteins} != {"positive", "negative"}:
            raise ValueError(f"Fold {fold} needs both positive and negative proteins.")
    return folds


def load_benchmark(input_dir):
    proteins = load_split(input_dir, "benchmark")
    if any(protein.fold is not None for protein in proteins):
        raise ValueError("Benchmark proteins must be outside the training folds.")
    if {protein.label for protein in proteins} != {"positive", "negative"}:
        raise ValueError("The benchmark needs both positive and negative proteins.")
    return proteins

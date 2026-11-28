"""Describe the training and benchmark protein datasets separately."""

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from statistics import mean, median
from tempfile import TemporaryDirectory

import seaborn as sns

from . import analysis_plots
from .cleavage import RESIDUE_POSITIONS, cleavage_window
from .prepare_data import COMMON_COLUMNS, read_fasta, read_tsv
from .swissprot import SWISSPROT_COMPOSITION, SWISSPROT_RELEASE, SWISSPROT_SOURCE


CLASSES = ("positive", "negative")


def length_summary(lengths):
    return {"min": min(lengths), "median": median(lengths), "mean": round(mean(lengths), 2), "max": max(lengths)}


def species_name(organism):
    # The collected scientific names can include strain, isolate or subspecies qualifiers.
    return re.split(r" \((?:strain|isolate) | (?:subsp|var)\. ", organism, maxsplit=1)[0]


def cleavage_windows(positives, sequences):
    windows = {}
    for row in positives:
        accession = row["accession"]
        sequence = sequences[accession]
        cut = int(row["cleavage_after"])
        window = cleavage_window(sequence, cut)
        if window is not None:
            windows[accession] = window
    if not windows:
        raise ValueError("No positives have complete -13 to +2 cleavage windows.")
    return windows


def summarize_split(input_dir, output, split):
    columns = (*COMMON_COLUMNS, "label", "cleavage_after", "early_tm_90")
    rows = read_tsv(input_dir / f"{split}.tsv", columns)
    sequences = read_fasta(input_dir / f"{split}.fasta")
    if rows.keys() != sequences.keys():
        raise ValueError(f"The {split} FASTA and TSV have different accessions.")

    by_class = {label: [] for label in CLASSES}
    for accession, row in rows.items():
        if row["label"] not in by_class:
            raise ValueError(f"Invalid label for {accession}: {row['label']}")
        if int(row["protein_length"]) != len(sequences[accession]):
            raise ValueError(f"Sequence length mismatch for {accession}")
        by_class[row["label"]].append(row)
    if any(not group for group in by_class.values()):
        raise ValueError(f"The {split} set needs both positive and negative examples.")

    lengths = {label: [int(row["protein_length"]) for row in group] for label, group in by_class.items()}
    positives = by_class["positive"]
    signal_lengths = []
    residue_totals = Counter()
    for row in positives:
        sequence = sequences[row["accession"]]
        cut = int(row["cleavage_after"])
        if not 0 < cut < len(sequence):
            raise ValueError(f"Invalid cleavage coordinate for {row['accession']}: {cut}")
        signal_lengths.append(cut)
        residue_totals.update(sequence[:cut])

    total_residues = sum(residue_totals.values())
    observed = {aa: 100 * residue_totals[aa] / total_residues for aa in SWISSPROT_COMPOSITION}
    taxonomy = {
        "kingdom": {label: Counter(row["kingdom"] for row in group) for label, group in by_class.items()},
        "species": {label: Counter(species_name(row["organism"]) for row in group) for label, group in by_class.items()},
    }
    windows = cleavage_windows(positives, sequences)
    window_counts = {
        position: Counter(window[index] for window in windows.values())
        for index, position in enumerate(RESIDUE_POSITIONS)
    }
    # WebLogo counts the 20 standard amino acids; keep other symbols in the saved alignment.
    nonstandard_windows = sum(not set(window).issubset(SWISSPROT_COMPOSITION) for window in windows.values())

    output.mkdir()
    (output / "cleavage_windows.fasta").write_text(
        "".join(f">{accession}\n{window}\n" for accession, window in windows.items()),
        encoding="utf-8",
    )
    title = split.capitalize()
    with sns.axes_style("whitegrid"):
        analysis_plots.protein_lengths(output, title, lengths)
        analysis_plots.signal_peptide_lengths(output, title, signal_lengths)
        analysis_plots.amino_acid_composition(output, title, observed, SWISSPROT_COMPOSITION, SWISSPROT_RELEASE)
        analysis_plots.taxonomy(output, title, taxonomy)
        analysis_plots.cleavage_logo(output, title, window_counts, len(windows))

    return {
        "class_counts": {label: len(group) for label, group in by_class.items()},
        "early_tm_negatives": sum(row["early_tm_90"] == "true" for row in by_class["negative"]),
        "protein_lengths": {label: length_summary(values) for label, values in lengths.items()},
        "signal_peptide_lengths": length_summary(signal_lengths),
        "signal_peptide_composition_percent": {aa: round(percent, 4) for aa, percent in observed.items()},
        "signal_peptide_residues": total_residues,
        "taxonomy": taxonomy,
        "cleavage_windows": {
            "aligned": len(windows),
            "incomplete": len(positives) - len(windows),
            "with_nonstandard_residues": nonstandard_windows,
            "residue_counts": window_counts,
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=Path("data/processed/prepared"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed/analysis"))
    args = parser.parse_args()
    output_dir = args.output_dir.resolve()
    if output_dir.exists():
        parser.error(f"Output directory already exists: {output_dir}")

    try:
        source_run = args.input_dir / "run.json"
        release = None
        if source_run.exists():
            release = json.loads(source_run.read_text(encoding="utf-8")).get("uniprot_release")
        output_dir.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".analysis-", dir=output_dir.parent) as temporary:
            output = Path(temporary) / "output"
            output.mkdir()
            summary = {
                "dataset_release": release,
                "swissprot_reference": {
                    "release": SWISSPROT_RELEASE,
                    "source": SWISSPROT_SOURCE,
                    "composition_percent": SWISSPROT_COMPOSITION,
                },
            }
            for split in ("training", "benchmark"):
                print(f"Analyzing {split} datasets", flush=True)
                summary[split] = summarize_split(args.input_dir, output / split, split)
            (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
            output.rename(output_dir)
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"Data analysis failed: {error}\n")

    print(f"Saved figures and summary to {output_dir}")


if __name__ == "__main__":
    main()

"""Reduce sequence redundancy and create training and benchmark datasets."""

import argparse
import csv
import json
import random
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from textwrap import fill


TRAIN_FRACTION = 0.8
FOLD_COUNT = 5
DEFAULT_SEED = 42
CLUSTER_OPTIONS = (
    "--min-seq-id", "0.3",
    "-c", "0.4",
    "--cov-mode", "0",
    "--cluster-mode", "1",
)
COMMON_COLUMNS = ("accession", "organism", "kingdom", "protein_length")
SPLIT_COLUMNS = (*COMMON_COLUMNS, "label", "cleavage_after", "early_tm_90", "cv_fold")


def read_tsv(path, columns):
    with path.open(encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file, delimiter="\t")
        if not reader.fieldnames or not set(columns).issubset(reader.fieldnames):
            raise ValueError(f"Missing expected columns in {path}")
        rows = {}
        for row in reader:
            record = {column: row[column] for column in columns}
            if any(value is None for value in record.values()):
                raise ValueError(f"Incomplete TSV row in {path}: line {reader.line_num}")
            accession = record["accession"]
            if not accession or accession in rows:
                raise ValueError(f"Missing or duplicate accession in {path}: {accession!r}")
            rows[accession] = record
    return rows


def read_fasta(path):
    records = {}
    accession = None
    with path.open(encoding="utf-8") as file:
        for line in file:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                header = line[1:].split(maxsplit=1)
                if not header or header[0] in records:
                    raise ValueError(f"Missing or duplicate FASTA accession in {path}: {line}")
                accession = header[0]
                records[accession] = []
            elif accession is None:
                raise ValueError(f"Missing FASTA header in {path}")
            else:
                records[accession].append(line)
    return {accession: "".join(lines) for accession, lines in records.items()}


def run_clustering(mmseqs, threads, fasta, work):
    prefix = work / "clusters"
    log = work / "mmseqs.log"
    command = [
        mmseqs, "easy-cluster", str(fasta), str(prefix), str(work / "tmp"),
        *CLUSTER_OPTIONS, "--threads", str(threads),
    ]
    with log.open("w", encoding="utf-8") as file:
        result = subprocess.run(command, stdout=file, stderr=subprocess.STDOUT)
    if result.returncode:
        tail = "\n".join(log.read_text(errors="replace").splitlines()[-25:])
        raise ValueError(f"MMseqs2 failed for {fasta.name}\n{tail}")
    return work / "clusters_cluster.tsv", work / "clusters_rep_seq.fasta"


def read_cluster_membership(path):
    members = {}
    with path.open(encoding="utf-8", newline="") as file:
        # MMseqs2 puts the representative first and the member second.
        for representative, member in csv.reader(file, delimiter="\t"):
            if member in members:
                raise ValueError(f"Multiple cluster entries for {member} in {path}")
            members[member] = representative
    return members


def write_tsv(path, rows, columns):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write_split(output, name, rows, sequences):
    write_tsv(output / f"{name}.tsv", rows, SPLIT_COLUMNS)
    with (output / f"{name}.fasta").open("w", encoding="utf-8") as file:
        for row in rows:
            accession = row["accession"]
            file.write(f">{accession}\n{fill(sequences[accession], width=60)}\n")


def prepare_datasets(args, work, output):
    rng = random.Random(args.seed)
    training = []
    benchmark = []
    all_accessions = set()
    representative_sequences = {}
    summary = {}
    cluster_dir = output / "clusters"
    cluster_dir.mkdir()

    for label, stem, extra_column in (
        ("positive", "positives", "cleavage_after"),
        ("negative", "negatives", "early_tm_90"),
    ):
        columns = (*COMMON_COLUMNS, extra_column)
        annotations = read_tsv(args.input_dir / f"{stem}.tsv", columns)
        fasta = (args.input_dir / f"{stem}.fasta").resolve()
        sequences = read_fasta(fasta)
        if annotations.keys() != sequences.keys() or not sequences:
            raise ValueError(f"The {stem} TSV and FASTA must contain the same accessions.")
        if not all_accessions.isdisjoint(sequences):
            raise ValueError("An input accession appears in both classes.")
        all_accessions.update(sequences)
        for accession, sequence in sequences.items():
            if not sequence or len(sequence) != int(annotations[accession]["protein_length"]):
                raise ValueError(f"Sequence length mismatch for {accession}")

        print(f"Clustering {len(sequences):,} {stem} with MMseqs2", flush=True)
        class_work = work / stem
        class_work.mkdir()
        membership_path, representative_path = run_clustering(
            args.mmseqs, args.threads, fasta, class_work
        )
        members = read_cluster_membership(membership_path)
        representatives = read_fasta(representative_path)
        if members.keys() != sequences.keys() or set(members.values()) != representatives.keys():
            raise ValueError(f"Cluster outputs do not account for all {stem}.")
        for accession, sequence in representatives.items():
            if members[accession] != accession or sequence != sequences[accession]:
                raise ValueError(f"Invalid representative sequence for {accession}")

        representative_sequences.update(representatives)
        membership_path.rename(cluster_dir / f"{stem}_cluster.tsv")
        representative_path.rename(cluster_dir / f"{stem}_representatives.fasta")
        accessions = sorted(representatives)
        write_tsv(
            cluster_dir / f"{stem}_representatives.tsv",
            (annotations[accession] for accession in accessions),
            columns,
        )

        # Split each class independently so both sets retain the class proportions.
        rng.shuffle(accessions)
        train_count = round(len(accessions) * TRAIN_FRACTION)
        if train_count < FOLD_COUNT or train_count == len(accessions):
            raise ValueError(f"Too few {label} representatives for five folds and a benchmark.")
        train_ids = accessions[:train_count]
        benchmark_ids = accessions[train_count:]

        # Continue the rotation across classes to keep the total fold sizes balanced.
        for index, accession in enumerate(train_ids, start=len(training)):
            training.append({
                **annotations[accession],
                "label": label,
                "cv_fold": index % FOLD_COUNT + 1,
            })
        benchmark.extend({**annotations[accession], "label": label} for accession in benchmark_ids)

        summary[stem] = {
            "input": len(sequences),
            "representatives": len(accessions),
            "removed": len(sequences) - len(accessions),
            "training": len(train_ids),
            "benchmark": len(benchmark_ids),
        }
        print(f"Kept {len(accessions):,} {label} representatives", flush=True)

    write_split(output, "training", training, representative_sequences)
    write_split(output, "benchmark", benchmark, representative_sequences)
    counts = Counter((row["cv_fold"], row["label"]) for row in training)
    summary["folds"] = [
        {"fold": fold, "positive": counts[fold, "positive"], "negative": counts[fold, "negative"]}
        for fold in range(1, FOLD_COUNT + 1)
    ]
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=Path("data/processed/uniprot"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed/prepared"))
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument(
        "--mmseqs",
        default=shutil.which("mmseqs") or str(Path(sys.executable).with_name("mmseqs")),
        help="MMseqs2 executable, found on PATH or beside the Python interpreter by default",
    )
    args = parser.parse_args()
    output_dir = args.output_dir.resolve()
    if output_dir.exists():
        parser.error(f"Output directory already exists: {output_dir}")
    if args.threads < 1:
        parser.error("--threads must be at least 1")

    try:
        version = subprocess.run(
            [args.mmseqs, "version"], check=True, capture_output=True, text=True
        ).stdout.strip()
        source_run = args.input_dir / "run.json"
        release = None
        if source_run.exists():
            release = json.loads(source_run.read_text(encoding="utf-8")).get("uniprot_release")
        output_dir.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".prepare-", dir=output_dir.parent) as temporary:
            work = Path(temporary)
            output = work / "output"
            output.mkdir()
            summary = prepare_datasets(args, work, output)
            report = {
                "input_dir": str(args.input_dir),
                "uniprot_release": release,
                "mmseqs_version": version,
                "clustering_options": list(CLUSTER_OPTIONS),
                "threads": args.threads,
                "seed": args.seed,
                "training_fraction": TRAIN_FRACTION,
                **summary,
            }
            (output / "run.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            output.rename(output_dir)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Preparation failed: {error}\n")

    print(f"Saved training and benchmark datasets to {output_dir}")


if __name__ == "__main__":
    main()

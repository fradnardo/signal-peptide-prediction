# Signal Peptide Prediction

End-to-end bioinformatics and machine-learning project for the prediction
of secretory signal peptides from protein sequences.

## Overview

Secretory signal peptides are short N-terminal sequences that direct
proteins toward the secretory pathway.

This project investigates computational approaches for signal-peptide
prediction and compares:

- a position-specific statistical approach based on the von Heijne method;
- a feature-based Support Vector Machine classifier.

The workflow includes:

1. biological dataset construction;
2. data preprocessing and exploratory analysis;
3. feature engineering;
4. model development;
5. cross-validation and independent testing;
6. performance comparison;
7. biological interpretation of the results.

## Biological background

A typical signal peptide contains three main regions:

- **n-region**: enriched in positively charged residues;
- **h-region**: hydrophobic core;
- **c-region**: contains the cleavage-site region.

The main computational task is to distinguish proteins containing
secretory signal peptides from proteins without them, while avoiding
confusion with N-terminal transmembrane helices.

## UniProt data collection

The collector starts from reviewed eukaryotic UniProtKB entries. Both classes
require a non-fragment sequence of at least 40 residues and evidence at the
protein level.

- **Positives** need a Signal feature supported by `ECO:0000269`, an exact
  cleavage site, and a signal peptide of at least 14 residues. The
  `cleavage_after` column is the one-based index of the last signal peptide
  residue. A separate audit row counts exclusions for multiple eligible cuts,
  since the output needs one coordinate per protein.
- **Negatives** need zero Signal annotations and at least one experimentally
  supported location in the cytosol/cytoplasm, nucleus, mitochondrion,
  plastid (including chloroplast), peroxisome, or cell membrane. The location
  must be annotated for the entry's reference sequence. The `early_tm_90`
  column flags a transmembrane helix starting at residues 1–90.

A protein with only inferred Signal annotations stays outside both classes.
This keeps the negative set from treating a lack of experimental signal
evidence as evidence that the signal is absent.

The collector uses Requests. Install the project dependencies from the
repository root with `.venv/bin/python -m pip install -e .`.

Run a two-page preview from the repository root using a new output directory.

```sh
.venv/bin/python scripts/collect_uniprot.py \
  --max-pages 2 --output-dir data/processed/my_uniprot_preview
```

For the full collection, omit `--max-pages` and choose a new output directory.
To walk through saved entry JSON files offline, use
`--input-json-dir data/raw/pilot` in place of `--max-pages 2`.

Both classes have a TSV joined by accession to a FASTA of full sequences.
`filter_counts.tsv` shows the input, kept, and dropped counts at each step.
Both class branches start from the last shared count. `run.json` records the
query, release, and collection size for live API runs.

## Data preparation

Run dataset preparation from the repository root after collecting the full UniProt dataset.
The script uses MMseqs2 from the current Python environment or from `PATH`.
Release `18-8cc5c` was tested with the settings below.

```sh
.venv/bin/python scripts/prepare_data.py
```

MMseqs2 clusters the two classes separately with connected components, 30%
sequence identity, and 40% coverage of both sequences. The script keeps one
representative per cluster and splits each class 80/20 using seed `42`. It
assigns folds 1–5 within the training set.

`data/processed/prepared/` contains `training.tsv`, `benchmark.tsv`, and a
matching FASTA for each. The benchmark rows have an empty `cv_fold` field.
The `clusters/` subdirectory holds the representative sequences and annotations
along with the original MMseqs2 membership tables. `run.json` records the
cluster counts, software version, split settings, and fold sizes. Use
`--output-dir` with a new directory to rerun the preparation.

## Dataset analysis

Run the analysis from the repository root after dataset preparation. WebLogo
uses Ghostscript to render the cleavage-site figures. On macOS, install it
with `brew install ghostscript`.

```sh
.venv/bin/python scripts/analyze_data.py
```

`data/processed/analysis/` contains separate training and benchmark figures
for protein lengths by class, signal peptide lengths, amino acid composition,
taxonomy, and cleavage-site logos. Each logo uses the 13 residues immediately
before the cut and the first two after it. The aligned windows are saved as FASTA.

`summary.json` records the underlying counts and length statistics. The
composition reference is the complete Swiss-Prot release `2026_04`.
Taxonomy counts group scientific names by dropping explicit strain, isolate,
subspecies, and variety qualifiers. The figures show the ten most represented
species and the summary includes every group.
[Swiss-Prot release statistics](https://web.expasy.org/docs/relnotes/relstat.html)

## Von Heijne classifier

Run the classifier after dataset preparation.

```sh
.venv/bin/python scripts/train_von_heijne.py
```

The classifier adds one pseudocount to each residue and position in the
`−13…−1, +1…+2` cleavage window. Each weight is the natural log of the
resulting residue probability divided by its Swiss-Prot frequency. The
protein-level score is the maximum sum of weights over the complete
15-residue windows in its first 90 residues.

Each run fits the matrix on three folds and chooses the threshold that
maximizes F1 on the next validation fold. The remaining fold provides one
test prediction per protein. The cross-validation report summarizes
precision, recall, accuracy, MCC, and F1 across the five test folds as mean
and standard error.

`data/processed/models/von_heijne_cv/` contains the fitted weights, validation
curves, test predictions, metrics, and a plot of the threshold choice for
the first run. Use `--output-dir` with a new directory to rerun.

## Support Vector Machine

```sh
.venv/bin/python scripts/cross_validate_svm.py
```

The SVM uses 20 N-terminal amino-acid frequencies and two hydropathy
features. In each training split, the median signal peptide length sets the
composition window. A Random Forest ranks the features, and a scaler
standardizes the selected columns before fitting the RBF SVM.

Nested cross-validation selects `k`, `C`, and `gamma` by mean MCC on four
inner validation folds. The best configuration is refitted and evaluated
on the held-out outer fold. `data/processed/models/svm_cv/cross_validation.json`
records the settings and metrics for each outer fold.

## Independent benchmark

```sh
.venv/bin/python scripts/evaluate_benchmark.py
```

The benchmark command chooses the von Heijne threshold by maximal F1 on
out-of-fold training scores and selects the SVM settings by mean validation
MCC on the training folds. It refits both models on the full training set
before evaluating the same held-out proteins. It writes a JSON report and
paired predictions to `data/processed/models/benchmark/`. Use `--output-dir`
with a new directory to rerun either command.

## Repository structure

-  — raw and processed biological data
-  — exploratory analysis
- `src/signal_peptide_prediction/` contains the Python implementation.
- `scripts/` contains the command-line entry points.
-  — automated tests
-  — figures and tables
-  — scientific project report

## Status

Work in progress.

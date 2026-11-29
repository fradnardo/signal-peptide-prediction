# Signal Peptide Prediction

Detects secretory signal peptides in eukaryotic protein sequences and
compares a von Heijne scoring matrix with an RBF Support Vector Machine.
The pipeline starts from reviewed UniProtKB entries. An optional 1D CNN
extends the comparison on the same held-out benchmark.

## Try the offline demo

From a fresh clone with Python 3.12, run the demo and its smoke test.

```sh
python3 scripts/demo.py
python3 -m unittest discover -s tests
```

The demo fits a von Heijne matrix on the bundled toy examples, chooses its
threshold on separate toy examples, and scores two query proteins.
The TSV shows each score, the threshold, and the one-based position of the
last signal peptide residue for positive calls. The toy examples illustrate
the scoring workflow. The scientific results come from the UniProt benchmark
below. The demo uses only the Python standard library and local files.

Pass a FASTA path to score your own records with the toy matrix.

```sh
python3 scripts/demo.py examples/demo/queries.fasta
```

## Results

The results use UniProtKB release `2026_04`. After clustering, the training
set contained 8,769 proteins and the benchmark contained 2,192 proteins
(220 positives and 1,972 negatives). All model settings were selected using
the training set.

| Held-out benchmark | Von Heijne | SVM | 1D CNN |
| --- | ---: | ---: | ---: |
| MCC | 0.6891 | **0.8131** | 0.7255 |
| F1 | 0.7121 | **0.8318** | 0.7467 |
| Precision | 0.8011 | **0.8318** | 0.6426 |
| Recall | 0.6409 | 0.8318 | **0.8909** |
| Accuracy | 0.9480 | **0.9662** | 0.9393 |
| False positives | 35 | 37 | 109 |
| False negatives | 79 | 37 | 24 |

Five-fold training cross-validation gave mean MCC values of 0.6770 ± 0.0129
for von Heijne and 0.8095 ± 0.0133 for the SVM. The uncertainty values are
standard errors across the five fold scores.

### Error analysis

The analyses in this section focus on the two baseline models.

The SVM recovered 60 benchmark positives missed by von Heijne and missed
18 that von Heijne detected.

#### Early transmembrane regions

Among 160 negatives with an annotated transmembrane region starting in the
first 90 residues, von Heijne misclassified 21 (13.1%) and the SVM
misclassified 24 (15.0%). Among the other 1,812 negatives, the rates were
0.77% and 0.72%, respectively. All six shared false positives had an early
transmembrane region. Both models missed the only positive with one.

#### Von Heijne false-negative sequence logo

The sequence logos align the annotated cleavage sites of all 79 von Heijne
false negatives and 881 training positives in the same 15-residue window.
The annotated cut lies between positions −1 and +1. At −1, alanine fell
from 51.5% in training to 31.6% in the missed positives, while glycine rose
from 19.2% to 27.8% and serine from 11.0% to 19.0%. At −3, valine rose
from 19.9% to 43.0%. In the final scoring matrix, alanine contributes
more to the score at −1 than either glycine or serine.

Among its 141 true positives, von Heijne located the exact cleavage site in
109 (77.3%). Of the 32 incorrect predictions, 28 placed the cut before the
annotated site. The median offset among incorrect sites was −3 residues.

#### SVM false-negative features

The comparison covered all 22 input features and the annotated signal
peptide length. The composition features use the first 22 residues. The
hydropathy features use five-residue windows over the first 40 residues.

| Measurement | Training positives (881) | Benchmark true positives (183) | Benchmark false negatives (37) |
| --- | ---: | ---: | ---: |
| Mean leucine content | 21.7% | 22.8% | 15.0% |
| Mean hydropathy per sequence, median | 0.60 | 0.65 | 0.38 |
| Peak hydropathy per sequence, median | 3.48 | 3.54 | 2.96 |
| Signal peptide length, median (Q1–Q3) | 22 (19–25) | 22 (19–24) | 23 (19–30) |

Signal peptide lengths had similar medians and a wider interquartile
range among missed positives. The lower hydropathy peak also appeared
among the 49 positives with a first transmembrane region starting after
residue 90 (median 3.04 for false negatives and 3.48 for true positives).

#### Errors by taxonomic group

For each group, the false-positive rate (FPR) divides false positives by
the number of negatives. The false-negative rate (FNR) divides false
negatives by the number of positives.

| Group | Positives | Negatives | Von Heijne FPR | SVM FPR | Von Heijne FNR | SVM FNR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Metazoa | 181 | 1,089 | 2.39% | 2.02% | 35.91% | 17.13% |
| Fungi | 22 | 512 | 0.78% | 1.37% | 31.82% | 22.73% |
| Plants | 11 | 320 | 1.56% | 2.19% | 36.36% | 0.00% |
| Other eukaryotes | 6 | 51 | 0.00% | 1.96% | 50.00% | 16.67% |

The SVM had a lower observed FNR in all four groups. Metazoa accounted for
34 of the 42 fewer false negatives and was the only group with a lower SVM
FPR. At the species level, human false negatives fell from 27 to 19 out of
71 positives, and false positives fell from 17 to 11 out of 555 negatives.
The 0% SVM FNR in plants represents 11 correctly classified positives.

### Benchmark sensitivity to sequence similarity

An MMseqs2 search of the benchmark against the training FASTA found 57
alignments with ≥30% sequence identity, ≥40% coverage of both sequences,
and E-value ≤0.001. The alignments involved 51 benchmark proteins (2.3%),
and 14 pairs had opposite labels. The most similar opposite-label pair had
96.8% identity and full coverage of both sequences. Clustering the two
classes separately leaves this type of cross-class similarity unchecked.

The sensitivity check used the frozen predictions to recalculate MCC and F1
after excluding the 51 benchmark proteins with a detected training match.
The SVM retained its advantage on the remaining 2,141 proteins (209 positives).

| Model | MCC, full | MCC, filtered | F1, full | F1, filtered |
| --- | ---: | ---: | ---: | ---: |
| Von Heijne | 0.6891 | 0.6916 | 0.7121 | 0.7143 |
| SVM | 0.8131 | 0.8183 | 0.8318 | 0.8361 |

## Run the benchmark

The reported run used Python 3.12 and MMseqs2 `18-8cc5c`. Put `mmseqs` on
`PATH` or pass its executable path to `prepare_data.py` with `--mmseqs`.
Run these commands from the repository root.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -e .
.venv/bin/python scripts/collect_uniprot.py --output-dir data/processed/uniprot
.venv/bin/python scripts/prepare_data.py
.venv/bin/python scripts/evaluate_benchmark.py
```

The live collection uses the current UniProt release and records it in
`data/processed/uniprot/run.json`. To reproduce the numbers above, use the
prepared split from release `2026_04` as the benchmark command's
`--input-dir`. Generated datasets and reports are kept outside Git.
Use a fresh `--output-dir` for any rerun.

The benchmark command produces the metrics and paired predictions. The
error analysis combines those predictions with sequence, cleavage-site,
and transmembrane annotations to produce separate local reports.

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
  column flags an annotated transmembrane region with an exact start at
  residues 1–90.

A protein with only inferred Signal annotations stays outside both classes.
This keeps the negative set from treating a lack of experimental signal
evidence as evidence that the signal is absent.

Run a two-page preview from the repository root using a new output directory.

```sh
.venv/bin/python scripts/collect_uniprot.py \
  --max-pages 2 --output-dir data/processed/my_uniprot_preview
```

To run offline with saved UniProt entry JSON files, use `--input-json-dir`
with the directory containing those files.

Both classes have a TSV joined by accession to a FASTA of full sequences.
`filter_counts.tsv` shows the input, kept, and dropped counts at each step.
Both class branches start from the last shared count. `run.json` records the
query, release, and collection size for live API runs.

## Data preparation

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
features. The hydropathy features are the mean and maximum Kyte–Doolittle
scores from five-residue sliding windows over the first 40 residues. In
each training split, the median signal peptide length sets the composition
window. A Random Forest ranks the features, and a scaler standardizes the
selected columns before fitting the RBF SVM.

Nested cross-validation selects `k`, `C`, and `gamma` by mean MCC on four
inner validation folds. The best configuration is refitted and evaluated
on the held-out outer fold. `data/processed/models/svm_cv/cross_validation.json`
records the settings and metrics for each outer fold.

## Independent benchmark

The benchmark command fits the calibration matrix on the positives from
training folds 1–4 and fixes the von Heijne threshold by maximum F1 on
fold 5. For the SVM, it selects settings by mean MCC across the five
training folds. It refits both models on the full training set before
evaluating the same held-out proteins. The fixed threshold was 6.976206,
and the SVM used `k = 22`, `C = 1`, and `gamma = 0.5 / 22`.

The reported benchmark follows the single-fold calibration protocol. An
earlier evaluation on the same held-out set used a threshold from pooled
training-fold scores. The command writes a JSON report and paired predictions to
`data/processed/models/benchmark/`.

## Optional 1D CNN

Run the CNN on CPU after preparing the data.

```sh
.venv/bin/python -m pip install -e '.[cnn]'
.venv/bin/python scripts/train_cnn.py
```

The CNN one-hot encodes the first 90 residues and applies two 1D
convolutions with masked max pooling. It predicts signal peptide presence
for each protein. Class-weighted binary cross-entropy accounts for the
imbalance in the fit data.

The first fit uses folds 1–4. Fold 5 selects the epoch with the lowest
validation loss and the score threshold with the highest F1 at that epoch.
The model then trains from scratch on all five folds for the selected
number of epochs before scoring the benchmark with the fixed threshold.
`data/processed/models/cnn_benchmark/` contains the settings, validation
history, benchmark metrics, and one prediction per protein.

The CNN recovered more benchmark positives than the SVM and produced more
false positives. It misclassified 87 of the 160 negatives with an early
transmembrane region (54.4%), compared with 24 for the SVM and 21 for von
Heijne. This comparison is exploratory because the CNN was evaluated after
the original benchmark error analysis.

## Repository structure

- `src/signal_peptide_prediction/` contains the Python implementation.
- `scripts/` contains the command-line entry points.
- `examples/demo/` and `tests/` contain the toy FASTA data and offline smoke tests.
- `pyproject.toml` declares the Python dependencies.
- `data/processed/` holds generated datasets, figures, and reports. Git ignores it.

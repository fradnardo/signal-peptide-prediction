"""Train a small 1D CNN and evaluate it on the independent benchmark."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from .metrics import classification_metrics
from .prepare_data import DEFAULT_SEED, FOLD_COUNT, write_tsv
from .swissprot import SWISSPROT_COMPOSITION
from .train_von_heijne import threshold_curve
from .training_data import load_benchmark, load_training
from .von_heijne import SCAN_RESIDUES


RESIDUE_IDS = {aa: index for index, aa in enumerate(SWISSPROT_COMPOSITION, start=1)}
UNKNOWN_ID = len(RESIDUE_IDS) + 1
BATCH_SIZE = 64
LEARNING_RATE = 0.001


class SignalCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.first = nn.Conv1d(UNKNOWN_ID, 32, kernel_size=7, padding=3)
        self.second = nn.Conv1d(32, 32, kernel_size=5, padding=2)
        self.classifier = nn.Linear(32, 1)

    def forward(self, tokens):
        valid = tokens.unsqueeze(1) != 0
        encoded = F.one_hot(tokens, num_classes=UNKNOWN_ID + 1)[..., 1:].transpose(1, 2).float()
        # Mask padding between convolutions so it cannot feed back into real residues.
        hidden = self.first(encoded).relu().masked_fill(~valid, 0)
        hidden = self.second(hidden).relu().masked_fill(~valid, -torch.inf)
        return self.classifier(hidden.amax(dim=2)).squeeze(1)


def encode_proteins(proteins):
    rows = []
    for protein in proteins:
        prefix = protein.sequence[:SCAN_RESIDUES].upper()
        if not prefix:
            raise ValueError(f"Empty sequence for {protein.accession}")
        ids = [RESIDUE_IDS.get(aa, UNKNOWN_ID) for aa in prefix]
        rows.append(ids + [0] * (SCAN_RESIDUES - len(ids)))
    return torch.tensor(rows, dtype=torch.long), torch.tensor(
        [protein.positive for protein in proteins], dtype=torch.float32,
    )


@torch.inference_mode()
def score_proteins(model, tokens):
    model.eval()
    return torch.cat([model(batch) for batch in tokens.split(BATCH_SIZE)])


def fit_cnn(proteins, epochs, seed, validation=None):
    torch.manual_seed(seed)
    model = SignalCNN()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    tokens, labels = encode_proteins(proteins)
    positives = labels.sum()
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=(len(labels) - positives) / positives)
    batches = DataLoader(TensorDataset(tokens, labels), batch_size=BATCH_SIZE, shuffle=True,
                         generator=torch.Generator().manual_seed(seed))

    history = []
    best = None
    for epoch in range(1, epochs + 1):
        model.train()
        for batch, targets in batches:
            optimizer.zero_grad()
            loss = loss_fn(model(batch), targets)
            loss.backward()
            optimizer.step()

        if validation is not None:
            validation_tokens, validation_labels = validation
            logits = score_proteins(model, validation_tokens)
            loss = loss_fn(logits, validation_labels).item()
            if best is None or loss < best["loss"]:
                scored = zip(logits.tolist(), validation_labels.bool().tolist(), strict=True)
                _, cutoff = threshold_curve(scored)
                best = {"epoch": epoch, "loss": loss, "cutoff": cutoff}
            history.append({"epoch": epoch, "loss": loss})
    return model, {"best": best, "history": history}


def evaluate_cnn(input_dir, output, epochs, seed):
    folds = load_training(input_dir)
    fit = [protein for fold, proteins in folds.items() if fold != FOLD_COUNT for protein in proteins]
    validation = folds[FOLD_COUNT]
    training = fit + validation

    _, calibration = fit_cnn(fit, epochs, seed, encode_proteins(validation))
    best = calibration["best"]
    threshold = best["cutoff"]["threshold"]
    print(f"CNN | selected epoch {best['epoch']} and logit threshold {threshold:.6f}", flush=True)
    model, _ = fit_cnn(training, best["epoch"], seed)

    benchmark = load_benchmark(input_dir)
    overlap = {protein.accession for protein in training} & {protein.accession for protein in benchmark}
    if overlap:
        raise ValueError(f"Training and benchmark share {len(overlap)} accessions.")
    tokens, labels = encode_proteins(benchmark)
    scores = score_proteins(model, tokens)
    predicted = scores >= threshold
    positive = labels.bool()
    tp = int((predicted & positive).sum())
    fp = int((predicted & ~positive).sum())
    fn = int((~predicted & positive).sum())
    tn = int((~predicted & ~positive).sum())

    rows = (
        {"accession": protein.accession, "label": protein.label, "cnn_logit": score,
         "cnn_prediction": "positive" if detected else "negative"}
        for protein, score, detected in zip(benchmark, scores.tolist(), predicted.tolist(), strict=True)
    )
    write_tsv(output / "predictions.tsv", rows, ("accession", "label", "cnn_logit", "cnn_prediction"))
    return {
        "training": {
            "proteins": len(training), "validation_fold": FOLD_COUNT, "seed": seed,
            "prefix_length": SCAN_RESIDUES, "max_epochs": epochs, "batch_size": BATCH_SIZE,
            "learning_rate": LEARNING_RATE, "torch_version": torch.__version__,
            "calibration": calibration,
        },
        "benchmark": {
            "proteins": len(benchmark), "positives": tp + fn, "negatives": tn + fp,
            "cnn": {"tp": tp, "fp": fp, "fn": fn, "tn": tn, **classification_metrics(tp, fp, fn, tn)},
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=Path("data/processed/prepared"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed/models/cnn_benchmark"))
    parser.add_argument("--epochs", type=int, default=20, help="Maximum epochs to evaluate on fold 5.")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--threads", type=int, default=4, help="CPU threads used by PyTorch.")
    args = parser.parse_args()
    if args.epochs < 1 or args.threads < 1:
        parser.error("--epochs and --threads must be positive.")

    destination = args.output_dir.resolve()
    if destination.exists():
        parser.error(f"Output directory already exists: {destination}")

    torch.set_num_threads(args.threads)
    try:
        destination.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".cnn-", dir=destination.parent) as temporary:
            output = Path(temporary) / "output"
            output.mkdir()
            report = evaluate_cnn(args.input_dir, output, args.epochs, args.seed)
            (output / "benchmark.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            output.rename(destination)
    except (OSError, ValueError) as error:
        parser.exit(1, f"CNN benchmark failed: {error}\n")

    print(f"Saved CNN benchmark results to {destination}")

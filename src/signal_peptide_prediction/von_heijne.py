"""Fit a position-specific log-odds matrix and scan an N-terminal sequence."""

from collections import Counter
from math import log

from .cleavage import RESIDUE_POSITIONS, RESIDUES_BEFORE
from .swissprot import SWISSPROT_COMPOSITION


SCAN_RESIDUES = 90
PSEUDOCOUNT = 1


def fit_matrix(windows):
    """Return the scoring columns and the counts and probabilities used to fit them."""
    windows = list(windows)
    if not windows or any(len(window) != len(RESIDUE_POSITIONS) for window in windows):
        raise ValueError("The matrix needs complete 15-residue cleavage windows.")

    background_total = sum(SWISSPROT_COMPOSITION.values())
    background = {aa: percent / background_total for aa, percent in SWISSPROT_COMPOSITION.items()}
    matrix, details = [], []
    for position, column in zip(RESIDUE_POSITIONS, zip(*windows), strict=True):
        observed = Counter(aa for aa in column if aa in background)
        # An ambiguous residue is missing only at its own position.
        total = observed.total()
        denominator = total + PSEUDOCOUNT * len(background)
        weights = {}
        for aa, expected in background.items():
            probability = (observed[aa] + PSEUDOCOUNT) / denominator
            weight = log(probability / expected)
            weights[aa] = weight
            details.append({
                "position": position, "amino_acid": aa, "observed": observed[aa],
                "standard_residues": total, "probability": probability,
                "background": expected, "weight": weight,
            })
        matrix.append(weights)
    return matrix, details


def best_candidate(sequence, matrix):
    """Return the maximum score and its one-based cleavage-after coordinate."""
    prefix = sequence[:SCAN_RESIDUES].upper()
    width = len(RESIDUE_POSITIONS)
    if len(prefix) < width:
        raise ValueError("At least 15 residues are needed for a complete scoring window.")
    best_score, best_cut = None, None
    for start in range(len(prefix) - width + 1):
        window = prefix[start:start + width]
        # Unknown residues contribute zero log-odds evidence when scoring.
        score = sum(column.get(aa, 0.0) for aa, column in zip(window, matrix, strict=True))
        if best_score is None or score > best_score:
            best_score = score
            best_cut = start + RESIDUES_BEFORE
    return best_score, best_cut

"""Extract N-terminal composition and hydropathy features for the SVM."""

import argparse
import json
from collections import Counter
from math import ceil
from pathlib import Path
from statistics import mean, median

from .prepare_data import read_fasta


HYDROPATHY_LENGTH = 40
HYDROPATHY_WINDOW = 5

# Kyte–Doolittle scale: https://web.expasy.org/protscale/pscale/Hydropath.Doolittle.html
KYTE_DOOLITTLE = {
    "A": 1.8, "C": 2.5, "D": -3.5, "E": -3.5, "F": 2.8,
    "G": -0.4, "H": -3.2, "I": 4.5, "K": -3.9, "L": 3.8,
    "M": 1.9, "N": -3.5, "P": -1.6, "Q": -3.5, "R": -4.5,
    "S": -0.8, "T": -0.7, "V": 4.2, "W": -0.9, "Y": -1.3,
}


def fit_composition_length(signal_peptide_lengths):
    """Derive n from the positive records in the current fit subset."""
    return ceil(median(signal_peptide_lengths))


def hydropathy_window_means(sequence):
    """Average Kyte–Doolittle scores within each valid N-terminal window."""
    prefix = sequence[:HYDROPATHY_LENGTH].upper()
    profile = []
    for start in range(len(prefix) - HYDROPATHY_WINDOW + 1):
        window = prefix[start:start + HYDROPATHY_WINDOW]
        # Skip undefined windows without joining residues across an unknown position.
        if all(amino_acid in KYTE_DOOLITTLE for amino_acid in window):
            profile.append(sum(KYTE_DOOLITTLE[aa] for aa in window) / HYDROPATHY_WINDOW)

    if not profile:
        raise ValueError("The N-terminus has no complete 5-residue window with known hydropathy.")
    return profile


def extract_features(sequence, composition_length):
    """Return 20 amino acid fractions and two hydropathy features in a fixed order."""
    if composition_length < 1:
        raise ValueError("The composition length must be positive.")

    counts = Counter(sequence[:composition_length].upper())
    standard_total = sum(counts[aa] for aa in KYTE_DOOLITTLE)
    if not standard_total:
        raise ValueError("The composition prefix has no standard amino acids.")

    features = {f"composition_{aa}": counts[aa] / standard_total for aa in KYTE_DOOLITTLE}
    profile = hydropathy_window_means(sequence)
    features["hydropathy_mean"] = mean(profile)
    features["hydropathy_max"] = max(profile)
    return features


def main():
    parser = argparse.ArgumentParser(description="Show the 22 SVM features for a FASTA record.")
    parser.add_argument("--fasta", type=Path, default=Path("data/processed/prepared/training.fasta"))
    parser.add_argument("--accession", required=True, help="Accession in the FASTA file.")
    parser.add_argument("--composition-length", type=int, required=True, help="n from the fit subset.")
    args = parser.parse_args()

    try:
        sequences = read_fasta(args.fasta)
        if args.accession not in sequences:
            raise ValueError(f"Accession {args.accession!r} is missing from {args.fasta}.")
        features = extract_features(sequences[args.accession], args.composition_length)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Feature extraction failed: {error}\n")

    print(json.dumps(features, indent=2))

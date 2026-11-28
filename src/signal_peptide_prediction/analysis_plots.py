"""Draw the figures for one prepared dataset split."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import weblogo


POSITIVE = "#126789"
NEGATIVE = "#B6532B"
BACKGROUND = "#7E8A96"
CLASSES = ("positive", "negative")


def save_figure(figure, path):
    sns.despine(fig=figure)
    figure.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(figure)


def protein_lengths(output, title, lengths):
    figure, axis = plt.subplots(figsize=(8, 4.4), layout="constrained")
    data = {
        "length": lengths["positive"] + lengths["negative"],
        "class": ["Positive"] * len(lengths["positive"]) + ["Negative"] * len(lengths["negative"]),
    }
    # Normalize each class independently so its sample size does not mask its shape.
    sns.histplot(
        data=data, x="length", hue="class", hue_order=["Positive", "Negative"],
        palette={"Positive": POSITIVE, "Negative": NEGATIVE}, bins=34, log_scale=True,
        stat="percent", common_norm=False, element="step", fill=False, linewidth=2, ax=axis,
    )
    axis.set(
        title=f"{title} · Protein length by class",
        xlabel="Protein length (residues, log scale)",
        ylabel="Proteins within class (%)",
    )
    save_figure(figure, output / "protein_lengths.png")


def signal_peptide_lengths(output, title, lengths):
    figure, axis = plt.subplots(figsize=(8, 4.4), layout="constrained")
    sns.histplot(x=lengths, discrete=True, color=POSITIVE, edgecolor="white", ax=axis)
    axis.axvline(np.median(lengths), color="#203947", linestyle="--", label=f"Median {np.median(lengths):g}")
    axis.set(
        title=f"{title} · Signal peptide length",
        xlabel="Signal peptide length (residues)",
        ylabel="Positive proteins",
    )
    axis.legend(frameon=False)
    save_figure(figure, output / "signal_peptide_lengths.png")


def amino_acid_composition(output, title, observed, reference, release):
    figure, axis = plt.subplots(figsize=(9.5, 4.4), layout="constrained")
    positions = np.arange(len(reference))
    axis.bar(positions - 0.19, [observed[aa] for aa in reference], width=0.38,
             color=POSITIVE, label="Signal peptides")
    axis.bar(positions + 0.19, list(reference.values()), width=0.38,
             color=BACKGROUND, label=f"Swiss-Prot {release}")
    axis.set(xticks=positions, xticklabels=list(reference), xlabel="Amino acid",
             ylabel="Residues (%)", title=f"{title} · Signal peptide composition")
    axis.legend(frameon=False)
    save_figure(figure, output / "amino_acid_composition.png")


def taxonomy_bars(axis, counts, limit=None):
    categories = counts["positive"].keys() | counts["negative"].keys()
    groups = sorted(categories, key=lambda name: (-sum(counts[label].get(name, 0) for label in CLASSES), name))
    groups = groups[:limit]
    positives = [counts["positive"].get(group, 0) for group in groups]
    negatives = [counts["negative"].get(group, 0) for group in groups]
    axis.barh(groups, positives, color=POSITIVE, label="Positive")
    axis.barh(groups, negatives, left=positives, color=NEGATIVE, label="Negative")
    axis.invert_yaxis()
    axis.grid(axis="y", visible=False)
    axis.set_xlabel("Proteins")


def taxonomy(output, title, counts):
    figure, axes = plt.subplots(1, 2, figsize=(11, 5.3), layout="constrained")
    taxonomy_bars(axes[0], counts["kingdom"])
    taxonomy_bars(axes[1], counts["species"], limit=10)
    axes[0].set_title("Kingdom")
    axes[1].set_title("Most represented species (up to 10)")
    axes[0].legend(frameon=False, loc="lower right")
    figure.suptitle(f"{title} · Taxonomic representation")
    save_figure(figure, output / "taxonomy.png")


def cleavage_logo(output, title, residue_counts, aligned_count):
    alphabet = weblogo.unambiguous_protein_alphabet
    counts = np.array([[column.get(aa, 0) for aa in alphabet] for column in residue_counts.values()])
    data = weblogo.LogoData.from_counts(alphabet, counts)
    options = weblogo.LogoOptions(
        logo_title=f"{title} cleavage-site logo (n={aligned_count})",
        xaxis_label="Position relative to cleavage (cut between -1 and +1)",
        annotate=[f"{position:+d}" for position in residue_counts],
        stack_width=20,
        scale_width=False,
        show_fineprint=False,
    )
    logo = weblogo.LogoFormat(data, options)
    (output / "cleavage_logo.png").write_bytes(weblogo.png_print_formatter(data, logo))

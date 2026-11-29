"""Binary classification metrics shared by the two models."""

from math import sqrt
from statistics import mean, stdev


METRICS = ("precision", "recall", "accuracy", "mcc", "f1")


def classification_metrics(tp, fp, fn, tn):
    denominator = sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return {
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "accuracy": (tp + tn) / (tp + fp + fn + tn),
        "mcc": (tp * tn - fp * fn) / denominator if denominator else 0.0,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
    }


def summarize_metrics(fold_metrics):
    summary = {}
    for metric in METRICS:
        values = [fold[metric] for fold in fold_metrics]
        summary[metric] = {
            "mean": mean(values),
            "standard_error": stdev(values) / sqrt(len(values)),
        }
    return summary

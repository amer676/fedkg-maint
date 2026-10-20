"""Paired significance tests between two experiments' per-sample errors on the same test set.

Usage:
    python -m fedkg.eval.significance outputs/fedavg/predictions.csv outputs/centralized/predictions.csv

For claims across random seeds, run each experiment with several `--set seed=...` values and
compare the per-seed metric lists with `paired_test` as well.
"""

import argparse
import json

import numpy as np
import pandas as pd
from scipy import stats


def paired_test(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    """Wilcoxon signed-rank + paired t-test on matched samples (e.g. absolute errors)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    diff = a - b
    wilcoxon_p = float(stats.wilcoxon(a, b).pvalue) if np.any(diff != 0) else 1.0
    return {"n": len(a), "mean_a": float(a.mean()), "mean_b": float(b.mean()), "mean_diff": float(diff.mean()),
            "wilcoxon_p": wilcoxon_p, "ttest_p": float(stats.ttest_rel(a, b).pvalue) if len(a) > 1 else float("nan")}


def compare_predictions(path_a: str, path_b: str) -> dict[str, float]:
    """Compare absolute errors of two predictions.csv files, matched on sample id."""
    a, b = pd.read_csv(path_a), pd.read_csv(path_b)
    a = a.assign(k=a.groupby("id").cumcount())
    b = b.assign(k=b.groupby("id").cumcount())
    m = a.merge(b, on=["id", "k"], suffixes=("_a", "_b"))
    return paired_test((m.y_pred_a - m.y_true_a).abs(), (m.y_pred_b - m.y_true_b).abs())


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("a")
    p.add_argument("b")
    args = p.parse_args(argv)
    print(json.dumps(compare_predictions(args.a, args.b), indent=2))


if __name__ == "__main__":
    main()

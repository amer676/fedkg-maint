"""Task metrics: RMSE + NASA score for RUL regression, F1 + PR-AUC for failure classification."""

import numpy as np
from sklearn.metrics import average_precision_score, f1_score


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(y_pred) - np.asarray(y_true)) ** 2)))


def nasa_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """PHM08 scoring function (Saxena et al., 2008); late predictions are penalized more than early ones."""
    d = np.asarray(y_pred, dtype=np.float64) - np.asarray(y_true, dtype=np.float64)
    return float(np.sum(np.where(d < 0, np.exp(-d / 13.0) - 1, np.exp(d / 10.0) - 1)))


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {"rmse": rmse(y_true, y_pred), "nasa_score": nasa_score(y_true, y_pred),
            "mae": float(np.mean(np.abs(np.asarray(y_pred) - np.asarray(y_true))))}


def classification_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    y_true = np.asarray(y_true).astype(int)
    pr_auc = float(average_precision_score(y_true, y_prob)) if y_true.any() else float("nan")
    return {"f1": float(f1_score(y_true, np.asarray(y_prob) >= threshold, zero_division=0)),
            "pr_auc": pr_auc, "positive_rate": float(y_true.mean())}


def compute_metrics(task: str, y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return regression_metrics(y_true, y_pred) if task == "regression" else classification_metrics(y_true, y_pred)

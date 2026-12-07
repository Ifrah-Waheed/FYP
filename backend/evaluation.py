import json
from pathlib import Path


def recorded_evaluation(path: Path, name: str) -> dict | None:
    """Read held-out metrics written by the existing training commands."""
    try:
        artifact = json.loads(path.read_text(encoding="utf-8"))
        metrics = artifact["test"]
        samples = metrics["samples"]
        accuracy = metrics["accuracy"]
        balanced = metrics["balanced_accuracy"]
        kappa = metrics["quadratic_weighted_kappa"]
    except (OSError, ValueError, KeyError, TypeError):
        return None
    if type(samples) is not int or samples <= 0:
        return None
    if (any(type(value) not in (int, float) for value in (accuracy, balanced, kappa))
            or not (0 <= accuracy <= 1 and 0 <= balanced <= 1 and -1 <= kappa <= 1)):
        return None
    macro_f1 = metrics.get("macro_f1")
    if macro_f1 is None:
        matrix = metrics.get("confusion_matrix")
        if isinstance(matrix, list) and len(matrix) == 5 and all(
            isinstance(row, list) and len(row) == 5 and all(type(v) is int and v >= 0 for v in row) for row in matrix
        ):
            totals = [sum(matrix[i]) + sum(row[i] for row in matrix) for i in range(5)]
            scores = [2 * matrix[i][i] / total for i, total in enumerate(totals) if total]
            macro_f1 = sum(scores) / len(scores) if scores else None
    return {
        "name": name, "task": "DR grading",
        "dataset": artifact.get("dataset") if isinstance(artifact.get("dataset"), str) else None,
        "split": f"Held-out test ({samples} images)",
        "accuracy": accuracy, "balanced_accuracy": balanced, "kappa": kappa,
        "sensitivity": None, "specificity": None, "auc": None, "inference_ms": metrics.get("inference_ms"),
        "macro_f1": macro_f1, "coverage": metrics.get("coverage"), "accepted_accuracy": metrics.get("accepted_accuracy"),
        "status": "Evaluated",
    }

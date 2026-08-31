from sklearn import metrics

from common.paths import LABEL_NAMES


def classification_metrics(y_true, y_pred):
    return {
        "accuracy": float(metrics.accuracy_score(y_true, y_pred)),
        "precision": float(metrics.precision_score(y_true, y_pred, average="binary", zero_division=0)),
        "recall": float(metrics.recall_score(y_true, y_pred, average="binary", zero_division=0)),
        "f1": float(metrics.f1_score(y_true, y_pred, average="binary", zero_division=0)),
        "macro_precision": float(metrics.precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_recall": float(metrics.recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_f1": float(metrics.f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_precision": float(metrics.precision_score(y_true, y_pred, average="weighted", zero_division=0)),
        "weighted_recall": float(metrics.recall_score(y_true, y_pred, average="weighted", zero_division=0)),
        "weighted_f1": float(metrics.f1_score(y_true, y_pred, average="weighted", zero_division=0)),
    }


def full_report(y_true, y_pred):
    return {
        "metrics": classification_metrics(y_true, y_pred),
        "classification_report": metrics.classification_report(
            y_true, y_pred, target_names=LABEL_NAMES, digits=4, zero_division=0
        ),
        "confusion_matrix": metrics.confusion_matrix(y_true, y_pred).tolist(),
    }

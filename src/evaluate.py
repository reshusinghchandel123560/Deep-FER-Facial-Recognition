"""Evaluate the trained model on the held-out test set and save reports/plots.

Usage:  python -m src.evaluate [--model models/deepfer_cnn.keras]
"""
import argparse
import hashlib
import json

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix

from .config import CLASSES, MODEL_PATH, OUTPUTS_DIR
from .data import load_dataset


def duplicate_mask(X_train, X_test):
    """True for test images that have a pixel-identical copy in the training set.

    The dataset contains such duplicates (about 8% of the test set), which makes the plain test
    accuracy slightly optimistic; accuracy on the remaining images is reported as well.
    """
    seen = {hashlib.md5(x.tobytes()).hexdigest() for x in X_train}
    return np.array([hashlib.md5(x.tobytes()).hexdigest() in seen for x in X_test])


def predict_test(model, X, batch_size=256):
    return model.predict(X, batch_size=batch_size, verbose=0)


def plot_confusion(cm, path, normalize=False):
    if normalize:
        cm = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    sns.heatmap(cm, annot=True, fmt=".2f" if normalize else "d", cmap="Blues",
                xticklabels=CLASSES, yticklabels=CLASSES, ax=ax, cbar=False)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title("Confusion matrix" + (" (row-normalised)" if normalize else ""))
    fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)


def plot_per_class(report, path):
    fig, ax = plt.subplots(figsize=(9, 4.5))
    x = np.arange(len(CLASSES)); w = 0.27
    for k, (m, c) in enumerate([("precision", "#4C78A8"), ("recall", "#F58518"),
                                ("f1-score", "#54A24B")]):
        ax.bar(x + (k - 1) * w, [report[c_][m] for c_ in CLASSES], w, label=m, color=c)
    ax.set_xticks(x); ax.set_xticklabels(CLASSES); ax.set_ylim(0, 1)
    ax.set_title("Per-class precision / recall / F1 (test set)")
    ax.legend(); ax.grid(axis="y", alpha=0.3)
    fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)


def plot_misclassified(X, y_true, y_pred, probs, path, n=24):
    wrong = np.where(y_true != y_pred)[0]
    # show the most confidently wrong predictions
    order = wrong[np.argsort(-probs[wrong, y_pred[wrong]])][:n]
    cols = 8; rows = int(np.ceil(len(order) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.7, rows * 2.0))
    for ax in np.ravel(axes):
        ax.axis("off")
    for ax, i in zip(np.ravel(axes), order):
        ax.imshow(X[i, ..., 0], cmap="gray")
        ax.set_title(f"T:{CLASSES[y_true[i]]}\nP:{CLASSES[y_pred[i]]}", fontsize=8)
    fig.suptitle("Most confident misclassifications (T=true, P=predicted)")
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(MODEL_PATH))
    args = ap.parse_args()

    from tensorflow import keras
    model = keras.models.load_model(args.model, compile=False)
    Xtr, _, Xte, yte = load_dataset()
    probs = predict_test(model, Xte)
    ypred = probs.argmax(1)

    report = classification_report(yte, ypred, target_names=CLASSES, output_dict=True,
                                   digits=4)
    text = classification_report(yte, ypred, target_names=CLASSES, digits=4)
    print(text)
    OUTPUTS_DIR.mkdir(exist_ok=True)
    (OUTPUTS_DIR / "classification_report.txt").write_text(text)
    cm = confusion_matrix(yte, ypred)
    leak = duplicate_mask(Xtr, Xte)
    acc_clean = float((ypred[~leak] == yte[~leak]).mean())
    metrics = {"test_accuracy": float(report["accuracy"]),
               "test_accuracy_without_train_duplicates": acc_clean,
               "n_test_duplicates_of_train": int(leak.sum()),
               "macro_f1": float(report["macro avg"]["f1-score"]),
               "weighted_f1": float(report["weighted avg"]["f1-score"]),
               "per_class": {c: report[c] for c in CLASSES},
               "confusion_matrix": cm.tolist()}
    (OUTPUTS_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))
    plot_confusion(cm, OUTPUTS_DIR / "confusion_matrix.png")
    plot_confusion(cm, OUTPUTS_DIR / "confusion_matrix_normalized.png", normalize=True)
    plot_per_class(report, OUTPUTS_DIR / "per_class_metrics.png")
    plot_misclassified(Xte, yte, ypred, probs, OUTPUTS_DIR / "misclassified_examples.png")
    print(f"\nTest accuracy: {metrics['test_accuracy']:.4f}  macro-F1: {metrics['macro_f1']:.4f}")
    print(f"Accuracy excluding the {int(leak.sum())} test images that also appear in train: {acc_clean:.4f}")


if __name__ == "__main__":
    main()

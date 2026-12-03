"""Train DeepFER.

Usage (from the project root):
    python -m src.train                       # custom CNN (default)
    python -m src.train --epochs 30
    python -m src.train --model transfer      # MobileNetV2 transfer learning
"""
import argparse
import json

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras

from .config import (MODELS_DIR, OUTPUTS_DIR, EPOCHS, SEED, BATCH_SIZE)
from .data import load_dataset, train_val_split, class_weights, make_dataset
from .model import build_cnn, build_transfer


def plot_history(hist, path):
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ep = range(1, len(hist["loss"]) + 1)
    ax[0].plot(ep, hist["loss"], label="train"); ax[0].plot(ep, hist["val_loss"], label="val")
    ax[0].set_title("Loss"); ax[0].set_xlabel("epoch"); ax[0].legend()
    ax[1].plot(ep, hist["accuracy"], label="train"); ax[1].plot(ep, hist["val_accuracy"], label="val")
    ax[1].set_title("Accuracy"); ax[1].set_xlabel("epoch"); ax[1].legend()
    for a in ax:
        a.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["cnn", "transfer"], default="cnn")
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--preset", choices=["light", "strong"], default="light",
                    help="regularisation strength of the CNN (see src/model.py)")
    ap.add_argument("--schedule", choices=["cosine", "plateau"], default="cosine",
                    help="learning-rate schedule: cosine decay or reduce-on-plateau")
    ap.add_argument("--weights", default="imagenet",
                    help="transfer only: 'imagenet' or 'none'")
    ap.add_argument("--no-class-weights", action="store_true")
    ap.add_argument("--resume", action="store_true",
                    help="continue training from the saved checkpoint and append to the history")
    args = ap.parse_args()

    keras.utils.set_random_seed(SEED)
    MODELS_DIR.mkdir(exist_ok=True); OUTPUTS_DIR.mkdir(exist_ok=True)

    Xtr, ytr, Xte, yte = load_dataset()
    Xtr, Xval, ytr, yval = train_val_split(Xtr, ytr)
    print(f"train {Xtr.shape}  val {Xval.shape}  test {Xte.shape}", flush=True)

    if args.model == "cnn":
        model, name = build_cnn(args.preset), "deepfer_cnn"
        lr = args.lr
    else:
        w = None if args.weights == "none" else args.weights
        model, name = build_transfer(weights=w), "deepfer_mobilenetv2"
        lr = args.lr * 0.3
    ckpt = MODELS_DIR / f"{name}.keras"
    prev_hist, best_so_far = {}, None
    if args.resume:
        model = keras.models.load_model(ckpt, compile=False)
        hp = OUTPUTS_DIR / f"history_{name}.json"
        if hp.exists():
            prev_hist = json.loads(hp.read_text())
            best_so_far = max(prev_hist["val_accuracy"])
        print(f"resumed from {ckpt} (best val acc so far: {best_so_far})", flush=True)
    steps = int(np.ceil(len(Xtr) / args.batch_size))
    if args.schedule == "cosine":
        lr = keras.optimizers.schedules.CosineDecay(lr, decay_steps=args.epochs * steps, alpha=0.01)
    model.compile(optimizer=keras.optimizers.Adam(lr),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    model.summary(print_fn=lambda s: print(s, flush=True))

    cw = None if args.no_class_weights else class_weights(ytr)
    print("class weights:", cw, flush=True)

    callbacks = [
        keras.callbacks.ModelCheckpoint(ckpt, monitor="val_accuracy", save_best_only=True,
                                        initial_value_threshold=best_so_far, verbose=1),
        keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=args.patience,
                                      restore_best_weights=True, verbose=1),
    ]
    if args.schedule == "plateau":
        callbacks.append(keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=3, min_lr=1e-5, verbose=1))
    h = model.fit(make_dataset(Xtr, ytr, shuffle=True, batch_size=args.batch_size),
                  validation_data=make_dataset(Xval, yval, batch_size=args.batch_size),
                  epochs=args.epochs, class_weight=cw, callbacks=callbacks, verbose=2)

    hist = {k: [float(v) for v in vals] for k, vals in h.history.items()}
    for k, vals in prev_hist.items():            # prepend earlier epochs when resuming
        hist[k] = vals + hist.get(k, [])
    (OUTPUTS_DIR / f"history_{name}.json").write_text(json.dumps(hist, indent=2))
    plot_history(hist, OUTPUTS_DIR / f"training_curves_{name}.png")

    model = keras.models.load_model(ckpt, compile=False)        # best checkpoint
    model.compile(loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    test_loss, test_acc = model.evaluate(make_dataset(Xte, yte), verbose=0)
    print(f"\nBEST val_acc={max(hist['val_accuracy']):.4f}  TEST acc={test_acc:.4f}", flush=True)


if __name__ == "__main__":
    main()

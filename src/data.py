"""Data loading, caching, splitting and tf.data pipelines."""
import numpy as np
import cv2
from sklearn.model_selection import train_test_split

from .config import (CACHE_FILE, CLASSES, IMG_SIZE, TRAIN_DIR, TEST_DIR,
                     BATCH_SIZE, VAL_SPLIT, SEED)

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


def _load_folder(split_dir):
    xs, ys = [], []
    for idx, cls in enumerate(CLASSES):
        for p in sorted((split_dir / cls).iterdir()):
            if p.suffix.lower() not in IMG_EXT:
                continue
            img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            if img.shape != (IMG_SIZE, IMG_SIZE):
                img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
            xs.append(img)
            ys.append(idx)
    X = np.asarray(xs, dtype=np.uint8)[..., None]   # (N, 48, 48, 1)
    return X, np.asarray(ys, dtype=np.int64)


def load_dataset(use_cache=True):
    """Return (X_train, y_train, X_test, y_test) as uint8 arrays.

    Reading ~36k small images is slow, so the arrays are cached to one .npz file.
    """
    if use_cache and CACHE_FILE.exists():
        d = np.load(CACHE_FILE)
        return d["Xtr"], d["ytr"], d["Xte"], d["yte"]
    Xtr, ytr = _load_folder(TRAIN_DIR)
    Xte, yte = _load_folder(TEST_DIR)
    np.savez_compressed(CACHE_FILE, Xtr=Xtr, ytr=ytr, Xte=Xte, yte=yte)
    return Xtr, ytr, Xte, yte


def train_val_split(X, y):
    """Stratified train/validation split."""
    return train_test_split(X, y, test_size=VAL_SPLIT, stratify=y,
                            random_state=SEED)


def class_weights(y, power=0.5):
    """Softened inverse-frequency class weights.

    power=1 -> fully balanced, power=0 -> no weighting. 0.5 (square root) helps the
    rare 'disgust' class without making training unstable.
    """
    counts = np.bincount(y, minlength=len(CLASSES)).astype(float)
    w = (counts.sum() / (len(CLASSES) * counts)) ** power
    w = w / (w * counts).sum() * counts.sum()      # keep average weight ~1
    return {i: float(v) for i, v in enumerate(w)}


def make_dataset(X, y, shuffle=False, batch_size=BATCH_SIZE):
    import tensorflow as tf
    ds = tf.data.Dataset.from_tensor_slices((X, y))
    if shuffle:
        ds = ds.shuffle(len(X), seed=SEED, reshuffle_each_iteration=True)
    return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)

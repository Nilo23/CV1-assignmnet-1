# -*- coding: utf-8 -*-
"""
CIFAR-10: Appearance-based k-NN classifier on fixed-bin histograms.
- Classes: automobile(1), deer(4), ship(8)
- Features: grayscale OR RGB histograms with a fixed binning (51 bins/channel)
- Options: normalization, k>1, L1/L2 metrics
"""

import os
import pickle
import numpy as np
from collections import Counter
from typing import Tuple, List

# CONFIG 
DATA_BATCH_1_PATH = "/Users/babaiyldaeva/Desktop/CV1/Task-1/cifar-10-batches-py/data_batch_1"  # Show the path
TARGET_CLASSES = [1, 4, 8]
N_TRAIN_PER_CLASS = 30
NBINS = 51
BINS = np.linspace(0, 256, NBINS + 1)  # 52 boundaries → 51 intervals, 255 falls into the last one
COLOR_MODE = "gray"   # "gray" or "rgb"
NORMALIZE = True      # Normalization of histograms so that their sums equal 1
K = 3                 # k-NN (can be 1, 3, 5, …)
METRIC = "l2"         # "l2" or "l1"

# IO 
def load_cifar_batch(path: str) -> Tuple[np.ndarray, List[int]]:
    with open(path, "rb") as f:
        batch = pickle.load(f, encoding="latin1")
    return batch["data"], batch["labels"]

# IMAGE UTILS 
def split_rgb(img_flat: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    r = img_flat[0:1024].reshape(32, 32)
    g = img_flat[1024:2048].reshape(32, 32)
    b = img_flat[2048:3072].reshape(32, 32)
    return r.astype(np.float32), g.astype(np.float32), b.astype(np.float32)

def to_gray(r: np.ndarray, g: np.ndarray, b: np.ndarray) -> np.ndarray:
    return (r + g + b) / 3.0

def hist_1ch(arr: np.ndarray, bins: np.ndarray) -> np.ndarray:
    h, _ = np.histogram(arr, bins=bins)
    h = h.astype(np.float32)
    return h

def feature_vector(img_flat: np.ndarray) -> np.ndarray:
    r, g, b = split_rgb(img_flat)
    if COLOR_MODE == "rgb":
        h_r = hist_1ch(r, BINS)
        h_g = hist_1ch(g, BINS)
        h_b = hist_1ch(b, BINS)
        feat = np.concatenate([h_r, h_g, h_b], axis=0)  # length = NBINS * 3
    else:
        gray = to_gray(r, g, b)
        feat = hist_1ch(gray, BINS)  #length = NBINS

    if NORMALIZE:
        s = np.sum(feat)
        if s > 0:
            feat = feat / s
    return feat.astype(np.float32)

# DATA PREP 
def build_dataset(
    data: np.ndarray, labels: List[int],
    class_ids: List[int], n_train_per_class: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    X_train, y_train, X_test, y_test = [], [], [], []
    labels_arr = np.array(labels)

    for c in class_ids:
        idx = np.where(labels_arr == c)[0]
        if len(idx) < n_train_per_class:
            raise ValueError(f"In class {c}, there are fewer than {n_train_per_class} images.")
        train_idx = idx[:n_train_per_class]
        test_idx  = idx[n_train_per_class:]

        for i in train_idx:
            X_train.append(feature_vector(data[i]))
            y_train.append(c)
        for i in test_idx:
            X_test.append(feature_vector(data[i]))
            y_test.append(c)

    return np.vstack(X_train), np.array(y_train), np.vstack(X_test), np.array(y_test)

#k-NN (k-nearest neighbors)
def pairwise_dists(x: np.ndarray, Y: np.ndarray, metric: str = "l2") -> np.ndarray:
    if metric == "l1":
        return np.sum(np.abs(Y - x), axis=1)
    # L2 (Euclidean distance)
    return np.sqrt(np.sum((Y - x) ** 2, axis=1))

def knn_predict(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray,
                k: int = 1, metric: str = "l2") -> np.ndarray:
    preds = []
    for x in X_test:
        d = pairwise_dists(x, X_train, metric=metric)
        nn_idx = np.argpartition(d, kth=min(k, len(d)-1))[:k]
        d_local = d[nn_idx]
        y_local = y_train[nn_idx]

        votes = Counter(y_local)
        max_count = max(votes.values())
        candidates = [cls for cls, cnt in votes.items() if cnt == max_count]

        if len(candidates) == 1:
            preds.append(candidates[0])
        else:
            #select the class with the minimum distance among the candidates
            best = min(candidates, key=lambda c: np.min(d_local[y_local == c]))
            preds.append(best)
    return np.array(preds, dtype=np.int64)



# METRICS 
def accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(y_true == y_pred))

def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, labels: List[int]) -> np.ndarray:
    L = {c: i for i, c in enumerate(labels)}
    cm = np.zeros((len(labels), len(labels)), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[L[t], L[p]] += 1
    return cm

def per_class_accuracy(y_true: np.ndarray, y_pred: np.ndarray, labels: List[int]) -> List[Tuple[int, float, int]]:
    out = []
    for c in labels:
        idx = np.where(y_true == c)[0]
        acc = accuracy(y_true[idx], y_pred[idx]) if len(idx) else float("nan")
        out.append((c, acc, len(idx)))
    return out

# MAIN
def main():
    if not os.path.exists(DATA_BATCH_1_PATH):
        raise FileNotFoundError(f"File not found: {DATA_BATCH_1_PATH}")
    print('                                         ')

    print("Loading CIFAR-10 data_batch_1 .")
    data, labels = load_cifar_batch(DATA_BATCH_1_PATH)
    print('                                         ')


    print("Building datasets...")
    X_train, y_train, X_test, y_test = build_dataset(
        data, labels, TARGET_CLASSES, N_TRAIN_PER_CLASS
    )
    print('                                         ')

    print(f"Train: {X_train.shape}, Test: {X_test.shape}")
    feat_dim = X_train.shape[1]
    print(f"Feature dim: {feat_dim}  | MODE={COLOR_MODE}  NORMALIZE={NORMALIZE}  k={K}  metric={METRIC}")
    print('                                         ')

    print("k-NN predictions...")
    y_pred = knn_predict(X_train, y_train, X_test, k=K, metric=METRIC)
    acc = accuracy(y_test, y_pred)
    print(f"\nOverall accuracy: {acc:.4f}")
    print('                                         ')

    # By classes
    print("\nPer-class accuracy:")
    print('                                         ')

    for c, a, n in per_class_accuracy(y_test, y_pred, TARGET_CLASSES):
        print(f"  class {c}: n={n:<4d} acc={a:.4f}")
    print('                                         ')

    # Confusion matrix
    print("\nConfusion matrix (rows=true, cols=pred):")
    cm = confusion_matrix(y_test, y_pred, TARGET_CLASSES)
    header = "      " + " ".join([f"{c:>6d}" for c in TARGET_CLASSES])
    print(header)

    for i, c in enumerate(TARGET_CLASSES):
        row = " ".join([f"{v:6d}" for v in cm[i]])
        print(f"{c:>6d} {row}")

if __name__ == "__main__":
    main()

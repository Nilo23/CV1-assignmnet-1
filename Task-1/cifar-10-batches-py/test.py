# -*- coding: utf-8 -*-
"""
Test script for CIFAR-10 appearance-based classifier.
Uses same histogram features and nearest neighbour method.
Evaluates performance on test_batch for different numbers of bins.
"""

import pickle
import numpy as np
from collections import Counter
import os

# PARAMETERS
DATA_BATCH_1_PATH = "/Users/babaiyldaeva/Desktop/CV1/Task-1/cifar-10-batches-py/data_batch_1"    # train
TEST_BATCH_PATH = "cifar-10-batches-py/test_batch"        # test
TARGET_CLASSES = [1, 4, 8]            # automobile, deer, ship
N_TRAIN_PER_CLASS = 30                  # as in the assignment
TEST_PER_CLASS = 10                     #as in the assignment

# ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ

def load_cifar_batch(path):
    with open(path, "rb") as f:
        batch = pickle.load(f, encoding="latin1")
    return batch["data"], batch["labels"]

def split_rgb(img_flat):
    r = img_flat[0:1024].reshape(32, 32)
    g = img_flat[1024:2048].reshape(32, 32)
    b = img_flat[2048:3072].reshape(32, 32)
    return r.astype(np.float32), g.astype(np.float32), b.astype(np.float32)

def to_gray(r, g, b):
    return (r + g + b) / 3.0

def hist_feature(gray, bins):
    h, _ = np.histogram(gray, bins=bins)
    h = h.astype(np.float32)
    s = np.sum(h)
    if s > 0:
        h /= s
    return h

def feature_vector(img_flat, bins):
    r, g, b = split_rgb(img_flat)
    gray = to_gray(r, g, b)
    return hist_feature(gray, bins)

def pairwise_dists(x, Y):
    return np.sqrt(np.sum((Y - x)**2, axis=1))

def knn_predict_1nn(X_train, y_train, X_test):
    preds = []
    for x in X_test:
        d = pairwise_dists(x, X_train)
        nn_idx = np.argmin(d)
        preds.append(y_train[nn_idx])
    return np.array(preds)

def accuracy(y_true, y_pred):
    return float(np.mean(y_true == y_pred))

# BUILDING TRAIN/TEST

def build_datasets(bins):
    # train
    train_data, train_labels = load_cifar_batch(DATA_BATCH_1_PATH)
    X_train, y_train = [], []
    for c in TARGET_CLASSES:
        idx = np.where(np.array(train_labels) == c)[0][:N_TRAIN_PER_CLASS]
        for i in idx:
            feat = feature_vector(train_data[i], bins)
            X_train.append(feat)
            y_train.append(c)
    X_train = np.vstack(X_train)
    y_train = np.array(y_train)

    # test
    test_data, test_labels = load_cifar_batch(TEST_BATCH_PATH)
    X_test, y_test = [], []
    for c in TARGET_CLASSES:
        idx = np.where(np.array(test_labels) == c)[0][:TEST_PER_CLASS]
        for i in idx:
            feat = feature_vector(test_data[i], bins)
            X_test.append(feat)
            y_test.append(c)
    X_test = np.vstack(X_test)
    y_test = np.array(y_test)

    return X_train, y_train, X_test, y_test

# MAIN FUNCTION

def main():
    bin_settings = [2, 10, 51, 255]
    results = []

    print("=== Testing on test_batch with different number of bins ===")
    for nbins in bin_settings:
        print(f"\nNumber of bins in the histogram = {nbins} ")
        bins = np.linspace(0, 256, nbins + 1)
        X_train, y_train, X_test, y_test = build_datasets(bins)
        y_pred = knn_predict_1nn(X_train, y_train, X_test)
        acc = accuracy(y_test, y_pred)
        results.append((nbins, acc))
        print(f"Accuracy: {acc:.4f}")

    print("\nSummary:")
    for nb, acc in results:
        print(f"Bins={nb:<4d}  →  Accuracy={acc:.4f}")

if __name__ == "__main__":
    main()

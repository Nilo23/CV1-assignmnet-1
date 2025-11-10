
import os
import pickle
import numpy as np

DATA_DIR = os.environ.get("CIFAR10_DIR", "./cifar-10-batches-py")

TARGET_LABELS = [1, 4, 8]

N_TRAIN_PER_CLASS = 30

# Number of test images per class from test_batch
N_TEST_PER_CLASS = 10

DEFAULT_BINS_EDGES = np.arange(0, 256 + 5, 5)



def load_batch(file_path):
    with open(file_path, "rb") as f:
        d = pickle.load(f, encoding="latin1")
    data = d["data"]  # shape (10000, 3072)
    labels = d["labels"]  # list of 10000 ints
    return data, np.array(labels, dtype=np.int32)


def split_rgb(raw_row):
    """raw_row: shape (3072,), first 1024 red, next 1024 green, last 1024 blue"""
    red = raw_row[:1024].reshape(32, 32)
    green = raw_row[1024:2048].reshape(32, 32)
    blue = raw_row[2048:].reshape(32, 32)
    return red, green, blue


def to_grayscale_avg(red, green, blue):
    """Grayscale by averaging: (R + G + B) / 3. Return float64 image in [0, 255]."""
    # convert to float to avoid uint8 overflow
    gray = (red.astype(np.float64) + green.astype(np.float64) + blue.astype(np.float64)) / 3.0
    return gray


def histogram_fixed_bins(gray_img, bin_edges):
    """Return normalized histogram over fixed bin_edges for a grayscale image."""
    h, _ = np.histogram(gray_img.ravel(), bins=bin_edges)
    # normalize to sum to 1 to form a distribution
    h = h.astype(np.float64)
    total = h.sum()
    if total > 0:
        h /= total
    return h


def build_set(data, labels, target_labels, per_class, bin_edges):
    """
    Extract the first `per_class` images for each class in target_labels.
    Return (features, y) where features are histograms and y are class labels.
    """
    feats = []
    ys = []
    # For each target class, iterate over dataset in order and pick first per_class samples
    for tl in target_labels:
        idxs = np.where(labels == tl)[0]
        if len(idxs) == 0:
            raise RuntimeError(f"No samples found for label {tl}. Did you load the correct split?")
        chosen = idxs[:per_class]
        for i in chosen:
            r, g, b = split_rgb(data[i, :])
            gray = to_grayscale_avg(r, g, b)
            h = histogram_fixed_bins(gray, bin_edges)
            feats.append(h)
            ys.append(tl)
    X = np.vstack(feats)  # shape (n_samples, n_bins)
    y = np.array(ys, dtype=np.int32)
    return X, y


def l2_distances(a, B):
    """
    Compute L2 distances from vector a to each row of B.
    a: shape (d,), B: shape (n, d) -> returns shape (n,)
    """
    # Efficient computation: ||a - b||^2 = ||a||^2 + ||b||^2 - 2 a·b
    a2 = np.dot(a, a)
    B2 = np.einsum("ij,ij->i", B, B)
    ab = B @ a
    d2 = np.maximum(a2 + B2 - 2.0 * ab, 0.0)
    return np.sqrt(d2)


def nearest_neighbor_predict(X_train, y_train, X_test):
    preds = []
    for i in range(X_test.shape[0]):
        dists = l2_distances(X_test[i], X_train)
        nn_idx = np.argmin(dists)
        preds.append(y_train[nn_idx])
    return np.array(preds, dtype=np.int32)


def accuracy(y_true, y_pred):
    return float((y_true == y_pred).sum()) / len(y_true)


def run_experiment(bin_edges):
    # Load training batch 1
    train_path = os.path.join(DATA_DIR, "data_batch_1")
    if not os.path.isfile(train_path):
        raise FileNotFoundError(
            f"Could not find '{train_path}'. Please download/extract CIFAR-10 (Python) and set DATA_DIR."
        )
    train_data, train_labels = load_batch(train_path)

    # Build training set (first 30 per class in labels 1,4,8)
    X_train, y_train = build_set(train_data, train_labels, TARGET_LABELS, N_TRAIN_PER_CLASS, bin_edges)

    # Load test batch
    test_path = os.path.join(DATA_DIR, "test_batch")
    if not os.path.isfile(test_path):
        raise FileNotFoundError(
            f"Could not find '{test_path}'. Please download/extract CIFAR-10 (Python) and set DATA_DIR."
        )
    test_data, test_labels = load_batch(test_path)

    # Build test set (first 10 per class in labels 1,4,8)
    X_test, y_test = build_set(test_data, test_labels, TARGET_LABELS, N_TEST_PER_CLASS, bin_edges)

    # Predict with NN
    y_pred = nearest_neighbor_predict(X_train, y_train, X_test)
    acc = accuracy(y_test, y_pred)
    return acc, (y_test, y_pred)


def main():
    print("=== Task 1: Nearest-Neighbor on CIFAR-10 grayscale histograms ===")
    print(f"DATA_DIR = {DATA_DIR}")
    print("Target labels: automobile(1), deer(4), ship(8)")
    print(f"Train per class: {N_TRAIN_PER_CLASS}, Test per class: {N_TEST_PER_CLASS}")

    # a) Baseline with 51 bins (width 5)
    acc51, _ = run_experiment(DEFAULT_BINS_EDGES)
    print(f"[51 bins] Accuracy = {acc51:.4f}")

    # b) Try with 2, 10, 255 bins by constructing fixed edges across [0,255]
    for nbins in [2, 10, 255]:
        # Create equal-width bins across [0, 255]; edges length = nbins+1
        # Add a small epsilon to include 255 in last bin: make the last edge 256.
        edges = np.linspace(0, 256, nbins + 1)
        acc, _ = run_experiment(edges)
        print(f"[{nbins} bins] Accuracy = {acc:.4f}")

  

if __name__ == "__main__":
    main()

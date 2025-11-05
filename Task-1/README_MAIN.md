# CIFAR-10 Appearance-Based k-NN (Fixed-Bin Histograms)

# Simple, self-contained baseline for CIFAR-10 using fixed-bin intensity histograms and a k-Nearest Neighbors classifier.
  - Classes: automobile (1), deer (4), ship (8)
  - Features: grayscale or RGB histograms with fixed binning (default: 51 bins per channel)
  - Options: histogram normalization, k > 1, L1 / L2 distances
This is a minimal reference implementation meant for learning and quick experiments—no deep nets, just classic vision features + k-NN.

# Requirements:
 1)Python 3.8+
 2)NumPy >=1.20

# Dataset:
 The script expects the CIFAR-10 python version (the classic cifar-10-batches-py folder).
 1)Download from the official site (or mirror): “CIFAR-10 binary/ Python version”.
 2)Extract; you should get a folder like:   
                cifar-10-batches-py/
                data_batch_1
                data_batch_2
                ...
                test_batch
                batches.meta
3)Update the path in the script:
    DATA_BATCH_1_PATH = "/absolute/path/to/cifar-10-batches-py/data_batch_1"
This project uses only data_batch_1 to keep things small and fast.

Quick start: python script.py
(Replace the filename if yours is different.)

All knobs live at the top of the file:
1) # Path:
    DATA_BATCH_1_PATH = "/path/to/cifar-10-batches-py/data_batch_1"
2) Classes & sampling:
    - TARGET_CLASSES = [1, 4, 8] # automobile, deer, ship
    - N_TRAIN_PER_CLASS = 30.   #images per class used for training
3) # Histogram settings
   NBINS = 51
   BINS = np.linspace(0, 256, NBINS + 1) #52 edges → 51 bins
   COLOR_MODE = "gray" # gray or rgb
   NORMALIZE = True   # histograms sum to 1

 4) # k-NN 
    K = 3   # neighbors (try 1, 3, 5, ...) 
    METRIC = "l2"  # "l2" or "l1"

# Common tweaks
 - Use RGB histograms: set COLOR_MODE = "rgb" (feature length becomes NBINS * 3).
 - Change number of bins: adjust NBINS (and BINS will follow).
 - More training data per class: raise N_TRAIN_PER_CLASS (bounded by how many of that class exist in data_batch_1).
 - Distance metric: try METRIC = "l1" for robustness to outliers in histogram counts.
 - k > 1 voting: ties are resolved by picking the class whose closest neighbor among the tied classes is nearest.

# What the code does:
 1) Load CIFAR-10 batch (pickle): reads flat 3×32×32 byte arrays and integer labels.
 2) Split/convert:
    - split_rgb → R/G/B planes
    - to_gray → average of channels (simple but effective for a baseline)
 3) Histogram features:
    - hist_1ch computes counts over fixed bin edges BINS
    - optional L1 normalization so features are comparable across images
 4) Dataset building:
    - For each target class: take first N_TRAIN_PER_CLASS as train, rest as test (from data_batch_1 only)   
 5) k-NN prediction:
    - Brute-force pairwise distances with L1 or L2
    - Majority vote; tie-break by nearest neighbor distance among tied classes

# Example output

Loading CIFAR-10 data_batch_1 .

Building datasets...
Train: (90, 51), Test: (141, 51)
Feature dim: 51  | MODE=gray  NORMALIZE=True  k=3  metric=l2

k-NN predictions...

Overall accuracy: 0.6851

Per-class accuracy:
  class 1: n=47   acc=0.7234
  class 4: n=47   acc=0.6596
  class 8: n=47   acc=0.6809

Confusion matrix (rows=true, cols=pred):
           1      4      8
     1    34     10      3
     4    11     31      5
     8     9      6     32
# #############################################

# Tips & notes
 - Label mapping: CIFAR-10 label IDs used here:
    1 = automobile, 4 = deer, 8 = ship
 - Normalization matters: with NORMALIZE=True, distances compare shapes of histograms rather than absolute counts.
 - RGB vs Gray: RGB often helps with color-distinct classes (e.g., ships/sea backgrounds) but triples feature size.
 - Determinism: Sampling uses the first images per class from data_batch_1. Shuffle if you want randomness.

 # Extending
 - Use multiple CIFAR batches for more data and better accuracy.
 - Try different color spaces (HSV, Lab) before histogramming.
 - Apply simple pre-processing (equalization, smoothing).
 - Swap the classifier (e.g., linear SVM / logistic regression on histograms).
 - Speed up k-NN with KD-trees/FAISS (overkill here but useful at scale).
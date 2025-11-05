# CIFAR-10 Appearance-Based Classifier (Histogram + 1-NN)

## Overview

This Python test script:
- builds **histogram features** from grayscale images (appearance-based),
- classifies using **1-Nearest Neighbour (1-NN)** with Euclidean distance,
- evaluates accuracy on the `test_batch` for different numbers of histogram bins.

Target classes: `automobile (1)`, `deer (4)`, `ship (8)`.

## Project Structure


> The script assumes `data_batch_1` and `test_batch` are located in the current directory.  
> Adjust the constants at the top of the script if your paths differ.

---

## Parameters (as in the assignment)

Defined at the top of the script:

```python
DATA_BATCH_1_PATH = "data_batch_1"  # training data
TEST_BATCH_PATH   = "test_batch"    # test data
TARGET_CLASSES    = [1, 4, 8]       # automobile, deer, ship
N_TRAIN_PER_CLASS = 30              # number of training samples per class
TEST_PER_CLASS    = 10              # number of test samples per class

- NBINS is tested in the range [2, 10, 51, 255].
- Histogram bins are generated using np.linspace(0, 256, nbins + 1).

Installation and Running
1) Dependencies
   python -m venv .venv
    source .venv/bin/activate      # Windows: .venv\Scripts\activate
    pip install numpy
2) CIFAR-10 Data
   - Download the CIFAR-10 Python version (files data_batch_*, test_batch).
   - Place data_batch_1 and test_batch in the expected directory.
   - Update the paths in the script if necessary
3) Run
   python classifier.py

Expected output:
 Testing on test_batch with different number of bins: 

    --- NBINS = 2 ---
    Accuracy: 0.XXXX

    --- NBINS = 10 ---
    Accuracy: 0.XXXX

    --- NBINS = 51 ---
    Accuracy: 0.XXXX

    --- NBINS = 255 ---
    Accuracy: 0.XXXX

  Summary:
    Bins=2     →  Accuracy=0.XXXX
    Bins=10    →  Accuracy=0.XXXX
    Bins=51    →  Accuracy=0.XXXX
    Bins=255   →  Accuracy=0.XXXX

Helper Functions:
- load_cifar_batch(path)  #Loads CIFAR batch, returns (data, labels)
- split_rgb(img_flat).    #Splits 3072-element CIFAR vector into 32×32 R, G, B channels
- to_gray(r, g, b)        #Converts RGB to grayscale by averaging
- hist_feature(gray, bins) # Builds normalized histogram of grayscale image
- feature_vector(img_flat, bins) # Full pipeline: RGB → gray → histogram
- pairwise_dists(x, Y).    #Computes L2 distances from x to each vector in Y
- knn_predict_1nn(X_train, y_train, X_test) #1-NN prediction
- 1-NN prediction. #Classification accuracy
- build_datasets(bins).  #Builds mini train/test sets using selected classes and features

Notes:
- Grayscale is computed as a simple channel mean (R + G + B) / 3, not weighted.
- The model uses only global intensity histogram features (no spatial info).
- This is a baseline method — performance varies with the number of bins.
- The dataset splitting selects the first N samples for each class (no shuffling).
    You can add a fixed random seed for reproducibility.

Possible Improvements:
 - Use weighted grayscale conversion: 0.299R + 0.587G + 0.114B
 - Try L1 or cosine distance instead of L2
 - Concatenate histograms from all color channels
 - Apply spatial pyramid (block histograms)
 - Add PCA or whitening before KNN
 - Use K-NN with k > 1 and majority voting

License:
MIT License © 2025


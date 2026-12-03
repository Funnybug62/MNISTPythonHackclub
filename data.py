"""
flatten the MNIST PNGs into plain np arrays
"""

import os
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "mnist_images")


def load_split(split, limit_per_class=None):
    """load a test or train split
    Returns:
        X: array of shape (N, 784), pixel values scaled to 0.0 - 1.0
        y: array of shape (N,), the correct digit (0-9) for each row
    """
    split_dir = os.path.join(DATA_DIR, split)
    images = []
    labels = []

    for digit in range(10):
        digit_dir = os.path.join(split_dir, str(digit))
        files = sorted(os.listdir(digit_dir))
        if limit_per_class is not None:
            files = files[:limit_per_class]

        for fname in files:
            path = os.path.join(digit_dir, fname)
            img = Image.open(path).convert("L") # "L" = 8-bit grayscale
            pixels = np.asarray(img, dtype=np.float32)  # shape (28, 28)
            images.append(pixels.reshape(784)) # flatten to a vector
            labels.append(digit)

    X = np.array(images, dtype=np.float32) / 255.0
    y = np.array(labels, dtype=np.int64)
    return X, y


def one_hot(y, num_classes=10):
    """
    Turn labels like [3, 0, 1] into rows like
    [[0,0,0,1,0,0,0,0,0,0], [1,0,...], [0,1,0,...]].
    """
    out = np.zeros((y.shape[0], num_classes), dtype=np.float32)
    out[np.arange(y.shape[0]), y] = 1.0
    return out


if __name__ == "__main__":
    X, y = load_split("train", limit_per_class=5)
    print("loaded", X.shape[0], "images, each with", X.shape[1], "pixels")
    print("labels of first 10:", y[:10])
    print("pixel range:", X.min(), "to", X.max())

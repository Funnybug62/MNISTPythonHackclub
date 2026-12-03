"""Train the network on MNIST, then save the weights.

Run:  python train.py

"Iterative" learning = loop over the data many times (epochs), and within each
epoch loop over small batches of images, doing forward -> backward -> update
on each batch. The network slowly gets better at guessing digits.
"""

import os
import numpy as np

import data
from model import Network, cross_entropy

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(HERE, "models")
WEIGHTS_PATH = os.path.join(MODELS_DIR, "mnist_weights.npz")

# --- settings (tweak these to experiment) ---
HIDDEN = 128         # neurons in the hidden layer
EPOCHS = 15          # how many full passes over the training set
BATCH_SIZE = 64      # images processed per update step
LEARNING_RATE = 0.1  # how big each weight nudge is (momentum lets this be small)
LR_DECAY = 0.95      # shrink the learning rate a little each epoch, for a
                     # gentler landing near the end of training


def accuracy(net, X, y):
    """Fraction of images the network labels correctly (0.0 - 1.0)."""
    preds = net.predict(X)
    return (preds == y).mean()


def main():
    print("Loading data...")
    X_train, y_train = data.load_split("train")
    X_test, y_test = data.load_split("test")
    y_train_oh = data.one_hot(y_train)
    print(f"  train: {X_train.shape[0]} images   test: {X_test.shape[0]} images")

    net = Network(hidden=HIDDEN)
    n = X_train.shape[0]
    rng = np.random.default_rng(0)

    lr = LEARNING_RATE
    for epoch in range(1, EPOCHS + 1):
        # Shuffle the order each epoch so batches differ.
        order = rng.permutation(n)

        # Walk through the training set one batch at a time.
        for start in range(0, n, BATCH_SIZE):
            idx = order[start:start + BATCH_SIZE]
            Xb, yb = X_train[idx], y_train_oh[idx]

            probs, cache = net.forward(Xb)        # 1. forward
            grads = net.backward(cache, yb)        # 2. + 3. loss & gradients
            net.step(grads, lr)                    # 4. update weights

        lr *= LR_DECAY                             # ease off the step size

        # Report progress once per epoch.
        probs, _ = net.forward(X_train)
        loss = cross_entropy(probs, y_train_oh)
        test_acc = accuracy(net, X_test, y_test)
        print(f"epoch {epoch:2d}  loss {loss:.3f}  test accuracy {test_acc*100:.2f}%")

    os.makedirs(MODELS_DIR, exist_ok=True)
    net.save(WEIGHTS_PATH)
    print(f"\nSaved weights to {WEIGHTS_PATH}")


if __name__ == "__main__":
    main()

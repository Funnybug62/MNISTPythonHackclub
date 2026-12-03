"""A tiny neural network for MNIST, written by hand -- no ML libraries.

The whole thing is one hidden layer:

    input (784)  -->  hidden layer (relu)  -->  output (10)  -->  softmax

"Learning" is just repeating these steps many times (iteratively):
    1. forward:  push an image through to get 10 scores (one per digit)
    2. loss:     measure how wrong the scores are
    3. backward: work out how each weight pushed the answer wrong (the gradient)
    4. update:   nudge every weight a little in the direction that reduces loss

All the math (relu, softmax, cross-entropy, gradients) is spelled out below.
"""

import numpy as np


def relu(x):
    """Keep positives, zero out negatives. This is the layer's non-linearity."""
    return np.maximum(0, x)


def softmax(scores):
    """Turn 10 raw scores per image into 10 probabilities that add up to 1.
    Subtract the max first so exp() doesn't overflow -- same result, safer.
    """
    shifted = scores - scores.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


class Network:
    def __init__(self, hidden=64, seed=0):
        """Create the weight matrices filled with small random numbers.

        W1/b1 map 784 pixels -> hidden neurons.
        W2/b2 map hidden neurons -> 10 output scores.
        """
        rng = np.random.default_rng(seed)
        # Small random starting weights (scaled so signals don't blow up).
        self.W1 = rng.normal(0, 0.1, size=(784, hidden)).astype(np.float32)
        self.b1 = np.zeros(hidden, dtype=np.float32)
        self.W2 = rng.normal(0, 0.1, size=(hidden, 10)).astype(np.float32)
        self.b2 = np.zeros(10, dtype=np.float32)

    def forward(self, X):
        """Push a batch of images through the network.
        Returns the probabilities AND the in-between values (the "cache"),
        which backprop needs to compute gradients.
        """
        z1 = X @ self.W1 + self.b1     # weighted sum into the hidden layer
        a1 = relu(z1)                  # hidden activations
        z2 = a1 @ self.W2 + self.b2    # weighted sum into the output layer
        probs = softmax(z2)            # 10 probabilities per image
        cache = (X, z1, a1, probs)
        return probs, cache

    def backward(self, cache, y_onehot):
        """Compute how much each weight should change (the gradients).
        This is the chain rule applied layer by layer, back to front.
        """
        X, z1, a1, probs = cache
        n = X.shape[0]

        # Gradient of (softmax + cross-entropy) is simply (probs - target).
        dz2 = (probs - y_onehot) / n
        dW2 = a1.T @ dz2
        db2 = dz2.sum(axis=0)

        # Propagate the error back into the hidden layer.
        da1 = dz2 @ self.W2.T
        dz1 = da1 * (z1 > 0)           # relu's slope is 1 where z1>0, else 0
        dW1 = X.T @ dz1
        db1 = dz1.sum(axis=0)

        return dW1, db1, dW2, db2

    def step(self, grads, lr):
        """Nudge every weight a little, opposite the gradient. lr = step size."""
        dW1, db1, dW2, db2 = grads
        self.W1 -= lr * dW1
        self.b1 -= lr * db1
        self.W2 -= lr * dW2
        self.b2 -= lr * db2

    def predict(self, X):
        """Return the single best digit (0-9) for each image."""
        probs, _ = self.forward(X)
        return probs.argmax(axis=1)

    def save(self, path):
        """Store the learned weights to a .npz file."""
        np.savez(path, W1=self.W1, b1=self.b1, W2=self.W2, b2=self.b2)

    def load(self, path):
        """Load weights saved earlier."""
        data = np.load(path)
        self.W1, self.b1, self.W2, self.b2 = data["W1"], data["b1"], data["W2"], data["b2"]
        return self


def cross_entropy(probs, y_onehot):
    """How wrong the predictions are: lower is better.
    Only the probability given to the CORRECT digit matters.
    """
    eps = 1e-9  # avoid log(0)
    correct = (y_onehot * np.log(probs + eps)).sum(axis=1)
    return -correct.mean()

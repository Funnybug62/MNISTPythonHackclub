"""
    Architecture: input (784)  -->  hidden layer (relu)  -->  output (10)  -->  softmax

"Learning" is just repeating these steps many times (iteratively):
    1. forward:  push an image through to get 10 scores (one per digit)
    2. loss:     measure how wrong the scores are
    3. backward: work out how each weight pushed the answer wrong (the gradient)
    4. update:   nudge every weight a little in the direction that reduces loss
"""

import numpy as np

def relu(x):
    return np.maximum(0, x)

def softmax(scores):
    """
    10 scores -> probability
    """
    shifted = scores - scores.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)

class Network:
    def __init__(self, hidden=128, momentum=0.9, seed=0):
        """Create the weight matrices filled with small random numbers.

        W1/b1 map 784 pixels -> hidden neurons.
        W2/b2 map hidden neurons -> 10 output scores.
        """
        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(0, np.sqrt(2 / 784), size=(784, hidden)).astype(np.float32)
        self.b1 = np.zeros(hidden, dtype=np.float32)
        self.W2 = rng.normal(0, np.sqrt(2 / hidden), size=(hidden, 10)).astype(np.float32)
        self.b2 = np.zeros(10, dtype=np.float32)

        # momentum: remember the last update per weight and keep a fraction of it. 
        self.momentum = momentum
        self.vW1 = np.zeros_like(self.W1)
        self.vb1 = np.zeros_like(self.b1)
        self.vW2 = np.zeros_like(self.W2)
        self.vb2 = np.zeros_like(self.b2)

    def forward(self, X):
        """
        Push a batch of images through the network.
        """
        z1 = X @ self.W1 + self.b1 # sum through the neurons
        a1 = relu(z1) # activation
        z2 = a1 @ self.W2 + self.b2 # weighted sum into the output layer
        probs = softmax(z2)            # 10 probabilities per image
        cache = (X, z1, a1, probs)
        return probs, cache

    def backward(self, cache, y_onehot):
        """
        compute how much each weight needs to change (via the chain rule if you're interested)
        """
        X, z1, a1, probs = cache
        n = X.shape[0]

        # dz2 is the error of each output and finds the gradient by doing the matmul w/ a1.T
        dz2 = (probs - y_onehot) / n # the error of the outputs
        dW2 = a1.T @ dz2 # error at each output x each neuron's contribution
        db2 = dz2.sum(axis=0)

        da1 = dz2 @ self.W2.T
        dz1 = da1 * (z1 > 0)  
        dW1 = X.T @ dz1
        db1 = dz1.sum(axis=0)

        return dW1, db1, dW2, db2

    def step(self, grads, lr):
        """
        nudge weights based on momentum, gradient descent
        """
        dW1, db1, dW2, db2 = grads
        m = self.momentum
        self.vW1 = m * self.vW1 + dW1
        self.vb1 = m * self.vb1 + db1
        self.vW2 = m * self.vW2 + dW2
        self.vb2 = m * self.vb2 + db2
        self.W1 -= lr * self.vW1
        self.b1 -= lr * self.vb1
        self.W2 -= lr * self.vW2
        self.b2 -= lr * self.vb2

    def predict(self, X):
        """get best digit"""
        probs, _ = self.forward(X)
        return probs.argmax(axis=1)

    def save(self, path):
        np.savez(path, W1=self.W1, b1=self.b1, W2=self.W2, b2=self.b2)

    def load(self, path):
        data = np.load(path)
        self.W1, self.b1, self.W2, self.b2 = data["W1"], data["b1"], data["W2"], data["b2"]
        return self

def cross_entropy(probs, y_onehot):
    """
    loss function
    """
    eps = 1e-9
    correct = (y_onehot * np.log(probs + eps)).sum(axis=1)
    return -correct.mean()

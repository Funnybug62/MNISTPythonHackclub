import os
import numpy as np

import data
from model import Network

HERE = os.path.dirname(os.path.abspath(__file__))
WEIGHTS_PATH = os.path.join(HERE, "models", "mnist_weights.npz")

def main():
    if not os.path.exists(WEIGHTS_PATH):
        print("No saved weights found. Run  python train.py  first.")
        return

    X_test, y_test = data.load_split("test")
    net = Network().load(WEIGHTS_PATH)

    preds = net.predict(X_test)
    acc = (preds == y_test).mean()
    print(f"Test accuracy: {acc*100:.2f}%  ({(preds == y_test).sum()}/{len(y_test)})")

    print("\nAccuracy per digit:")
    for digit in range(10):
        mask = y_test == digit
        d_acc = (preds[mask] == y_test[mask]).mean()
        print(f"  {digit}: {d_acc*100:5.2f}%")

    wrong = np.where(preds != y_test)[0]
    print(f"\n{len(wrong)} wrong total. First 10 mistakes (guess -> actual):")
    for i in wrong[:10]:
        print(f"  said {preds[i]}, was really {y_test[i]}")


if __name__ == "__main__":
    main()

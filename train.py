"""Training script for the baseline reproduction package."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np


def load_csv(path: Path):
    arr = np.loadtxt(path, delimiter=",", skiprows=1)
    return arr[:, :-1].astype(np.float64), arr[:, -1].astype(np.int64)


def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def fit_logreg(X, y, n_classes, epochs=200, lr=0.5, seed=0):
    rng = np.random.default_rng(seed)
    n, d = X.shape
    W = rng.normal(0, 0.01, size=(d, n_classes))
    b = np.zeros(n_classes)
    Y = np.eye(n_classes)[y]
    for _ in range(epochs):
        p = softmax(X @ W + b)
        W -= lr * (X.T @ (p - Y)) / n
        b -= lr * (p - Y).mean(axis=0)
    return W, b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="model.npz")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    X, y = load_csv(Path(args.data) / "train.csv")
    n_classes = int(y.max()) + 1
    W, b = fit_logreg(X, y, n_classes, seed=args.seed)
    np.savez(args.out, W=W, b=b, n_classes=n_classes)
    print(json.dumps({"trained_on": str(args.data), "n_train": int(len(y)),
                      "n_classes": n_classes, "model": args.out}))


if __name__ == "__main__":
    main()

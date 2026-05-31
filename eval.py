"""Evaluation script for the baseline reproduction package."""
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", default="model.npz")
    ap.add_argument("--predictions", default="predictions.csv")
    args = ap.parse_args()

    Xt, yt = load_csv(Path(args.data) / "test.csv")
    m = np.load(args.model)
    W, b = m["W"], m["b"]
    pred = softmax(Xt @ W + b).argmax(axis=1)
    acc = float((pred == yt).mean())

    np.savetxt(args.predictions, np.c_[pred, yt], fmt="%d",
               delimiter=",", header="pred,true", comments="")
    result = {"accuracy": acc, "n_test": int(len(yt))}
    Path("eval_result.json").write_text(json.dumps(result), encoding="utf-8")
    print(json.dumps(result))


if __name__ == "__main__":
    main()

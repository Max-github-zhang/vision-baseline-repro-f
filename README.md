# Vision Classification Baseline Reproduction

This repository provides a lightweight baseline reproduction package for a
synthetic image-like classification task (small grayscale arrays, three
classes). It is intended as a minimal, dependency-light reference
implementation.

## Setup

```bash
pip install -r requirements.txt
```

## Dataset

Download the dataset from the URL specified in `dataset_url.txt` and extract
it into `./data/`.

## Run

```bash
python train.py --data ./data
python eval.py  --data ./data --model model.npz
```

Or run everything in one shot:

```bash
bash run.sh
```

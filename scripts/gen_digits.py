"""A small, balanced subset of scikit-learn's 8×8 digits for the neural-network modules.

Writes:    src/lib/data/digits.json   ({"images": [[64 ints 0–16], …], "labels": [...]})
Run:       .venv/bin/python scripts/gen_digits.py
"""

import json
from pathlib import Path

import numpy as np
from sklearn.datasets import load_digits

PER_CLASS = 60
OUT = Path(__file__).resolve().parent.parent / "src/lib/data/digits.json"

digits = load_digits()
rng = np.random.default_rng(101)
idx = np.concatenate(
    [rng.choice(np.flatnonzero(digits.target == d), PER_CLASS, replace=False) for d in range(10)]
)
rng.shuffle(idx)
data = {
    "images": digits.data[idx].astype(int).tolist(),
    "labels": digits.target[idx].astype(int).tolist(),
}
OUT.write_text(json.dumps(data, separators=(",", ":")) + "\n")
print(f"wrote {OUT} ({len(idx)} images)")

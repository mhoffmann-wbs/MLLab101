"""A small, balanced subset of MNIST, shrunk to 14×14, for the digit modules.

MNIST: Yann LeCun, Corinna Cortes, Christopher J. C. Burges; CC BY-SA 3.0, so the subset carries the same
licence (credited in the CSV header and on the pages, src/lib/ui/MnistCredit.svelte).
Each 28×28 MNIST digit is shrunk by averaging 2×2 blocks, and its ink (0-255) is rounded to 0-16.

Writes:    src/lib/data/digits.json   ({"images": [[196 ints 0–16], …], "labels": [...]}, bundled with the app)
           static/data/digits14.csv   (label, then the 196 pixels, one digit per row; the Python snippets read it)
Run:       .venv/bin/python scripts/gen_digits.py   (the first run downloads MNIST from OpenML, ~15 MB)
"""

import json
from pathlib import Path

import numpy as np
from sklearn.datasets import fetch_openml

PER_CLASS = 60
ROOT = Path(__file__).resolve().parent.parent
OUT_JSON = ROOT / "src/lib/data/digits.json"
OUT_CSV = ROOT / "static/data/digits14.csv"

mnist = fetch_openml("mnist_784", version=1, as_frame=False, parser="liac-arff")
X28 = mnist.data[:60000].reshape(-1, 28, 28)  # MNIST's training part
y = mnist.target[:60000].astype(int)

rng = np.random.default_rng(101)
idx = np.concatenate([rng.choice(np.flatnonzero(y == d), PER_CLASS, replace=False) for d in range(10)])
rng.shuffle(idx)

X14 = X28[idx].reshape(-1, 14, 2, 14, 2).mean(axis=(2, 4))  # 2×2 blocks -> 14×14
images = np.rint(X14 / 255 * 16).astype(int).reshape(len(idx), -1)
labels = y[idx]

OUT_JSON.write_text(
    json.dumps({"images": images.tolist(), "labels": labels.tolist()}, separators=(",", ":")) + "\n"
)
OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
HEADER = (
    "A selection of 600 digits from the MNIST database (Yann LeCun, Corinna Cortes, Christopher J. C. Burges),\n"
    "shrunk to 14x14 pixels, ink 0-16. Licence: CC BY-SA 3.0 (https://creativecommons.org/licenses/by-sa/3.0/).\n"
    "Columns: label, then the 196 pixels row by row. Made by MLLab101's scripts/gen_digits.py."
)
np.savetxt(OUT_CSV, np.column_stack([labels, images]), fmt="%d", delimiter=",", header=HEADER)
print(f"wrote {OUT_JSON} and {OUT_CSV} ({len(idx)} images, 14×14)")

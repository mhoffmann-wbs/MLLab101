"""Reference values from PyTorch and Keras for the deep-learning chapter.

Run by hand (PyTorch and TensorFlow are in .venv only, not in CI):
    .venv/bin/pip install torch tensorflow
    .venv/bin/python scripts/gen_fixtures_torch.py
Writes src/lib/ml/__fixtures__/torch.json. Everything runs in float64.
"""

import json
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("KERAS_BACKEND", "tensorflow")

import keras  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

torch.set_default_dtype(torch.float64)
keras.backend.set_floatx("float64")

OUT = Path(__file__).resolve().parent.parent / "src/lib/ml/__fixtures__/torch.json"
fixtures: dict = {}

# --- Early stopping: Keras' callback fed a recorded validation curve --------------------------
dummy = keras.Sequential([keras.Input((1,)), keras.layers.Dense(1)])
stop_cases = []
for name, val, patience, min_delta in [
    ("dip-then-rise", [0.9, 0.7, 0.6, 0.62, 0.61, 0.64, 0.66, 0.7, 0.75], 3, 0.0),
    ("noisy-plateau", [1.0, 0.8, 0.79, 0.795, 0.789, 0.7895, 0.791, 0.792, 0.793, 0.80], 2, 0.0),
    ("min-delta", [1.0, 0.8, 0.79, 0.785, 0.782, 0.781, 0.78, 0.779], 2, 0.005),
    ("never-stops", [1.0, 0.9, 0.8, 0.85, 0.7, 0.75, 0.6], 3, 0.0),
    ("patience-zero", [1.0, 0.8, 0.85, 0.7], 0, 0.0),
]:
    cb = keras.callbacks.EarlyStopping(monitor="val_loss", patience=patience, min_delta=min_delta,
                                       restore_best_weights=True)
    cb.set_model(dummy)
    dummy.stop_training = False
    cb.on_train_begin()
    stop = None
    for epoch, v in enumerate(val):
        cb.on_epoch_end(epoch, {"val_loss": v})
        if dummy.stop_training:
            stop = epoch + 1  # epochs done
            break
    stop_cases.append({"name": name, "val": val, "patience": patience, "minDelta": min_delta,
                       "best": cb.best_epoch + 1, "stop": stop})
fixtures["earlyStopping"] = stop_cases

OUT.write_text(json.dumps(fixtures, indent=1) + "\n")
print("wrote", OUT)

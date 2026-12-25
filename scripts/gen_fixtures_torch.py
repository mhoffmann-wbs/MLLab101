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

# --- deep.ts: losses and gradients of layered nets, PyTorch autograd as the reference ----------
rng = np.random.default_rng(2026)


def dense_init(sizes):
    return [(np.round(rng.uniform(-0.8, 0.8, (i, o)), 3), np.round(rng.uniform(-0.3, 0.3, o), 3))
            for i, o in zip(sizes[:-1], sizes[1:])]


def to_linear(W, b):
    lin = torch.nn.Linear(*W.shape)
    with torch.no_grad():
        lin.weight.copy_(torch.tensor(W.T))
        lin.bias.copy_(torch.tensor(b))
    return lin


def grads_in_order(modules):
    """Gradients in deep.ts order: dense W (in x out, row by row) then b; batch norm gamma, beta; E."""
    out = []
    for m in modules:
        if isinstance(m, torch.nn.Linear):
            out += m.weight.grad.T.reshape(-1).tolist() + m.bias.grad.tolist()
        elif isinstance(m, torch.nn.BatchNorm1d):
            out += m.weight.grad.tolist() + m.bias.grad.tolist()
        elif isinstance(m, torch.nn.Embedding):
            out += m.weight.grad.reshape(-1).tolist()
    return out


def layers_json(init):
    return [{"W": W.tolist(), "b": b.tolist()} for W, b in init]


deep = {}

# dropout after both hidden ReLUs (fixed masks), softmax output, weight decay on the kernels
X = np.round(rng.normal(size=(6, 3)), 3)
y = np.array([0, 2, 1, 2, 0, 1])
init = dense_init([3, 5, 4, 3])
p, wd = 0.4, 0.01
masks = [(rng.uniform(size=(6, 5)) > p).astype(float), (rng.uniform(size=(6, 4)) > p).astype(float)]
lins = [to_linear(W, b) for W, b in init]
h = torch.tensor(X)
h = torch.relu(lins[0](h)) * torch.tensor(masks[0]) / (1 - p)
h = torch.relu(lins[1](h)) * torch.tensor(masks[1]) / (1 - p)
logits = lins[2](h)
loss = torch.nn.functional.cross_entropy(logits, torch.tensor(y))
loss = loss + 0.5 * wd * sum((lin.weight ** 2).sum() for lin in lins)
loss.backward()
deep["dropout"] = {"X": X.tolist(), "y": y.tolist(), "init": layers_json(init), "p": p, "weightDecay": wd,
                   "masks": [m.tolist() for m in masks], "loss": loss.item(), "grads": grads_in_order(lins)}

# batch norm between dense and ReLU in both hidden layers, one logit (BCE)
X = np.round(rng.normal(1.0, 2.0, size=(7, 3)), 3)
y = np.array([1, 0, 0, 1, 1, 0, 1], dtype=float)
init = dense_init([3, 4, 4, 1])
lins = [to_linear(W, b) for W, b in init]
bns = [torch.nn.BatchNorm1d(4), torch.nn.BatchNorm1d(4)]
with torch.no_grad():
    bns[0].weight.copy_(torch.tensor([1.2, 0.8, 1.0, 0.5]))
    bns[0].bias.copy_(torch.tensor([0.1, -0.2, 0.0, 0.3]))
model = torch.nn.Sequential(lins[0], bns[0], torch.nn.ReLU(), lins[1], bns[1], torch.nn.ReLU(), lins[2])
model.train()
logits = model(torch.tensor(X))
loss = torch.nn.functional.binary_cross_entropy_with_logits(logits[:, 0], torch.tensor(y))
loss.backward()
model.eval()
Xe = np.round(rng.normal(1.0, 2.0, size=(3, 3)), 3)
with torch.no_grad():
    eval_out = model(torch.tensor(Xe))[:, 0].tolist()
deep["batchnorm"] = {
    "X": X.tolist(), "y": y.tolist(), "init": layers_json(init),
    "gamma0": [1.2, 0.8, 1.0, 0.5], "beta0": [0.1, -0.2, 0.0, 0.3],
    "loss": loss.item(), "grads": grads_in_order(model),
    "runningMean": [bn.running_mean.tolist() for bn in bns], "runningVar": [bn.running_var.tolist() for bn in bns],
    "Xeval": Xe.tolist(), "evalLogits": eval_out,
}

# the same net trained with plain SGD: 3 epochs, batches of 3 in order (the last one has 1 row:
# batch norm needs at least 2, so use 8 rows -> batches 3, 3, 2)
X = np.round(rng.normal(1.0, 2.0, size=(8, 3)), 3)
y = np.array([1, 0, 0, 1, 1, 0, 1, 0], dtype=float)
init = dense_init([3, 4, 4, 1])
lins = [to_linear(W, b) for W, b in init]
bns = [torch.nn.BatchNorm1d(4), torch.nn.BatchNorm1d(4)]
model = torch.nn.Sequential(lins[0], bns[0], torch.nn.ReLU(), lins[1], bns[1], torch.nn.ReLU(), lins[2])
opt = torch.optim.SGD(model.parameters(), lr=0.2)
model.train()
for epoch in range(3):
    for s in range(0, 8, 3):
        opt.zero_grad()
        out = model(torch.tensor(X[s:s + 3]))
        torch.nn.functional.binary_cross_entropy_with_logits(out[:, 0], torch.tensor(y[s:s + 3])).backward()
        opt.step()
model.eval()
with torch.no_grad():
    eval_loss = torch.nn.functional.binary_cross_entropy_with_logits(model(torch.tensor(X))[:, 0],
                                                                     torch.tensor(y)).item()
params = []
for m in model:
    if isinstance(m, torch.nn.Linear):
        params += m.weight.detach().T.reshape(-1).tolist() + m.bias.detach().tolist()
    elif isinstance(m, torch.nn.BatchNorm1d):
        params += m.weight.detach().tolist() + m.bias.detach().tolist()
deep["batchnormSgd"] = {"X": X.tolist(), "y": y.tolist(), "init": layers_json(init), "learningRate": 0.2,
                        "batchSize": 3, "epochs": 3, "params": params, "evalLoss": eval_loss,
                        "runningMean": [bn.running_mean.tolist() for bn in bns],
                        "runningVar": [bn.running_var.tolist() for bn in bns]}

# embedding (5 categories, 2-D) -> dense tanh -> dense, mean squared error over two outputs
idx = np.array([0, 3, 3, 1, 4, 2])
Y = np.round(rng.normal(size=(6, 2)), 3)
E = np.round(rng.uniform(-1, 1, (5, 2)), 3)
init = dense_init([2, 3, 2])
emb = torch.nn.Embedding(5, 2)
with torch.no_grad():
    emb.weight.copy_(torch.tensor(E))
lins = [to_linear(W, b) for W, b in init]
out = lins[1](torch.tanh(lins[0](emb(torch.tensor(idx)))))
loss = torch.nn.functional.mse_loss(out, torch.tensor(Y))
loss.backward()
deep["embedding"] = {"idx": idx.tolist(), "Y": Y.tolist(), "E": E.tolist(), "init": layers_json(init),
                     "loss": loss.item(), "grads": grads_in_order([emb, *lins])}

fixtures["deep"] = deep

OUT.write_text(json.dumps(fixtures, indent=1) + "\n")
print("wrote", OUT)

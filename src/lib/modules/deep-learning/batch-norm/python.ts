import { tidalTrain, tidalVal } from '#lib/data/deep.ts';
import type { LabeledPoint } from '#lib/ml/types.ts';
import type { FrameworkCode } from '#lib/python/frameworks.ts';
import { BATCH_SIZE, EPOCHS, HIDDEN, HIDDEN_LAYERS, SIZES } from './setup.ts';

export interface Params {
	learningRate: number;
	/** The unit examined in You mode: hidden layer 1–6 and the unit's index. */
	layer: number;
	unit: number;
}

const num = (v: number) => String(Number(v.toPrecision(6)));

/** `[x1, x2, label]` rows, five to a line, as the exact numbers the app shows. */
function rows(name: string, points: LabeledPoint[]): string {
	const lines: string[] = [];
	for (let i = 0; i < points.length; i += 5)
		lines.push(
			'    ' +
				points
					.slice(i, i + 5)
					.map((p) => `[${p.x1}, ${p.x2}, ${p.label}],`)
					.join(' ')
		);
	return `${name} = np.array([\n${lines.join('\n')}\n])`;
}

const data = () => `# --- The data: the same spots as in the app: x1, x2, flooded (1) or dry (0) ---
${rows('train', tidalTrain)}
${rows('val', tidalVal)}
X_train, y_train = train[:, :2], train[:, 2:]  # 60 spots to learn from ...
X_val, y_val = val[:, :2], val[:, 2:]          # ... and 200 the net never trains on`;

const start = () => `# --- The random start: the app's generator (mulberry32) and Glorot weights ---
# For sigmoid units the Glorot bound is sqrt(2 / (fan_in + fan_out)) (scikit-learn's rule), not sqrt(6 / ...).
def mulberry32(seed):
    state = seed & 0xFFFFFFFF
    def imul(a, b):
        return (a * b) & 0xFFFFFFFF
    def next_float():
        nonlocal state
        state = (state + 0x6D2B79F5) & 0xFFFFFFFF
        t = state
        t = imul(t ^ (t >> 15), t | 1)
        t ^= (t + imul(t ^ (t >> 7), t | 61)) & 0xFFFFFFFF
        return ((t ^ (t >> 14)) & 0xFFFFFFFF) / 4294967296
    return next_float

def glorot(sizes, next_float):
    params = []  # W1, b1, W2, b2, ... (W is fan_in x fan_out)
    for fan_in, fan_out in zip(sizes[:-1], sizes[1:]):
        bound = np.sqrt(2 / (fan_in + fan_out))
        draw = lambda: (2 * next_float() - 1) * bound
        params.append(np.array([[draw() for _ in range(fan_out)] for _ in range(fan_in)]))
        params.append(np.array([draw() for _ in range(fan_out)]))
    return params

SIZES = ${JSON.stringify(SIZES)}  # six hidden sigmoid layers of ${HIDDEN} units
start = glorot(SIZES, mulberry32(3))`;

const settings = (p: Params) => `LEARNING_RATE = ${num(p.learningRate)}  # plain SGD, no momentum
BATCH_SIZE = ${BATCH_SIZE}  # ${60 / BATCH_SIZE} updates per epoch, batches in a fixed order
EPOCHS = ${EPOCHS}
LAYER, UNIT = ${p.layer}, ${p.unit}  # the unit you normalise by hand in You mode (hidden layer 1-${HIDDEN_LAYERS})`;

const plot = (lossName: string) => `
plt.plot(curves[False]["train"], "--", color="gray", label="train, no batch norm")
plt.plot(curves[False]["val"], color="gray", label="validation, no batch norm")
plt.plot(curves[True]["train"], "--", color="tab:orange", label="train, batch norm")
plt.plot(curves[True]["val"], color="tab:orange", label="validation, batch norm")
plt.ylim(0.3, 0.8)
plt.xlabel("epoch")
plt.ylabel("${lossName}")
plt.legend()
plt.show()
`;

function numpy(p: Params): string {
	return `import copy
import numpy as np
import matplotlib.pyplot as plt

${data()}

${start()}

${settings(p)}
EPS, MOMENTUM = 1e-5, 0.1  # batch norm: the constant under the root and the running-average weight

# --- The network, from scratch: Dense -> (BatchNorm) -> Sigmoid, six times, then a Dense output ---
def make_net(use_bn):
    units = SIZES[1:-1]
    return {
        "bn": use_bn,
        "W": [w.copy() for w in start[0::2]],
        "b": [b.copy() for b in start[1::2]],
        "gamma": [np.ones(u) for u in units],  # the scale and shift the net may choose: start = no change
        "beta": [np.zeros(u) for u in units],
        "run_mean": [np.zeros(u) for u in units],
        "run_var": [np.ones(u) for u in units],
    }

def forward(net, X, train):
    # train=True: batch statistics (and the running averages are updated); False: running averages
    h, cache, pre = X, [], []
    for k in range(len(net["W"])):
        z = h @ net["W"][k] + net["b"][k]
        if k == len(net["W"]) - 1:
            cache.append((h, None, None, None))
            return z, cache, pre  # logits
        pre.append(z)
        if net["bn"]:
            if train:
                mean, var = z.mean(axis=0), z.var(axis=0)  # biased variance: divide by n
                n = len(z)
                net["run_mean"][k] = (1 - MOMENTUM) * net["run_mean"][k] + MOMENTUM * mean
                net["run_var"][k] = (1 - MOMENTUM) * net["run_var"][k] + MOMENTUM * var * n / (n - 1)  # unbiased
            else:
                mean, var = net["run_mean"][k], net["run_var"][k]
            inv_std = 1 / np.sqrt(var + EPS)
            xhat = (z - mean) * inv_std
            y = net["gamma"][k] * xhat + net["beta"][k]
        else:
            xhat, inv_std, y = None, None, z
        a = 1 / (1 + np.exp(-y))
        cache.append((h, xhat, inv_std, a))
        h = a

def bce(z, y):  # binary cross-entropy on logits, the mean over rows
    return np.mean(np.maximum(z, 0) - z * y + np.log1p(np.exp(-np.abs(z))))

def gradients(net, X, y):
    z, cache, _ = forward(net, X, train=True)
    n = len(X)
    delta = (1 / (1 + np.exp(-z)) - y) / n  # d loss / d logits
    g = {"W": [None] * len(net["W"]), "b": [None] * len(net["W"]),
         "gamma": [None] * len(net["gamma"]), "beta": [None] * len(net["gamma"])}
    for k in reversed(range(len(net["W"]))):
        h = cache[k][0]
        g["W"][k], g["b"][k] = h.T @ delta, delta.sum(axis=0)
        if k == 0:
            break
        _, xhat, inv_std, a = cache[k - 1]
        dy = (delta @ net["W"][k].T) * a * (1 - a)  # back through the weights and the sigmoid
        if net["bn"]:
            g["gamma"][k - 1], g["beta"][k - 1] = (dy * xhat).sum(axis=0), dy.sum(axis=0)
            dxhat = dy * net["gamma"][k - 1]
            # back through the standardisation: every row of the batch touches the batch mean and spread
            dy = inv_std / n * (n * dxhat - dxhat.sum(axis=0) - xhat * (dxhat * xhat).sum(axis=0))
        delta = dy
    return g

def train(use_bn):
    net = make_net(use_bn)
    curves = {"train": [bce(forward(net, X_train, False)[0], y_train)],
              "val": [bce(forward(net, X_val, False)[0], y_val)]}
    for epoch in range(EPOCHS):
        for s in range(0, len(X_train), BATCH_SIZE):
            g = gradients(net, X_train[s : s + BATCH_SIZE], y_train[s : s + BATCH_SIZE])
            for name in ("W", "b", "gamma", "beta"):
                for param, grad in zip(net[name], g[name]):
                    if grad is not None:
                        param -= LEARNING_RATE * grad  # plain SGD
        # the curves are measured in evaluation mode: running averages, not the batch's
        curves["train"].append(bce(forward(net, X_train, False)[0], y_train))
        curves["val"].append(bce(forward(net, X_val, False)[0], y_val))
    return net, curves

# --- Why: at the start, on the first batch, how big are the gradients of each layer? ---
Xb, yb = X_train[:BATCH_SIZE], y_train[:BATCH_SIZE]
for use_bn in (False, True):
    sizes = [np.mean(np.abs(w)) for w in gradients(make_net(use_bn), Xb, yb)["W"]]
    print(("with" if use_bn else "no  ") + " batch norm, mean |dL/dW| per dense layer:",
          " ".join(f"{s:.1e}" for s in sizes))

# --- Normalising one unit by hand (a copy of the net without batch norm, at its start) ---
z = forward(make_net(False), Xb, train=True)[2][LAYER - 1][:, UNIT]  # the 20 pre-activations
mean, var = z.mean(), z.var()  # batch mean and (biased) variance
xhat = (z - mean) / np.sqrt(var + EPS)
print(f"layer {LAYER} unit {UNIT}: z spans {z.min():.4f} .. {z.max():.4f}, mean {mean:.4f}, std {np.sqrt(var):.4f}")
print(f"sqrt(var + eps) = {np.sqrt(var + EPS):.4f}: eps matters when the spread is this small")
print("x_hat = (z - mean) / sqrt(var + eps):", np.round(xhat, 2))
print(f"x_hat has mean {xhat.mean():.3f} and std {xhat.std():.3f} (a little below 1 because of eps)")

# --- Train both nets ---
curves, nets = {}, {}
for use_bn in (False, True):
    nets[use_bn], curves[use_bn] = train(use_bn)
    print(("with" if use_bn else "no  ") + f" batch norm: train loss {curves[use_bn]['train'][-1]:.3f}, "
          f"val loss {curves[use_bn]['val'][-1]:.3f}")
bn = nets[True]
print(f"running statistics of the unit after training: mean {bn['run_mean'][LAYER - 1][UNIT]:.4f}, "
      f"variance {bn['run_var'][LAYER - 1][UNIT]:.4f}")
${plot('log loss')}`;
}

function pytorch(p: Params): string {
	return `import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

torch.set_default_dtype(torch.float64)  # the app computes in float64

${data()}

${start()}

${settings(p)}

# nn.BatchNorm1d does what the app does: batch mean and biased variance in training mode,
# running averages (momentum 0.1, unbiased variance) in evaluation mode, eps = 1e-5.
# So the numbers should match the app and the NumPy snippet closely.
def build(use_bn):
    layers = []
    for fan_in, fan_out in zip(SIZES[:-2], SIZES[1:-1]):
        layers.append(nn.Linear(fan_in, fan_out))
        if use_bn:
            layers.append(nn.BatchNorm1d(fan_out, eps=1e-5, momentum=0.1))
        layers.append(nn.Sigmoid())
    layers.append(nn.Linear(SIZES[-2], SIZES[-1]))
    model = nn.Sequential(*layers)
    linears = [layer for layer in model if isinstance(layer, nn.Linear)]
    with torch.no_grad():
        for layer, W, b in zip(linears, start[0::2], start[1::2]):
            layer.weight.copy_(torch.tensor(W.T))  # PyTorch stores weights as out x in
            layer.bias.copy_(torch.tensor(b))
    return model, linears

loss_fn = nn.BCEWithLogitsLoss()  # applies the sigmoid itself
X_train, y_train, X_val, y_val = map(torch.tensor, (X_train, y_train, X_val, y_val))

def evaluate(model, X, y):
    model.eval()  # evaluation mode: batch norm uses its running averages
    with torch.no_grad():
        return loss_fn(model(X), y).item()

# --- Why: at the start, on the first batch, how big are the gradients of each layer? ---
for use_bn in (False, True):
    model, linears = build(use_bn)
    model.train()
    loss_fn(model(X_train[:BATCH_SIZE]), y_train[:BATCH_SIZE]).backward()
    print(("with" if use_bn else "no  ") + " batch norm, mean |dL/dW| per dense layer:",
          " ".join(f"{layer.weight.grad.abs().mean().item():.1e}" for layer in linears))

# --- Normalising one unit by hand ---
model, _ = build(False)
model.train()
with torch.no_grad():
    z = model[: 2 * (LAYER - 1) + 1](X_train[:BATCH_SIZE])[:, UNIT]  # the 20 pre-activations
mean, var = z.mean(), z.var(unbiased=False)  # batch mean and biased variance
xhat = (z - mean) / torch.sqrt(var + 1e-5)
print(f"layer {LAYER} unit {UNIT}: z spans {z.min():.4f} .. {z.max():.4f}, mean {mean:.4f}, std {var.sqrt():.4f}, sqrt(var + eps) {(var + 1e-5).sqrt():.4f}")
print("x_hat:", np.round(xhat.numpy(), 2))

# --- Train both nets ---
curves = {}
for use_bn in (False, True):
    model, _ = build(use_bn)
    optimizer = torch.optim.SGD(model.parameters(), lr=LEARNING_RATE)
    curves[use_bn] = {"train": [evaluate(model, X_train, y_train)], "val": [evaluate(model, X_val, y_val)]}
    for epoch in range(EPOCHS):
        model.train()  # training mode: batch statistics
        for s in range(0, len(X_train), BATCH_SIZE):
            optimizer.zero_grad()
            loss_fn(model(X_train[s : s + BATCH_SIZE]), y_train[s : s + BATCH_SIZE]).backward()
            optimizer.step()
        curves[use_bn]["train"].append(evaluate(model, X_train, y_train))
        curves[use_bn]["val"].append(evaluate(model, X_val, y_val))
    print(("with" if use_bn else "no  ") + f" batch norm: train loss {curves[use_bn]['train'][-1]:.3f}, "
          f"val loss {curves[use_bn]['val'][-1]:.3f}")
    if use_bn:
        bn = model[3 * (LAYER - 1) + 1]
        print(f"running statistics of the unit: mean {bn.running_mean[UNIT]:.4f}, variance {bn.running_var[UNIT]:.4f}")
${plot('log loss')}`;
}

function keras(p: Params): string {
	return `import numpy as np
import keras
import matplotlib.pyplot as plt

keras.backend.set_floatx("float64")  # the app computes in float64

${data()}

${start()}

${settings(p)}

# Keras' BatchNormalization(momentum=0.9) keeps 0.9 of the OLD running value: that is PyTorch's momentum 0.1.
# Keras also updates the moving variance with the biased batch variance (no n / (n - 1)), so the
# evaluation-mode curves differ slightly from the app's; the training-mode maths is the same.
def build(use_bn):
    layers = [keras.Input(shape=(2,))]
    for fan_out in SIZES[1:-1]:
        layers.append(keras.layers.Dense(fan_out))
        if use_bn:
            layers.append(keras.layers.BatchNormalization(momentum=0.9, epsilon=1e-5))
        layers.append(keras.layers.Activation("sigmoid"))
    layers.append(keras.layers.Dense(1))  # logits
    model = keras.Sequential(layers)
    dense = [layer for layer in model.layers if isinstance(layer, keras.layers.Dense)]
    for layer, W, b in zip(dense, start[0::2], start[1::2]):
        layer.set_weights([W, b])  # Keras kernels are fan_in x fan_out, like ours
    model.compile(optimizer=keras.optimizers.SGD(learning_rate=LEARNING_RATE),
                  loss=keras.losses.BinaryCrossentropy(from_logits=True))
    return model

def bce(z, y):  # evaluation-mode loss on logits
    return float(np.mean(np.maximum(z, 0) - z * y + np.log1p(np.exp(-np.abs(z)))))

class Curves(keras.callbacks.Callback):
    # Keras' own logs are running means over the training-mode batches; to compare with the app,
    # measure both curves after each epoch in evaluation mode
    def __init__(self):
        super().__init__()
        self.train, self.val = [], []
    def measure(self):
        self.train.append(bce(self.model(X_train, training=False).numpy(), y_train))
        self.val.append(bce(self.model(X_val, training=False).numpy(), y_val))
    def on_train_begin(self, logs=None):
        self.measure()
    def on_epoch_end(self, epoch, logs=None):
        self.measure()

# --- Normalising one unit by hand (the net without batch norm, at its start) ---
plain = build(False)
upto = keras.Sequential(plain.layers[: 2 * (LAYER - 1) + 1])  # up to the Dense layer of hidden layer LAYER
z = upto(X_train[:BATCH_SIZE]).numpy()[:, UNIT]
mean, var = z.mean(), z.var()  # batch mean and biased variance
xhat = (z - mean) / np.sqrt(var + 1e-5)
print(f"layer {LAYER} unit {UNIT}: z spans {z.min():.4f} .. {z.max():.4f}, mean {mean:.4f}, std {np.sqrt(var):.4f}, sqrt(var + eps) {np.sqrt(var + 1e-5):.4f}")
print("x_hat:", np.round(xhat, 2))

# --- Train both nets ---
curves = {}
for use_bn in (False, True):
    model = build(use_bn)
    c = Curves()
    model.fit(X_train, y_train, batch_size=BATCH_SIZE, epochs=EPOCHS, shuffle=False, callbacks=[c], verbose=0)
    curves[use_bn] = {"train": c.train, "val": c.val}
    print(("with" if use_bn else "no  ") + f" batch norm: train loss {c.train[-1]:.3f}, val loss {c.val[-1]:.3f}")
${plot('log loss')}`;
}

export const python = (p: Params): FrameworkCode => ({
	numpy: numpy(p),
	pytorch: pytorch(p),
	keras: keras(p)
});

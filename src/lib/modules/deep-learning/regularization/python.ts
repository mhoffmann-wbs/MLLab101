import { tidalTrain, tidalVal } from '#lib/data/deep.ts';
import type { LabeledPoint } from '#lib/ml/types.ts';
import type { FrameworkCode } from '#lib/python/frameworks.ts';
import { BATCH_SIZE, EPOCHS, HIDDEN, LEARNING_RATE } from './setup.ts';

export interface Params {
	weightDecay: number;
	dropout: number;
}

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
        bound = np.sqrt(6 / (fan_in + fan_out))
        draw = lambda: (2 * next_float() - 1) * bound
        params.append(np.array([[draw() for _ in range(fan_out)] for _ in range(fan_in)]))
        params.append(np.array([draw() for _ in range(fan_out)]))
    return params

start = glorot([2, ${HIDDEN}, ${HIDDEN}, 1], mulberry32(3))`;

const settings = (
	p: Params
) => `WEIGHT_DECAY = ${p.weightDecay}  # lambda: the penalty is 0.5 * lambda * (sum of all squared weights)
DROPOUT = ${p.dropout}  # p: the chance that a hidden unit is switched off in a training step
LEARNING_RATE = ${LEARNING_RATE}
BATCH_SIZE = ${BATCH_SIZE}  # ${60 / BATCH_SIZE} updates per epoch, batches in a fixed order
EPOCHS = ${EPOCHS}  # no early stopping: every run trains for all of them`;

function numpy(p: Params): string {
	return `import numpy as np
import matplotlib.pyplot as plt

${data()}

${start()}

${settings(p)}

# --- The dropout masks: a second mulberry32 stream (seed 5), drawn for every batch ---
masks_rng = mulberry32(5)

def draw_masks(n_rows):
    # hidden layer 1 first, then layer 2; row by row, unit by unit; 0 = switched off
    if DROPOUT == 0:
        return None
    return [np.array([[0.0 if masks_rng() < DROPOUT else 1.0 for _ in range(${HIDDEN})]
                      for _ in range(n_rows)]) for _ in range(2)]

# --- The network, from scratch: 2 -> ${HIDDEN} -> ${HIDDEN} -> 1, ReLU, dropout after each hidden layer ---
def forward(params, X, masks=None):
    # masks=None is evaluation mode: the full net, nothing switched off
    cache = []  # per dense layer: its input, the ReLU output and the dropout scale
    h = X
    for k in range(0, len(params), 2):
        z = h @ params[k] + params[k + 1]
        if k == len(params) - 2:
            cache.append((h, None, None))
            return z, cache  # logits
        relu = np.maximum(z, 0)
        # inverted dropout: keep a unit with probability 1 - p and scale it by 1 / (1 - p)
        scale = 1.0 if masks is None else masks[k // 2] / (1 - DROPOUT)
        cache.append((h, relu, scale))
        h = relu * scale

def bce(z, y):  # binary cross-entropy on logits, the mean over rows (no penalty)
    return np.mean(np.maximum(z, 0) - z * y + np.log1p(np.exp(-np.abs(z))))

def accuracy(z, y):
    return np.mean((z > 0) == y)

def weight_sq(params):  # sum of the squared kernels (biases are not penalised)
    return sum(np.sum(w**2) for w in params[0::2])

def gradients(params, X, y, masks):
    z, cache = forward(params, X, masks)
    delta = (1 / (1 + np.exp(-z)) - y) / len(X)  # d loss / d logits
    grads = []
    for k in reversed(range(0, len(params), 2)):
        h, relu, scale = cache[k // 2]
        # weight decay: the penalty 0.5 * lambda * W**2 adds lambda * W to the gradient
        grads = [h.T @ delta + WEIGHT_DECAY * params[k], delta.sum(axis=0)] + grads
        if k > 0:  # hand delta down through the weights, the dropout scale and the ReLU
            delta = (delta @ params[k].T) * (cache[k // 2 - 1][2]) * (cache[k // 2 - 1][1] > 0)
    return grads

# --- Adam, as scikit-learn writes it (t counts updates, over all epochs) ---
def adam_update(params, grads, m, v, t, lr, b1=0.9, b2=0.999, eps=1e-8):
    lr_t = lr * np.sqrt(1 - b2**t) / (1 - b1**t)
    for k, g in enumerate(grads):
        m[k] = b1 * m[k] + (1 - b1) * g
        v[k] = b2 * v[k] + (1 - b2) * g * g
        params[k] -= lr_t * m[k] / (np.sqrt(v[k]) + eps)

# --- Train for all 300 epochs; the curves are measured in evaluation mode, without the penalty ---
params = [w.copy() for w in start]
m = [np.zeros_like(w) for w in params]
v = [np.zeros_like(w) for w in params]
train_loss = [bce(forward(params, X_train)[0], y_train)]
val_loss = [bce(forward(params, X_val)[0], y_val)]
t = 0
for epoch in range(EPOCHS):
    for s in range(0, len(X_train), BATCH_SIZE):
        t += 1
        Xb, yb = X_train[s : s + BATCH_SIZE], y_train[s : s + BATCH_SIZE]
        grads = gradients(params, Xb, yb, draw_masks(len(Xb)))
        adam_update(params, grads, m, v, t, LEARNING_RATE)
    train_loss.append(bce(forward(params, X_train)[0], y_train))
    val_loss.append(bce(forward(params, X_val)[0], y_val))

best = int(np.argmin(val_loss))
print(f"weight decay {WEIGHT_DECAY}, dropout {DROPOUT}, after {EPOCHS} epochs:")
print(f"train loss {train_loss[-1]:.3f}, val loss {val_loss[-1]:.3f}, "
      f"val accuracy {accuracy(forward(params, X_val)[0], y_val):.3f}")
print(f"lowest val loss {val_loss[best]:.3f} at epoch {best}")
print(f"sum of squared weights: {weight_sq(params):.2f}")

plt.plot(train_loss, "--", label="training loss")
plt.plot(val_loss, label="validation loss")
plt.scatter([best], [val_loss[best]], zorder=3, label="lowest validation loss")
plt.ylim(0, 1.5)
plt.xlabel("epoch")
plt.ylabel("log loss")
plt.legend()
plt.show()
`;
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

# --- The network: 2 -> ${HIDDEN} -> ${HIDDEN} -> 1, dropout after each hidden ReLU ---
# PyTorch draws its own dropout masks, so the numbers differ in detail from the app
# (the picture is the same). nn.Dropout scales the kept units by 1 / (1 - p) in training
# and does nothing after model.eval().
model = nn.Sequential(
    nn.Linear(2, ${HIDDEN}), nn.ReLU(), nn.Dropout(DROPOUT),
    nn.Linear(${HIDDEN}, ${HIDDEN}), nn.ReLU(), nn.Dropout(DROPOUT),
    nn.Linear(${HIDDEN}, 1),
)
linears = [layer for layer in model if isinstance(layer, nn.Linear)]
with torch.no_grad():
    for layer, W, b in zip(linears, start[0::2], start[1::2]):
        layer.weight.copy_(torch.tensor(W.T))  # PyTorch stores weights as out x in
        layer.bias.copy_(torch.tensor(b))

loss_fn = nn.BCEWithLogitsLoss()  # applies the sigmoid itself
optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, eps=1e-8)
X_train, y_train, X_val, y_val = map(torch.tensor, (X_train, y_train, X_val, y_val))

def penalty():
    # 0.5 * lambda * sum of the squared weights, written into the loss by hand. Adam's own
    # weight_decay argument is not the same: it also decays the biases, and it adds
    # lambda * W to the gradient inside Adam, which equals our penalty only for the kernels.
    return 0.5 * WEIGHT_DECAY * sum((layer.weight**2).sum() for layer in linears)

def evaluate(X, y):
    model.eval()  # evaluation mode: dropout is off
    with torch.no_grad():
        logits = model(X)
        return loss_fn(logits, y).item(), ((logits > 0) == y).double().mean().item()

train_loss, val_loss = [evaluate(X_train, y_train)[0]], [evaluate(X_val, y_val)[0]]
for epoch in range(EPOCHS):
    model.train()  # training mode: dropout switches units off
    for s in range(0, len(X_train), BATCH_SIZE):
        optimizer.zero_grad()
        loss = loss_fn(model(X_train[s : s + BATCH_SIZE]), y_train[s : s + BATCH_SIZE]) + penalty()
        loss.backward()
        optimizer.step()
    train_loss.append(evaluate(X_train, y_train)[0])
    val_loss.append(evaluate(X_val, y_val)[0])

best = int(np.argmin(val_loss))
print(f"weight decay {WEIGHT_DECAY}, dropout {DROPOUT}, after {EPOCHS} epochs:")
print(f"train loss {train_loss[-1]:.3f}, val loss {val_loss[-1]:.3f}, "
      f"val accuracy {evaluate(X_val, y_val)[1]:.3f}")
print(f"lowest val loss {val_loss[best]:.3f} at epoch {best}")
print(f"sum of squared weights: {sum((layer.weight**2).sum().item() for layer in linears):.2f}")

plt.plot(train_loss, "--", label="training loss")
plt.plot(val_loss, label="validation loss")
plt.scatter([best], [val_loss[best]], zorder=3, label="lowest validation loss")
plt.ylim(0, 1.5)
plt.xlabel("epoch")
plt.ylabel("log loss")
plt.legend()
plt.show()
`;
}

function keras(p: Params): string {
	return `import numpy as np
import keras
import matplotlib.pyplot as plt

keras.backend.set_floatx("float64")  # the app computes in float64

${data()}

${start()}

${settings(p)}

# Keras' L2(l) adds l * (sum of the squared weights), so l = lambda / 2 gives 0.5 * lambda * sum.
# Keras draws its own dropout masks, so the numbers differ in detail from the app.
reg = keras.regularizers.L2(WEIGHT_DECAY / 2)
model = keras.Sequential([
    keras.Input(shape=(2,)),
    keras.layers.Dense(${HIDDEN}, activation="relu", kernel_regularizer=reg),
    keras.layers.Dropout(DROPOUT),
    keras.layers.Dense(${HIDDEN}, activation="relu", kernel_regularizer=reg),
    keras.layers.Dropout(DROPOUT),
    keras.layers.Dense(1, kernel_regularizer=reg),  # logits
])
model.set_weights(start)  # the app's start weights (Keras kernels are in x out, like ours)
model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE, epsilon=1e-8),
    loss=keras.losses.BinaryCrossentropy(from_logits=True),
)

def bce(z, y):  # evaluation-mode loss on logits, without the penalty
    return float(np.mean(np.maximum(z, 0) - z * y + np.log1p(np.exp(-np.abs(z)))))

class Curves(keras.callbacks.Callback):
    # Keras' own logs are running means over the training-mode batches (dropout on, penalty included);
    # to compare with the app, measure both curves after each epoch with dropout off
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

curves = Curves()
model.fit(X_train, y_train, batch_size=BATCH_SIZE, epochs=EPOCHS, shuffle=False,
          callbacks=[curves], verbose=0)

train_loss, val_loss = curves.train, curves.val
logits = model(X_val, training=False).numpy()
best = int(np.argmin(val_loss))
print(f"weight decay {WEIGHT_DECAY}, dropout {DROPOUT}, after {EPOCHS} epochs:")
print(f"train loss {train_loss[-1]:.3f}, val loss {val_loss[-1]:.3f}, "
      f"val accuracy {np.mean((logits > 0) == y_val):.3f}")
print(f"lowest val loss {val_loss[best]:.3f} at epoch {best}")
print(f"sum of squared weights: {sum(float(np.sum(w**2)) for w in model.get_weights()[0::2]):.2f}")

plt.plot(train_loss, "--", label="training loss")
plt.plot(val_loss, label="validation loss")
plt.scatter([best], [val_loss[best]], zorder=3, label="lowest validation loss")
plt.ylim(0, 1.5)
plt.xlabel("epoch")
plt.ylabel("log loss")
plt.legend()
plt.show()
`;
}

export const python = (p: Params): FrameworkCode => ({
	numpy: numpy(p),
	pytorch: pytorch(p),
	keras: keras(p)
});

import { DIGIT_SIDE } from '#lib/data/digits.ts';
import { loadDigitsPython } from '#lib/python/digits.ts';
import type { FrameworkCode } from '#lib/python/frameworks.ts';
import { BATCH_SIZE, EPOCHS, FILTERS_1, FILTERS_2, LEARNING_RATE, N_TRAIN, SEED } from './setup.ts';

/** 14 -> 7 -> 3: the second pooling drops the odd last row and column, like PyTorch and Keras do. */
const POOLED = Math.floor(DIGIT_SIDE / 2 / 2);

export interface Params {
	/** The four first-layer kernels (each 9 numbers, row by row) to freeze, or null to learn them. */
	kernels: number[][] | null;
	/** The 196 pixel values (0-16) on the drawing pad. */
	drawing: number[];
}

const num = (v: number) => String(Number(v.toPrecision(6)));

const kernelRows = (kernels: number[][]) =>
	kernels.map((k) => `    [${k.map(num).join(', ')}],`).join('\n');
const drawingRows = (drawing: number[]) =>
	Array.from(
		{ length: DIGIT_SIDE },
		(_, r) => `    ${drawing.slice(r * DIGIT_SIDE, (r + 1) * DIGIT_SIDE).join(', ')},`
	).join('\n');

/** Same 600 digits as the MLP module: 60 per class, shuffled; the first 480 train, the last 120 test. */
const data = `# --- The data: the same 600 digits as in the app (14x14, 60 per class, shuffled) ---
${loadDigitsPython}

X, y = load_digits14()
X = X / 16  # pixels 0-16 -> 0-1
X_train, y_train = X[:${N_TRAIN}], y[:${N_TRAIN}]  # first ${N_TRAIN} train ...
X_test, y_test = X[${N_TRAIN}:], y[${N_TRAIN}:]    # ... last ${600 - N_TRAIN} are held out`;

/** The random start: mulberry32 + Glorot draws in the order of the app (conv 1, conv 2, dense). */
const start = `# --- The random start: the app's generator (mulberry32) and Glorot weights ---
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

def glorot_cnn(next_float):
    # drawn in this order: conv 1 (kernels, then biases), conv 2, then the dense layer
    out = []
    for c_in, c_out in [(1, ${FILTERS_1}), (${FILTERS_1}, ${FILTERS_2})]:
        bound = np.sqrt(6 / ((c_in + c_out) * 3 * 3))
        draw = lambda: (2 * next_float() - 1) * bound
        K = np.array([draw() for _ in range(c_out * c_in * 9)]).reshape(c_out, c_in, 3, 3)
        out += [K, np.array([draw() for _ in range(c_out)])]  # K is [out][in][row][col]
    bound = np.sqrt(6 / (${FILTERS_2 * POOLED * POOLED} + 10))
    draw = lambda: (2 * next_float() - 1) * bound
    W = np.array([[draw() for _ in range(10)] for _ in range(${FILTERS_2 * POOLED * POOLED})])  # fan_in x fan_out
    return out + [W, np.array([draw() for _ in range(10)])]

K1, b1, K2, b2, W, b = glorot_cnn(mulberry32(${SEED}))`;

/** Replaces the first layer by the kernels and freezes it (or leaves the random start in place). */
const first = (kernels: number[][] | null, style: 'numpy' | 'torch') =>
	kernels
		? `
# --- Your first layer: four 3x3 kernels, bias 0, kept fixed during training ---
KERNELS = np.array([
${kernelRows(kernels)}
])
K1 = KERNELS.reshape(${FILTERS_1}, 1, 3, 3)
b1 = np.zeros(${FILTERS_1})
${style === 'numpy' ? 'TRAINABLE = [2, 3, 4, 5]  # conv 2 and the dense layer learn; K1 and b1 stay as they are' : ''}`.trimEnd()
		: `
# --- Nothing is fixed: the first layer learns its kernels too ---
${style === 'numpy' ? 'TRAINABLE = [0, 1, 2, 3, 4, 5]' : ''}`.trimEnd();

const drawingBlock = (drawing: number[]) => `# --- Your drawing (0-16 per pixel, row by row) ---
drawing = np.array([
${drawingRows(drawing)}
])`;

const settings = `LEARNING_RATE = ${LEARNING_RATE}
BATCH_SIZE = ${BATCH_SIZE}
EPOCHS = ${EPOCHS}`;

function numpy({ kernels, drawing }: Params): string {
	return `import numpy as np
import matplotlib.pyplot as plt
import io

${data}

${start}
${first(kernels, 'numpy')}
params = [K1, b1, K2, b2, W, b]

# --- The network, written out: conv 3x3 (zero border) -> ReLU -> 2x2 max pool, twice, then dense ---
def im2col(a):
    # every 3x3 window of every channel as a column: (n, c, h, w) -> (n, c*9, h*w)
    n, c, h, w = a.shape
    p = np.pad(a, ((0, 0), (0, 0), (1, 1), (1, 1)))
    cols = np.stack([p[:, :, u : u + h, v : v + w] for u in range(3) for v in range(3)], axis=2)
    return cols.reshape(n, c * 9, h * w)

def col2im(cols, shape):
    # the reverse: add every column back at the place its window came from
    n, c, h, w = shape
    cols = cols.reshape(n, c, 9, h, w)
    p = np.zeros((n, c, h + 2, w + 2))
    for i, (u, v) in enumerate((u, v) for u in range(3) for v in range(3)):
        p[:, :, u : u + h, v : v + w] += cols[:, :, i]
    return p[:, :, 1:-1, 1:-1]

def conv_forward(a, K, b):
    cols = im2col(a)
    z = K.reshape(K.shape[0], -1) @ cols + b[:, None]  # cross-correlation, as in every CNN library
    return z.reshape(a.shape[0], K.shape[0], a.shape[2], a.shape[3]), cols

def pool_forward(a):
    n, c, h, w = a.shape
    a = a[:, :, : h // 2 * 2, : w // 2 * 2]  # an odd last row / column is dropped (7 -> 3)
    win = a.reshape(n, c, h // 2, 2, w // 2, 2).transpose(0, 1, 2, 4, 3, 5).reshape(n, c, h // 2, w // 2, 4)
    at = win.argmax(-1)  # the first maximum of each window, row by row, wins a tie
    return np.take_along_axis(win, at[..., None], -1)[..., 0], at

def pool_backward(d, at, shape):
    n, c, h, w = shape
    win = np.zeros((n, c, h // 2, w // 2, 4))
    np.put_along_axis(win, at[..., None], d[..., None], -1)  # the gradient goes to the maximum only
    full = win.reshape(n, c, h // 2, w // 2, 2, 2).transpose(0, 1, 2, 4, 3, 5).reshape(n, c, h // 2 * 2, w // 2 * 2)
    out = np.zeros(shape)  # the dropped row / column gets no gradient
    out[:, :, : h // 2 * 2, : w // 2 * 2] = full
    return out

def forward(x, params):
    K1, b1, K2, b2, W, b = params
    a0 = x.reshape(-1, 1, ${DIGIT_SIDE}, ${DIGIT_SIDE})
    z1, c1 = conv_forward(a0, K1, b1)
    a1 = np.maximum(z1, 0)
    p1, at1 = pool_forward(a1)
    z2, c2 = conv_forward(p1, K2, b2)
    a2 = np.maximum(z2, 0)
    p2, at2 = pool_forward(a2)
    logits = p2.reshape(len(x), -1) @ W + b
    return logits, dict(a1=a1, p1=p1, a2=a2, p2=p2, c1=c1, c2=c2, at1=at1, at2=at2)

def softmax(z):
    e = np.exp(z - z.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)

def loss_of(logits, labels):
    m = logits.max(1, keepdims=True)
    lse = m[:, 0] + np.log(np.exp(logits - m).sum(1))
    return np.mean(lse - logits[np.arange(len(labels)), labels])

def accuracy(logits, labels):
    return np.mean(logits.argmax(1) == labels)

def gradients(x, labels, params):
    K1, b1, K2, b2, W, b = params
    n = len(x)
    logits, h = forward(x, params)
    d = softmax(logits)
    d[np.arange(n), labels] -= 1
    d /= n  # gradient of the mean softmax cross-entropy w.r.t. the logits
    gW, gb = h["p2"].reshape(n, -1).T @ d, d.sum(0)
    dz2 = pool_backward((d @ W.T).reshape(h["p2"].shape), h["at2"], h["a2"].shape) * (h["a2"] > 0)
    dz2f = dz2.reshape(n, ${FILTERS_2}, -1)
    gK2 = np.einsum("nop,nkp->ok", dz2f, h["c2"]).reshape(K2.shape)
    gb2 = dz2.sum((0, 2, 3))
    dp1 = col2im(K2.reshape(${FILTERS_2}, -1).T @ dz2f, h["p1"].shape)
    dz1 = pool_backward(dp1, h["at1"], h["a1"].shape) * (h["a1"] > 0)
    gK1 = np.einsum("nop,nkp->ok", dz1.reshape(n, ${FILTERS_1}, -1), h["c1"]).reshape(K1.shape)
    return [gK1, dz1.sum((0, 2, 3)), gK2, gb2, gW, gb]

# --- The training: Adam as scikit-learn writes it, batches in a fixed order ---
${settings}
m = [np.zeros_like(p) for p in params]
s = [np.zeros_like(p) for p in params]
t = 0
history = []
for epoch in range(1, EPOCHS + 1):
    for i in range(0, ${N_TRAIN}, BATCH_SIZE):
        g = gradients(X_train[i : i + BATCH_SIZE], y_train[i : i + BATCH_SIZE], params)
        t += 1
        step = LEARNING_RATE * np.sqrt(1 - 0.999**t) / (1 - 0.9**t)  # bias correction folded into the rate
        for j in TRAINABLE:
            m[j] = 0.9 * m[j] + 0.1 * g[j]
            s[j] = 0.999 * s[j] + 0.001 * g[j] ** 2
            params[j] = params[j] - step * m[j] / (np.sqrt(s[j]) + 1e-8)
    test_logits, _ = forward(X_test, params)
    history.append((loss_of(test_logits, y_test), accuracy(test_logits, y_test)))
    if epoch % 5 == 0:
        train_logits, _ = forward(X_train, params)
        print(f"epoch {epoch:2d}: test accuracy {history[-1][1]:.4f}, test loss {history[-1][0]:.4f}, "
              f"train loss {loss_of(train_logits, y_train):.4f}")

${drawingBlock(drawing)}
logits, h = forward(drawing.reshape(1, -1) / 16, params)
p = softmax(logits)[0]
print("the network reads your drawing as", p.argmax(), "-", (100 * p).round(1).tolist(), "%")

# --- The first layer and what it makes of your drawing ---
fig, axes = plt.subplots(3, ${FILTERS_1}, figsize=(9, 7))
for f in range(${FILTERS_1}):
    lim = np.abs(params[0][f, 0]).max()
    axes[0, f].imshow(params[0][f, 0], cmap="RdBu", vmin=-lim, vmax=lim)
    axes[0, f].set_title(f"kernel {f + 1}")
    axes[1, f].imshow(h["a1"][0, f], cmap="gray_r")
    axes[1, f].set_title(f"map {f + 1} (after ReLU)")
axes[2, 0].plot([loss for loss, _ in history])
axes[2, 0].set(title="test loss", xlabel="epoch")
axes[2, 1].plot([acc for _, acc in history])
axes[2, 1].set(title="test accuracy", xlabel="epoch")
for ax in axes[:2].ravel().tolist() + [axes[2, 2], axes[2, 3]]:
    ax.axis("off")
plt.tight_layout()
plt.show()
`;
}

function pytorch({ kernels, drawing }: Params): string {
	return `import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
import io

torch.set_default_dtype(torch.float64)  # the app computes in float64

${data}

${start}
${first(kernels, 'torch')}

# --- The network: conv 3x3 -> ReLU -> max pool, twice, then one dense layer ---
model = nn.Sequential(
    nn.Conv2d(1, ${FILTERS_1}, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
    nn.Conv2d(${FILTERS_1}, ${FILTERS_2}, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
    nn.Flatten(), nn.Linear(${FILTERS_2 * POOLED * POOLED}, 10),
)
with torch.no_grad():  # copy the app's start in: Conv2d weights are [out][in][row][col] like K ...
    model[0].weight.copy_(torch.tensor(K1)); model[0].bias.copy_(torch.tensor(b1))
    model[3].weight.copy_(torch.tensor(K2)); model[3].bias.copy_(torch.tensor(b2))
    model[7].weight.copy_(torch.tensor(W.T)); model[7].bias.copy_(torch.tensor(b))  # ... Linear's is W transposed
${kernels ? 'model[0].requires_grad_(False)  # the first layer stays as you designed it\n' : ''}
${settings}
# note: PyTorch adds epsilon to the square root of the *bias-corrected* second moment, the app (like
# scikit-learn) folds the correction into the step size; both are Adam, but late digits will differ
optimizer = torch.optim.Adam(
    [p for p in model.parameters() if p.requires_grad], lr=LEARNING_RATE, eps=1e-8
)

Xtr = torch.tensor(X_train.reshape(-1, 1, ${DIGIT_SIDE}, ${DIGIT_SIDE})); ytr = torch.tensor(y_train)
Xte = torch.tensor(X_test.reshape(-1, 1, ${DIGIT_SIDE}, ${DIGIT_SIDE})); yte = torch.tensor(y_test)

history = []
for epoch in range(1, EPOCHS + 1):
    for i in range(0, ${N_TRAIN}, BATCH_SIZE):  # batches in data order, no shuffling
        optimizer.zero_grad()
        F.cross_entropy(model(Xtr[i : i + BATCH_SIZE]), ytr[i : i + BATCH_SIZE]).backward()
        optimizer.step()
    with torch.no_grad():
        logits = model(Xte)
        history.append((F.cross_entropy(logits, yte).item(), (logits.argmax(1) == yte).double().mean().item()))
    if epoch % 5 == 0:
        print(f"epoch {epoch:2d}: test accuracy {history[-1][1]:.4f}, test loss {history[-1][0]:.4f}")

${drawingBlock(drawing)}
with torch.no_grad():
    p = F.softmax(model(torch.tensor(drawing.reshape(1, 1, ${DIGIT_SIDE}, ${DIGIT_SIDE}) / 16)), dim=1)[0].numpy()
print("the network reads your drawing as", p.argmax(), "-", (100 * p).round(1).tolist(), "%")

# --- The first layer's kernels and the test curves ---
kernels = model[0].weight.detach().numpy()[:, 0]
fig, axes = plt.subplots(1, ${FILTERS_1} + 2, figsize=(12, 2.6))
for f in range(${FILTERS_1}):
    lim = np.abs(kernels[f]).max()
    axes[f].imshow(kernels[f], cmap="RdBu", vmin=-lim, vmax=lim)
    axes[f].set_title(f"kernel {f + 1}")
    axes[f].axis("off")
axes[${FILTERS_1}].plot([loss for loss, _ in history]); axes[${FILTERS_1}].set(title="test loss", xlabel="epoch")
axes[${FILTERS_1 + 1}].plot([acc for _, acc in history]); axes[${FILTERS_1 + 1}].set(title="test accuracy", xlabel="epoch")
plt.tight_layout()
plt.show()
`;
}

function keras({ kernels, drawing }: Params): string {
	return `import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import numpy as np
import tensorflow as tf
from tensorflow import keras
import matplotlib.pyplot as plt
import io

keras.backend.set_floatx("float64")  # the app computes in float64

${data}

${start}
${first(kernels, 'torch')}

# --- The network: conv 3x3 -> ReLU -> max pool, twice, then one dense layer ---
# Keras works on height x width x channels, so images are (${DIGIT_SIDE}, ${DIGIT_SIDE}, 1) and kernels are
# [row][col][in][out]. Flatten then runs through the pooled maps position by position with the
# channels innermost, the app flattens channel by channel: the dense weights are re-ordered below.
conv1 = keras.layers.Conv2D(${FILTERS_1}, 3, padding="same", activation="relu")
conv2 = keras.layers.Conv2D(${FILTERS_2}, 3, padding="same", activation="relu")
dense = keras.layers.Dense(10)
model = keras.Sequential([
    keras.Input((${DIGIT_SIDE}, ${DIGIT_SIDE}, 1)), conv1, keras.layers.MaxPooling2D(2),
    conv2, keras.layers.MaxPooling2D(2), keras.layers.Flatten(), dense,
])
conv1.set_weights([K1.transpose(2, 3, 1, 0), b1])  # [out][in][row][col] -> [row][col][in][out]
conv2.set_weights([K2.transpose(2, 3, 1, 0), b2])
W_keras = W.reshape(${FILTERS_2}, ${POOLED}, ${POOLED}, 10).transpose(1, 2, 0, 3).reshape(${FILTERS_2 * POOLED * POOLED}, 10)  # (c, y, x) -> (y, x, c)
dense.set_weights([W_keras, b])
${kernels ? 'conv1.trainable = False  # the first layer stays as you designed it\n' : ''}
${settings}
# note: Keras folds Adam's bias correction into the step size, like the app (and scikit-learn); the
# remaining differences are rounding, so expect the same numbers up to the last digits
model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE, epsilon=1e-8),
    loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    metrics=["accuracy"],
)
fit = model.fit(
    X_train.reshape(-1, ${DIGIT_SIDE}, ${DIGIT_SIDE}, 1), y_train, batch_size=BATCH_SIZE, epochs=EPOCHS, shuffle=False,
    validation_data=(X_test.reshape(-1, ${DIGIT_SIDE}, ${DIGIT_SIDE}, 1), y_test), verbose=0,
)
for epoch in range(5, EPOCHS + 1, 5):
    print(f"epoch {epoch:2d}: test accuracy {fit.history['val_accuracy'][epoch - 1]:.4f}, "
          f"test loss {fit.history['val_loss'][epoch - 1]:.4f}")

${drawingBlock(drawing)}
logits = model.predict(drawing.reshape(1, ${DIGIT_SIDE}, ${DIGIT_SIDE}, 1) / 16, verbose=0)
p = tf.nn.softmax(logits)[0].numpy()
print("the network reads your drawing as", p.argmax(), "-", (100 * p).round(1).tolist(), "%")

# --- The first layer's kernels and the test curves ---
kernels = conv1.get_weights()[0][:, :, 0, :].transpose(2, 0, 1)  # [row][col][in][out] -> [out][row][col]
fig, axes = plt.subplots(1, ${FILTERS_1} + 2, figsize=(12, 2.6))
for f in range(${FILTERS_1}):
    lim = np.abs(kernels[f]).max()
    axes[f].imshow(kernels[f], cmap="RdBu", vmin=-lim, vmax=lim)
    axes[f].set_title(f"kernel {f + 1}")
    axes[f].axis("off")
axes[${FILTERS_1}].plot(fit.history["val_loss"]); axes[${FILTERS_1}].set(title="test loss", xlabel="epoch")
axes[${FILTERS_1 + 1}].plot(fit.history["val_accuracy"]); axes[${FILTERS_1 + 1}].set(title="test accuracy", xlabel="epoch")
plt.tight_layout()
plt.show()
`;
}

export const python = (p: Params): FrameworkCode => ({
	numpy: numpy(p),
	pytorch: pytorch(p),
	keras: keras(p)
});

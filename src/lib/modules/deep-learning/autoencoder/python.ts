import { DIGIT_PIXELS, DIGIT_SIDE } from '#lib/data/digits.ts';
import { loadDigitsPython } from '#lib/python/digits.ts';
import type { FrameworkCode } from '#lib/python/frameworks.ts';
import {
	BATCH_SIZE,
	BEST_STEPS,
	BEST_STEP_SIZE,
	EPOCHS,
	HIDDEN,
	LEARNING_RATE,
	N_TRAIN
} from './setup.ts';

export interface Params {
	/** Index of the test digit to rebuild (0–119). */
	target: number;
	/** Your point on the map. */
	code: [number, number];
}

const num = (v: number) => String(Number(v.toPrecision(6)));

/** Same 600 digits as the other digit modules: 60 per class, shuffled; the first 480 train, the last 120 test. */
const data = `${loadDigitsPython}

# --- The data: the same 600 digits as in the app (60 per class, shuffled) ---
X, y = load_digits14()
X = X / 16  # pixels 0-16 -> 0-1
# y is only used to colour the map: the autoencoder never sees the labels
X_train, X_test, y_test = X[:${N_TRAIN}], X[${N_TRAIN}:], y[${N_TRAIN}:]  # first ${N_TRAIN} train, last ${600 - N_TRAIN} held out`;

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

def glorot(sizes, next_float):
    params = []  # W1, b1, W2, b2 (W is fan_in x fan_out, drawn row by row, then b)
    for fan_in, fan_out in zip(sizes[:-1], sizes[1:]):
        bound = np.sqrt(6 / (fan_in + fan_out))
        draw = lambda: (2 * next_float() - 1) * bound
        params.append(np.array([[draw() for _ in range(fan_out)] for _ in range(fan_in)]))
        params.append(np.array([draw() for _ in range(fan_out)]))
    return params

# the encoder and the decoder each have their own generator
encoder_start = glorot([${DIGIT_PIXELS}, ${HIDDEN}, 2], mulberry32(1))
decoder_start = glorot([2, ${HIDDEN}, ${DIGIT_PIXELS}], mulberry32(2))`;

const settings = `LEARNING_RATE = ${LEARNING_RATE}
BATCH_SIZE = ${BATCH_SIZE}
EPOCHS = ${EPOCHS}`;

const yours = (p: Params) => `# --- Your part: the digit to rebuild and your point on the map ---
TARGET = ${p.target}  # index among the 120 test digits
YOUR_CODE = np.array([${num(p.code[0])}, ${num(p.code[1])}])
BEST_STEPS, BEST_STEP_SIZE = ${BEST_STEPS}, ${BEST_STEP_SIZE}`;

function numpy(p: Params): string {
	return `import io
import numpy as np
import matplotlib.pyplot as plt

${data}

${start}
params = encoder_start + decoder_start  # W1, b1, W2, b2 | W3, b3, W4, b4

# --- The network, written out: ${DIGIT_PIXELS} -> ${HIDDEN} (ReLU) -> 2 (the code) -> ${HIDDEN} (ReLU) -> ${DIGIT_PIXELS} ---
def encode(X, params):
    W1, b1, W2, b2 = params[:4]
    return np.maximum(X @ W1 + b1, 0) @ W2 + b2

def decode(Z, params):
    W3, b3, W4, b4 = params[4:]
    return np.maximum(Z @ W3 + b3, 0) @ W4 + b4

def mse(X, Xhat):
    return np.mean((X - Xhat) ** 2, axis=-1)  # mean over the ${DIGIT_PIXELS} pixels, one number per digit

def gradients(X, params):
    W1, b1, W2, b2, W3, b3, W4, b4 = params
    h1 = np.maximum(X @ W1 + b1, 0); z = h1 @ W2 + b2
    h2 = np.maximum(z @ W3 + b3, 0); out = h2 @ W4 + b4
    d = 2 * (out - X) / out.size  # gradient of the mean squared error (all rows, all ${DIGIT_PIXELS} pixels)
    gW4, gb4 = h2.T @ d, d.sum(0)
    d = (d @ W4.T) * (h2 > 0)
    gW3, gb3 = z.T @ d, d.sum(0)
    d = d @ W3.T
    gW2, gb2 = h1.T @ d, d.sum(0)
    d = (d @ W2.T) * (h1 > 0)
    return [X.T @ d, d.sum(0), gW2, gb2, gW3, gb3, gW4, gb4]

# --- The training: Adam as scikit-learn writes it, batches in a fixed order ---
${settings}
m = [np.zeros_like(q) for q in params]
s = [np.zeros_like(q) for q in params]
t = 0
history = []
for epoch in range(1, EPOCHS + 1):
    for i in range(0, ${N_TRAIN}, BATCH_SIZE):
        g = gradients(X_train[i : i + BATCH_SIZE], params)
        t += 1
        step = LEARNING_RATE * np.sqrt(1 - 0.999**t) / (1 - 0.9**t)  # bias correction folded into the rate
        for j in range(len(params)):
            m[j] = 0.9 * m[j] + 0.1 * g[j]
            s[j] = 0.999 * s[j] + 0.001 * g[j] ** 2
            params[j] = params[j] - step * m[j] / (np.sqrt(s[j]) + 1e-8)
    history.append((mse(X_train, decode(encode(X_train, params), params)).mean(),
                    mse(X_test, decode(encode(X_test, params), params)).mean()))
    if epoch % 25 == 0:
        print(f"epoch {epoch:3d}: train MSE {history[-1][0]:.4f}, test MSE {history[-1][1]:.4f}")

# --- The same job with straight lines: PCA with 2 components, fitted on the training digits ---
centre = X_train.mean(axis=0)
_, _, Vt = np.linalg.svd(X_train - centre, full_matrices=False)
axes2 = Vt[:2]  # the two directions of largest variance
pca_hat = centre + (X_test - centre) @ axes2.T @ axes2
print(f"2-D PCA test MSE {mse(X_test, pca_hat).mean():.4f}, mean digit {mse(X_test, centre).mean():.4f}")

${yours(p)}
x = X_test[TARGET]
codes = encode(X_test, params)
encoder_code = codes[TARGET]
print(f"test digit {TARGET} is a {y_test[TARGET]}")
print(f"encoder's code {encoder_code.round(2)}: error {mse(x, decode(encoder_code, params)):.4f}")
print(f"your code {YOUR_CODE.round(2)}: error {mse(x, decode(YOUR_CODE, params)):.4f}")

# --- The best code: gradient descent on z, with the decoder fixed ---
def code_gradient(z, x, params):
    W3, b3, W4, b4 = params[4:]
    h = np.maximum(z @ W3 + b3, 0)
    d = 2 * (h @ W4 + b4 - x) / x.size
    return ((d @ W4.T) * (h > 0)) @ W3.T

z = encoder_code.copy()  # start where the encoder put the digit
path = [z]
for _ in range(BEST_STEPS):
    z = z - BEST_STEP_SIZE * code_gradient(z, x, params)
    path.append(z)
best_code = path[-1]
print(f"best code {best_code.round(2)}: error {mse(x, decode(best_code, params)):.4f}")

# --- The map of the test digits, your code, and what the decoder makes of each code ---
fig, ax = plt.subplots(1, 5, figsize=(15, 3.2), gridspec_kw={"width_ratios": [2.4, 1, 1, 1, 1]})
for label in range(10):
    pts = codes[y_test == label]
    ax[0].scatter(pts[:, 0], pts[:, 1], s=14, label=str(label))
ax[0].plot(*np.array(path).T, "k-", lw=1)
ax[0].scatter(*YOUR_CODE, marker="*", s=200, c="green", label="your code")
ax[0].scatter(*best_code, marker="o", s=80, facecolors="none", edgecolors="k")
ax[0].legend(fontsize=6, ncol=2)
ax[0].set(title="the 2-D map of the test digits")
for a, (name, img) in zip(ax[1:], [
    ("target", x),
    ("encoder's code", decode(encoder_code, params)),
    ("your code", decode(YOUR_CODE, params)),
    ("best code", decode(best_code, params)),
]):
    a.imshow(img.reshape(${DIGIT_SIDE}, ${DIGIT_SIDE}), cmap="gray_r", vmin=0, vmax=1)
    a.set_title(f"{name}: {mse(x, img):.4f}")
    a.axis("off")
plt.tight_layout()
plt.show()
`;
}

function pytorch(p: Params): string {
	return `import io
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

torch.set_default_dtype(torch.float64)  # the app computes in float64

${data}

${start}

# --- The network: encoder ${DIGIT_PIXELS} -> ${HIDDEN} -> 2, decoder 2 -> ${HIDDEN} -> ${DIGIT_PIXELS} ---
encoder = nn.Sequential(nn.Linear(${DIGIT_PIXELS}, ${HIDDEN}), nn.ReLU(), nn.Linear(${HIDDEN}, 2))
decoder = nn.Sequential(nn.Linear(2, ${HIDDEN}), nn.ReLU(), nn.Linear(${HIDDEN}, ${DIGIT_PIXELS}))
with torch.no_grad():  # copy the app's start in: Linear's weight is our W transposed
    for layer, (W, b) in zip([encoder[0], encoder[2]], zip(encoder_start[0::2], encoder_start[1::2])):
        layer.weight.copy_(torch.tensor(W.T)); layer.bias.copy_(torch.tensor(b))
    for layer, (W, b) in zip([decoder[0], decoder[2]], zip(decoder_start[0::2], decoder_start[1::2])):
        layer.weight.copy_(torch.tensor(W.T)); layer.bias.copy_(torch.tensor(b))

${settings}
# note: PyTorch adds epsilon to the square root of the *bias-corrected* second moment, the app (like
# scikit-learn) folds the correction into the step size; both are Adam, but late digits will differ
optimizer = torch.optim.Adam(
    list(encoder.parameters()) + list(decoder.parameters()), lr=LEARNING_RATE, eps=1e-8
)
loss_fn = nn.MSELoss()  # mean over all rows and all ${DIGIT_PIXELS} pixels

Xtr, Xte = torch.tensor(X_train), torch.tensor(X_test)
for epoch in range(1, EPOCHS + 1):
    for i in range(0, ${N_TRAIN}, BATCH_SIZE):  # batches in data order, no shuffling
        optimizer.zero_grad()
        batch = Xtr[i : i + BATCH_SIZE]
        loss_fn(decoder(encoder(batch)), batch).backward()
        optimizer.step()
    if epoch % 25 == 0:
        with torch.no_grad():
            print(f"epoch {epoch:3d}: train MSE {loss_fn(decoder(encoder(Xtr)), Xtr).item():.4f}, "
                  f"test MSE {loss_fn(decoder(encoder(Xte)), Xte).item():.4f}")

# --- The same job with straight lines: PCA with 2 components, fitted on the training digits ---
centre = X_train.mean(axis=0)
_, _, Vt = np.linalg.svd(X_train - centre, full_matrices=False)
pca_hat = centre + (X_test - centre) @ Vt[:2].T @ Vt[:2]
print(f"2-D PCA test MSE {np.mean((X_test - pca_hat) ** 2):.4f}, mean digit {np.mean((X_test - centre) ** 2):.4f}")

${yours(p)}
x = Xte[TARGET]
with torch.no_grad():
    codes = encoder(Xte).numpy()
    encoder_code = encoder(x)
    print(f"test digit {TARGET} is a {y_test[TARGET]}")
    print(f"encoder's code {encoder_code.numpy().round(2)}: error {loss_fn(decoder(encoder_code), x).item():.4f}")
    your_code = torch.tensor(YOUR_CODE)
    print(f"your code {YOUR_CODE.round(2)}: error {loss_fn(decoder(your_code), x).item():.4f}")

# --- The best code: gradient descent on z, with the decoder fixed ---
z = encoder_code.clone().requires_grad_(True)  # a leaf tensor: PyTorch gives us d error / d z
path = [z.detach().numpy().copy()]
for _ in range(BEST_STEPS):
    loss_fn(decoder(z), x).backward()
    with torch.no_grad():
        z -= BEST_STEP_SIZE * z.grad  # plain gradient step, not Adam
    z.grad.zero_()
    path.append(z.detach().numpy().copy())
best_code = z.detach()
print(f"best code {best_code.numpy().round(2)}: error {loss_fn(decoder(best_code), x).item():.4f}")

# --- The map of the test digits, your code, and what the decoder makes of each code ---
fig, ax = plt.subplots(1, 5, figsize=(15, 3.2), gridspec_kw={"width_ratios": [2.4, 1, 1, 1, 1]})
for label in range(10):
    pts = codes[y_test == label]
    ax[0].scatter(pts[:, 0], pts[:, 1], s=14, label=str(label))
ax[0].plot(*np.array(path).T, "k-", lw=1)
ax[0].scatter(*YOUR_CODE, marker="*", s=200, c="green", label="your code")
ax[0].legend(fontsize=6, ncol=2)
ax[0].set(title="the 2-D map of the test digits")
with torch.no_grad():
    shown = [("target", x), ("encoder's code", decoder(encoder_code)), ("your code", decoder(your_code)),
             ("best code", decoder(best_code))]
for a, (name, img) in zip(ax[1:], shown):
    a.imshow(img.numpy().reshape(${DIGIT_SIDE}, ${DIGIT_SIDE}), cmap="gray_r", vmin=0, vmax=1)
    a.set_title(f"{name}: {loss_fn(img, x).item():.4f}")
    a.axis("off")
plt.tight_layout()
plt.show()
`;
}

function keras(p: Params): string {
	return `import io
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import numpy as np
import tensorflow as tf
from tensorflow import keras
import matplotlib.pyplot as plt

keras.backend.set_floatx("float64")  # the app computes in float64

${data}

${start}

# --- The network: encoder ${DIGIT_PIXELS} -> ${HIDDEN} -> 2, decoder 2 -> ${HIDDEN} -> ${DIGIT_PIXELS} ---
encoder = keras.Sequential([
    keras.Input((${DIGIT_PIXELS},)), keras.layers.Dense(${HIDDEN}, activation="relu"), keras.layers.Dense(2),
])
decoder = keras.Sequential([
    keras.Input((2,)), keras.layers.Dense(${HIDDEN}, activation="relu"), keras.layers.Dense(${DIGIT_PIXELS}),
])
encoder.set_weights(encoder_start)  # Dense kernels are fan_in x fan_out, like our W
decoder.set_weights(decoder_start)
autoencoder = keras.Sequential([encoder, decoder])

${settings}
# note: Keras folds Adam's bias correction into the step size, like the app (and scikit-learn); the
# remaining differences are rounding, so expect the same numbers up to the last digits
autoencoder.compile(
    optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE, epsilon=1e-8), loss="mse"
)
fit = autoencoder.fit(
    X_train, X_train, batch_size=BATCH_SIZE, epochs=EPOCHS, shuffle=False,
    validation_data=(X_test, X_test), verbose=0,
)
for epoch in range(25, EPOCHS + 1, 25):
    print(f"epoch {epoch:3d}: train MSE {fit.history['loss'][epoch - 1]:.4f}, "
          f"test MSE {fit.history['val_loss'][epoch - 1]:.4f}")

# --- The same job with straight lines: PCA with 2 components, fitted on the training digits ---
centre = X_train.mean(axis=0)
_, _, Vt = np.linalg.svd(X_train - centre, full_matrices=False)
pca_hat = centre + (X_test - centre) @ Vt[:2].T @ Vt[:2]
print(f"2-D PCA test MSE {np.mean((X_test - pca_hat) ** 2):.4f}, mean digit {np.mean((X_test - centre) ** 2):.4f}")

${yours(p)}
mse = lambda a, b: float(np.mean((np.asarray(a) - np.asarray(b)) ** 2))
x = X_test[TARGET]
codes = encoder.predict(X_test, verbose=0)
encoder_code = codes[TARGET]
decode = lambda z: decoder.predict(np.asarray(z).reshape(1, 2), verbose=0)[0]
print(f"test digit {TARGET} is a {y_test[TARGET]}")
print(f"encoder's code {encoder_code.round(2)}: error {mse(x, decode(encoder_code)):.4f}")
print(f"your code {YOUR_CODE.round(2)}: error {mse(x, decode(YOUR_CODE)):.4f}")

# --- The best code: gradient descent on z, with the decoder fixed ---
z = tf.Variable(encoder_code.reshape(1, 2))
path = [z.numpy()[0].copy()]
for _ in range(BEST_STEPS):
    with tf.GradientTape() as tape:
        error = tf.reduce_mean((decoder(z) - x.reshape(1, ${DIGIT_PIXELS})) ** 2)
    z.assign_sub(BEST_STEP_SIZE * tape.gradient(error, z))  # plain gradient step, not Adam
    path.append(z.numpy()[0].copy())
best_code = path[-1]
print(f"best code {best_code.round(2)}: error {mse(x, decode(best_code)):.4f}")

# --- The map of the test digits, your code, and what the decoder makes of each code ---
fig, ax = plt.subplots(1, 5, figsize=(15, 3.2), gridspec_kw={"width_ratios": [2.4, 1, 1, 1, 1]})
for label in range(10):
    pts = codes[y_test == label]
    ax[0].scatter(pts[:, 0], pts[:, 1], s=14, label=str(label))
ax[0].plot(*np.array(path).T, "k-", lw=1)
ax[0].scatter(*YOUR_CODE, marker="*", s=200, c="green", label="your code")
ax[0].legend(fontsize=6, ncol=2)
ax[0].set(title="the 2-D map of the test digits")
shown = [("target", x), ("encoder's code", decode(encoder_code)), ("your code", decode(YOUR_CODE)),
         ("best code", decode(best_code))]
for a, (name, img) in zip(ax[1:], shown):
    a.imshow(img.reshape(${DIGIT_SIDE}, ${DIGIT_SIDE}), cmap="gray_r", vmin=0, vmax=1)
    a.set_title(f"{name}: {mse(x, img):.4f}")
    a.axis("off")
plt.tight_layout()
plt.show()
`;
}

export const python = (p: Params): FrameworkCode => ({
	numpy: numpy(p),
	pytorch: pytorch(p),
	keras: keras(p)
});

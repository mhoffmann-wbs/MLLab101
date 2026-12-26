export interface Params {
	hidden: number;
	optimizer: 'adam' | 'sgd';
	learningRate: number;
	batchSize: number;
	epochs: number;
	alpha: number;
	seed: number;
	/** The 64 pixel values (0-16) on the drawing pad. */
	drawing: number[];
	/** 'shifted': the test digits move one pixel; `augment` adds four shifted copies of the training digits. */
	example?: 'scanned' | 'shifted';
	augment?: boolean;
}

const num = (v: number) => String(Number(v.toPrecision(6)));

export const python = ({
	hidden,
	optimizer,
	learningRate,
	batchSize,
	epochs,
	alpha,
	seed,
	drawing,
	example = 'scanned',
	augment = false
}: Params) => {
	const shifted = example === 'shifted';
	const solver =
		optimizer === 'adam'
			? `solver="adam", learning_rate_init=${num(learningRate)}`
			: `solver="sgd", momentum=0.0, learning_rate_init=${num(learningRate)}`;
	const rows = Array.from(
		{ length: 8 },
		(_, r) => `    ${drawing.slice(r * 8, r * 8 + 8).join(', ')},`
	);
	return `import warnings
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import log_loss
from sklearn.neural_network import MLPClassifier

# --- The data: the same 600 digits as in the app (60 per class, shuffled) ---
digits = load_digits()
rng = np.random.default_rng(101)
idx = np.concatenate(
    [rng.choice(np.flatnonzero(digits.target == d), 60, replace=False) for d in range(10)]
)
rng.shuffle(idx)
X = digits.data[idx] / 16  # pixels 0-16 -> 0-1
y = digits.target[idx]
X_train, y_train = X[:480], y[:480]  # first 480 train ...
X_test, y_test = X[480:], y[480:]    # ... last 120 are held out
${
	shifted
		? `
# --- Shifted digits: every test digit moves one pixel (right, left, down, up in turn) ---
def shift(x, dr, dc):
    src, out = x.reshape(8, 8), np.zeros((8, 8))
    out[max(dr, 0) : 8 + min(dr, 0), max(dc, 0) : 8 + min(dc, 0)] = src[
        max(-dr, 0) : 8 + min(-dr, 0), max(-dc, 0) : 8 + min(-dc, 0)
    ]
    return out.ravel()  # what is pushed over the edge is lost

STEPS = [(0, 1), (0, -1), (1, 0), (-1, 0)]  # right, left, down, up
X_test_shifted = np.array([shift(x, *STEPS[i % 4]) for i, x in enumerate(X_test)])
${
	augment
		? `
# Data augmentation: the 480 training digits plus four shifted copies, one block per direction
X_train = np.vstack([X_train] + [np.array([shift(x, *s) for x in X_train]) for s in STEPS])
y_train = np.tile(y_train, 5)
`
		: ''
}`
		: ''
}
# --- The random start: the app's generator (mulberry32) and Glorot weights ---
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
    layers = []
    for fan_in, fan_out in zip(sizes[:-1], sizes[1:]):
        bound = np.sqrt(6 / (fan_in + fan_out))
        draw = lambda: (2 * next_float() - 1) * bound
        W = np.array([[draw() for _ in range(fan_out)] for _ in range(fan_in)])
        b = np.array([draw() for _ in range(fan_out)])
        layers.append((W, b))
    return layers

start = glorot([64, ${hidden}, 10], mulberry32(${seed}))

class FromStart(MLPClassifier):
    # replaces scikit-learn's own random start by the weights above, layer by layer
    def _init_coef(self, fan_in, fan_out, dtype=np.float64):
        W, b = start.pop(0)
        return W.astype(dtype), b.astype(dtype)

# --- The training: ${hidden} hidden ReLU units, softmax output, batches in a fixed order ---
clf = FromStart(
    hidden_layer_sizes=(${hidden},), activation="relu", ${solver},
    alpha=${num(alpha)}, batch_size=${batchSize}, shuffle=False,
    max_iter=${epochs}, tol=0.0, n_iter_no_change=${epochs + 1},
)
with warnings.catch_warnings():
    warnings.simplefilter("ignore", ConvergenceWarning)  # we stop after a fixed number of epochs
    clf.fit(X_train, y_train)

print(f"train accuracy: {clf.score(X_train, y_train):.3f}")
print(f"test accuracy:  {clf.score(X_test, y_test):.3f}")${
		shifted
			? `
print(f"shifted test:   {clf.score(X_test_shifted, y_test):.3f}")`
			: ''
	}
print(f"train loss:     {log_loss(y_train, clf.predict_proba(X_train)):.4f}")

# --- Your drawing (0-16 per pixel, row by row) ---
drawing = np.array([
${rows.join('\n')}
])
p = clf.predict_proba(drawing.reshape(1, -1) / 16)[0]
print("the network reads your drawing as", p.argmax(), "-", (100 * p).round(1).tolist(), "%")

# --- What each hidden unit looks at: its 64 input weights as an 8x8 picture ---
shown = min(${hidden}, 16)
fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
axes[0].plot(clf.loss_curve_)
axes[0].set(xlabel="epoch", ylabel="loss (mean over the epoch's batches)", title="training loss")
maps = clf.coefs_[0].T[:shown].reshape(-1, 8, 8)
canvas = np.full((((shown + 7) // 8) * 9, 8 * 9), np.nan)
for k, m in enumerate(maps):
    r, c = divmod(k, 8)
    canvas[r * 9 : r * 9 + 8, c * 9 : c * 9 + 8] = m
lim = np.nanmax(np.abs(canvas))
axes[1].imshow(canvas, cmap="RdBu", vmin=-lim, vmax=lim)
axes[1].set(title="input weights of the first hidden units (blue +, red -)")
axes[1].axis("off")
plt.tight_layout()
plt.show()
`;
};

import type { Activation, Mlp } from '#lib/ml/nn.ts';
import { SPRINKLER_RADIUS, sprinklerTest, sprinklerTrain } from '#lib/data/neural.ts';
import { HAND_STEEPNESS, MAX_UNITS, OUT_WEIGHT } from './circle.ts';

export interface Params {
	/** Your weights: W1[i][j] input i → hidden unit j; W2[j] hidden unit j → output. */
	W1: number[][];
	b1: number[];
	W2: number[];
	b2: number;
	activation: Activation;
	optimizer: 'adam' | 'sgd';
	learningRate: number;
	epochs: number;
}

const num = (v: number, d = 4) => String(Number(v.toFixed(d)));
const row = (r: number[]) => `[${r.map((v) => num(v)).join(', ')}]`;

const ACT: Record<Activation, string> = {
	identity: 'z',
	logistic: '1 / (1 + np.exp(-z))',
	tanh: 'np.tanh(z)',
	relu: 'np.maximum(0, z)',
	step: '(z > 0).astype(float)'
};

export const python = ({ W1, b1, W2, b2, activation, optimizer, learningRate, epochs }: Params) => {
	const header = `import warnings
import numpy as np
import matplotlib.pyplot as plt
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import log_loss
from sklearn.neural_network import MLPClassifier

# The stairwell light: switch at the bottom (x1) and at the top (x2), 0 = down, 1 = up.
# The light is on (1) when exactly one switch is up: XOR.
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
y = np.array([0, 1, 1, 0])

# Your weights: W1[i, j] is the weight from input i to hidden unit j
W1 = np.array([${W1.map(row).join(', ')}])
b1 = np.array(${row(b1)})
W2 = np.array([[${num(W2[0])}], [${num(W2[1])}]])  # hidden unit j -> output
b2 = np.array([${num(b2)}])

def activation(z):
    return ${ACT[activation]}

def forward(X, W1, b1, W2, b2):
    h = activation(X @ W1 + b1)  # hidden layer: where the points land
    return 1 / (1 + np.exp(-(h @ W2 + b2)))[:, 0], h  # output: P(light is on)

p, h = forward(X, W1, b1, W2, b2)
print(f"your net: log loss = {log_loss(y, p):.4f}, correct = {((p > 0.5) == y).sum()} / 4")
print("hidden space (h1, h2):", h.round(3).tolist())
`;
	if (activation === 'step')
		return `${header}
# scikit-learn has no step activation (its gradient is 0 everywhere), so there is
# nothing to train here. Change the weights above and watch the numbers change.
gx, gy = np.meshgrid(np.linspace(-0.5, 1.5, 200), np.linspace(-0.5, 1.5, 200))
grid = np.c_[gx.ravel(), gy.ravel()]
plt.contourf(gx, gy, forward(grid, W1, b1, W2, b2)[0].reshape(gx.shape), levels=10, cmap="RdBu_r", alpha=0.3)
plt.scatter(X[:, 0], X[:, 1], c=y, cmap="coolwarm", edgecolor="k", s=80)
plt.xlabel("bottom switch x1")
plt.ylabel("top switch x2")
plt.show()
`;
	const solver =
		optimizer === 'adam'
			? `solver="adam", learning_rate_init=${num(learningRate)}`
			: `solver="sgd", momentum=0.0, learning_rate_init=${num(learningRate)}`;
	return `${header}
# The algorithm: the same 2-2-1 network, trained on all four points at once (full batch),
# starting from YOUR weights. Overriding _init_coef replaces the random start.
start = []

class FromYourWeights(MLPClassifier):
    def _init_coef(self, fan_in, fan_out, dtype=np.float64):
        W, b = start.pop(0)  # first the hidden layer, then the output layer
        return W.astype(dtype), b.astype(dtype)

start[:] = [(W1, b1), (W2, b2)]
clf = FromYourWeights(
    hidden_layer_sizes=(2,), activation="${activation}", ${solver},
    alpha=0.0, batch_size=4, shuffle=False,
    max_iter=${epochs}, tol=0.0, n_iter_no_change=${epochs + 1},
)
with warnings.catch_warnings():
    warnings.simplefilter("ignore", ConvergenceWarning)  # we stop after a fixed number of epochs
    clf.fit(X, y)

q = clf.predict_proba(X)[:, 1]
# loss_curve_[k] is the loss before update k + 1, so loss_curve_[0] is your net's loss
print(f"start: loss = {clf.loss_curve_[0]:.4f}")
print(f"after ${epochs} epochs: log loss = {log_loss(y, q):.4f}, correct = {((q > 0.5) == y).sum()} / 4")
print("P(light on) for the four points:", q.round(3).tolist())

gx, gy = np.meshgrid(np.linspace(-0.5, 1.5, 200), np.linspace(-0.5, 1.5, 200))
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 3.6))
ax1.contourf(gx, gy, clf.predict_proba(np.c_[gx.ravel(), gy.ravel()])[:, 1].reshape(gx.shape),
             levels=10, cmap="RdBu_r", alpha=0.3)
ax1.scatter(X[:, 0], X[:, 1], c=y, cmap="coolwarm", edgecolor="k", s=80)
ax1.set(xlabel="bottom switch x1", ylabel="top switch x2", title="decision region")
ax2.plot(clf.loss_curve_)
ax2.set(xlabel="epoch", ylabel="log loss", title="loss per epoch")
plt.tight_layout()
plt.show()
`;
};

export interface CircleParams {
	/** Your hidden units, each a line from a to b (metres); the unit is on to the left of a → b. */
	lines: [number, number][][];
	activation: 'logistic' | 'tanh' | 'relu';
	seed: number;
	/** The algorithm's random start (k hidden units), copied so that Python trains the same run. */
	start: Mlp;
	epochs: number;
	learningRate: number;
}

const pairs = (pts: { x1: number; x2: number }[]) => {
	const out: string[] = [];
	for (let i = 0; i < pts.length; i += 8)
		out.push(
			'    ' +
				pts
					.slice(i, i + 8)
					.map((p) => `(${num(p.x1, 1)}, ${num(p.x2, 1)})`)
					.join(', ') +
				','
		);
	return out.join('\n');
};
const full = (v: number) => String(v);
const fullRow = (r: number[]) => `[${r.map(full).join(', ')}]`;

export const pythonCircle = ({
	lines,
	activation,
	seed,
	start,
	epochs,
	learningRate
}: CircleParams) => {
	const k = lines.length;
	const [l1, l2] = start.layers;
	return `import warnings
import numpy as np
import matplotlib.pyplot as plt
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPClassifier

# Soil-moisture sensors on a 10 x 10 m lawn, in metres east and north of the sprinkler,
# which waters a circle of radius ${SPRINKLER_RADIUS} m: wet (1) inside, dry (0) outside.
X = np.array([
${pairs(sprinklerTrain)}
])
X_new = np.array([
${pairs(sprinklerTest)}
])
y = (np.hypot(X[:, 0], X[:, 1]) < ${SPRINKLER_RADIUS}).astype(int)
y_new = (np.hypot(X_new[:, 0], X_new[:, 1]) < ${SPRINKLER_RADIUS}).astype(int)

# Your ${k} hidden unit${k === 1 ? '' : 's'}: each a line from a to b, on (wet) to the left of a -> b
lines = [${lines.map((l) => `((${l[0].map((v) => num(v, 1)).join(', ')}), (${l[1].map((v) => num(v, 1)).join(', ')}))`).join(', ')}]
steep, out_w = ${HAND_STEEPNESS}, ${OUT_WEIGHT}
a = np.array([l[0] for l in lines], dtype=float)
d = np.array([l[1] for l in lines], dtype=float) - a
n = np.c_[-d[:, 1], d[:, 0]] / np.hypot(d[:, 0], d[:, 1])[:, None]  # left normal of a -> b
W1, b1 = steep * n.T, -steep * (n * a).sum(axis=1)
sigmoid = lambda z: 1 / (1 + np.exp(-z))

def your_net(X):
    h = sigmoid(X @ W1 + b1)  # one steep sigmoid per line
    return sigmoid(out_w * (h.sum(axis=1) - (len(lines) - 0.5)))  # AND: wet where all units are on

for name, A, t in [("training", X, y), ("new", X_new, y_new)]:
    print(f"your lines, {name} sensors right: {((your_net(A) > 0.5) == t).sum()} / {len(t)}")

# The algorithm: ${k} hidden unit${k === 1 ? '' : 's'} (${activation}), trained on all sensors at once (full batch)
# from random start ${seed} of the app. Overriding _init_coef replaces sklearn's own random start.
start = []

class FromStart(MLPClassifier):
    def _init_coef(self, fan_in, fan_out, dtype=np.float64):
        W, b = start.pop(0)  # first the hidden layer, then the output layer
        return np.array(W, dtype=dtype), np.array(b, dtype=dtype)

def train(units, W1_0, b1_0, W2_0, b2_0, activation="${activation}"):
    start[:] = [(W1_0, b1_0), (W2_0, b2_0)]
    clf = FromStart(
        hidden_layer_sizes=(units,), activation=activation, solver="adam",
        learning_rate_init=${num(learningRate)}, alpha=0.0, batch_size=len(X), shuffle=False,
        max_iter=${epochs}, tol=0.0, n_iter_no_change=${epochs + 1},
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)  # we stop after a fixed number of epochs
        return clf.fit(X, y)

clf = train(
    ${k},
    [${l1.W.map(fullRow).join(', ')}],
    ${fullRow(l1.b)},
    [${l2.W.map(fullRow).join(', ')}],
    ${fullRow(l2.b)},
)
print(f"algorithm, training sensors right: {(clf.predict(X) == y).sum()} / {len(y)}")
print(f"algorithm, new sensors right: {(clf.predict(X_new) == y_new).sum()} / {len(y_new)}")

# 1 to ${MAX_UNITS} hidden units, five sklearn random starts each (other starts than the app's)
for units in range(1, ${MAX_UNITS + 1}):
    accs = []
    for rs in range(5):
        m = MLPClassifier(hidden_layer_sizes=(units,), activation="${activation}", solver="adam",
                          learning_rate_init=${num(learningRate)}, batch_size=len(X), max_iter=${epochs},
                          tol=0.0, n_iter_no_change=${epochs + 1}, random_state=rs)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            m.fit(X, y)
        accs.append(m.score(X, y))
    print(units, "units: training accuracy", np.round(accs, 2).tolist())

gx, gy = np.meshgrid(np.linspace(-5, 5, 200), np.linspace(-5, 5, 200))
grid = np.c_[gx.ravel(), gy.ravel()]
fig, axes = plt.subplots(1, 2, figsize=(9, 4.4))
for ax, p, title in [(axes[0], your_net(grid), "your lines"),
                     (axes[1], clf.predict_proba(grid)[:, 1], "algorithm")]:
    ax.contourf(gx, gy, p.reshape(gx.shape), levels=10, cmap="RdBu_r", alpha=0.3)
    ax.scatter(X[:, 0], X[:, 1], c=y, cmap="coolwarm", edgecolor="k", s=25)
    ax.add_patch(plt.Circle((0, 0), ${SPRINKLER_RADIUS}, fill=False, ls="--"))
    ax.set(xlim=(-5, 5), ylim=(-5, 5), aspect="equal", title=title, xlabel="metres east")
plt.tight_layout()
plt.show()
`;
};

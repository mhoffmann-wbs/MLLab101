import type { Activation } from '#lib/ml/nn.ts';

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

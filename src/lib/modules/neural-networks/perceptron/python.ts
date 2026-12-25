import type { LabeledPoint } from '#lib/ml/types.ts';

export interface Params {
	fruit: LabeledPoint[];
	/** Your neuron: z = intercept + w1 · size + w2 · yellowness. */
	w1: number;
	w2: number;
	intercept: number;
	eta: number;
	maxEpochs: number;
	/** 'grams': weight (g) and yellowness; the start line is then given in raw units. */
	example?: 'size' | 'grams';
	/** Grams: train on standardised features. */
	scaled?: boolean;
}

const num = (v: number, d: number) => Number(v.toFixed(d));

export const python = (p: Params) => (p.example === 'grams' ? pythonGrams(p) : pythonSize(p));

const pythonGrams = ({
	fruit,
	w1,
	w2,
	intercept,
	eta,
	maxEpochs,
	scaled
}: Params) => `import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import Perceptron
from sklearn.preprocessing import StandardScaler

# The fruit shown above: weight (g) and yellowness (0-10); 0 = lime, 1 = lemon
X = np.array([
${fruit.map((p) => `    [${p.x1}, ${p.x2}]`).join(',\n')},
])
y = np.array([${fruit.map((p) => p.label).join(', ')}])

# Standardise: (value - mean) / sd, with the population sd
scaler = StandardScaler().fit(X)
Z = scaler.transform(X)
print("means:", scaler.mean_.round(2), "sds:", scaler.scale_.round(2))

# Your line in raw units: z = b + w1 * weight + w2 * yellowness
w_raw = np.array([${num(w1, 8)}, ${num(w2, 8)}])
b_raw = ${num(intercept, 8)}
# The same line for standardised inputs: w * sd, and b + w . mean
w_std = w_raw * scaler.scale_
b_std = b_raw + w_raw @ scaler.mean_


def last_update(X, y, w, b, eta, max_epochs):
    """The perceptron rule in data order: the epoch of the last update (None if it never stops)."""
    w1, w2 = w
    for epoch in range(1, max_epochs + 1):
        updated = False
        for (x1, x2), label in zip(X.tolist(), y.tolist()):
            s = 1 if label == 1 else -1
            if s * (b + (w1 * x1 + w2 * x2)) <= 0:
                w1, w2, b = w1 + eta * s * x1, w2 + eta * s * x2, b + eta * s
                updated = True
        if not updated:
            return epoch - 1
    return None


eta = ${eta}
print("raw grams:    last update in epoch", last_update(X, y, w_raw, b_raw, eta, ${maxEpochs}))
print("standardised: last update in epoch", last_update(Z, y, w_std, b_std, eta, ${maxEpochs}))

# scikit-learn's Perceptron applies the same rule (shuffle=False keeps the data order)
${
	scaled
		? `Xm, w0, b0 = Z, w_std, b_std  # standardised; use X, w_raw, b_raw for raw grams`
		: `Xm, w0, b0 = X, w_raw, b_raw  # raw grams; use Z, w_std, b_std for standardised`
}
model = Perceptron(eta0=eta, shuffle=False, tol=None, penalty=None, max_iter=${maxEpochs})
model.fit(Xm, y, coef_init=w0, intercept_init=[b0])
print("misclassified:", int((model.predict(Xm) != y).sum()))
print("weights:", model.coef_[0].round(3), "intercept:", model.intercept_[0].round(3))

# Back to raw units for the plot${scaled ? ': w / sd, and b - (w / sd) . mean' : ''}
w_fit, b_fit = model.coef_[0], model.intercept_[0]
${
	scaled
		? `w_fit, b_fit = w_fit / scaler.scale_, b_fit - (w_fit / scaler.scale_) @ scaler.mean_
`
		: ''
}grams = np.linspace(30, 180, 50)
for w, b, style, label in [(w_raw, b_raw, "g--", "your line"), (w_fit, b_fit, "k-", "perceptron")]:
    if abs(w[1]) > 1e-12:
        plt.plot(grams, -(b + w[0] * grams) / w[1], style, label=label)
plt.scatter(X[:, 0], X[:, 1], c=y, cmap="coolwarm", edgecolor="white")
plt.xlim(30, 180)
plt.ylim(0, 10)
plt.xlabel("weight (g)")
plt.ylabel("yellowness (0-10)")
plt.legend()
plt.show()`;

const pythonSize = ({ fruit, w1, w2, intercept, eta, maxEpochs }: Params) => `import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import Perceptron

# The fruit shown above: size (cm) and yellowness (0-10); 0 = lime, 1 = lemon
X = np.array([
${fruit.map((p) => `    [${p.x1}, ${p.x2}]`).join(',\n')},
])
y = np.array([${fruit.map((p) => p.label).join(', ')}])

# Your neuron: it fires (outputs 1) when z = b + w1 * size + w2 * yellowness > 0
w = np.array([${num(w1, 4)}, ${num(w2, 4)}])
b = ${num(intercept, 4)}
print("your neuron:  misclassified =", int(((b + X @ w > 0).astype(int) != y).sum()))

# The perceptron rule, started from your weights: visit the samples in the given order and,
# for every one on the wrong side, w <- w + eta * s * x and b <- b + eta * s (s = +1 or -1).
# shuffle=False and tol=None make every epoch a plain pass in data order, as in the app.
model = Perceptron(eta0=${eta}, shuffle=False, tol=None, penalty=None, max_iter=${maxEpochs})
model.fit(X, y, coef_init=w, intercept_init=[b])
wrong = int((model.predict(X) != y).sum())
print("perceptron:   misclassified =", wrong)
print("weights:", model.coef_[0].round(3), "intercept:", model.intercept_[0].round(3))

# Both lines: z = 0  <=>  x2 = -(b + w1 * x1) / w2
def draw_line(w, b, style, label):
    """The line z = b + w[0] * x1 + w[1] * x2 = 0 (vertical when w[1] is 0)."""
    if abs(w[1]) > 1e-12:
        x1 = np.linspace(2, 10, 50)
        plt.plot(x1, -(b + w[0] * x1) / w[1], style, label=label)
    elif abs(w[0]) > 1e-12:
        plt.axvline(-b / w[0], linestyle=style[1:] or "-", color=style[0], label=label)


draw_line(w, b, "g--", "your line")
draw_line(model.coef_[0], model.intercept_[0], "k-", "perceptron")
plt.scatter(X[:, 0], X[:, 1], c=y, cmap="coolwarm", edgecolor="white")
plt.xlim(2, 10)
plt.ylim(0, 10)
plt.xlabel("size (cm)")
plt.ylabel("yellowness (0-10)")
plt.legend()
plt.show()`;

import type { LabeledPoint } from '#lib/ml/types.ts';

export interface Params {
	fruit: LabeledPoint[];
	/** Your neuron: z = intercept + w1 · size + w2 · yellowness. */
	w1: number;
	w2: number;
	intercept: number;
	eta: number;
	maxEpochs: number;
}

const num = (v: number, d: number) => Number(v.toFixed(d));

export const python = ({ fruit, w1, w2, intercept, eta, maxEpochs }: Params) => `import numpy as np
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

import type { Leaf } from '#lib/data/classes.ts';

export interface Params {
	leaves: Leaf[];
	/** Your model: P(variety B) = sigmoid(intercept + w1 · length + w2 · width). */
	w1: number;
	w2: number;
	intercept: number;
}

const num = (v: number, d: number) => Number(v.toFixed(d));

export const python = ({ leaves, w1, w2, intercept }: Params) => `import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss

# The leaves shown above: length and width (cm); 0 = variety A, 1 = variety B
X = np.array([
${leaves.map((p) => `    [${p.x1}, ${p.x2}]`).join(',\n')},
])
y = np.array([${leaves.map((p) => p.label).join(', ')}])

# Your model: P(B) = sigmoid(intercept + w1 * length + w2 * width)
w = np.array([${num(w1, 4)}, ${num(w2, 4)}])
b = ${num(intercept, 4)}
your_p = 1 / (1 + np.exp(-(b + X @ w)))
print(f"your model:   log loss = {log_loss(y, your_p):.3f}, accuracy = {accuracy_score(y, your_p > 0.5):.0%}")

# The algorithm's model. C=1e6 means a practically unpenalised fit (plain log loss).
# (scikit-learn 1.10+ may warn that C is deprecated in favour of alpha = 1/C; the result is the same.)
model = LogisticRegression(C=1e6, max_iter=10_000).fit(X, y)
p = model.predict_proba(X)[:, 1]
print(f"fitted model: log loss = {log_loss(y, p):.3f}, accuracy = {accuracy_score(y, p > 0.5):.0%}")
print("weights:", model.coef_[0].round(3), "intercept:", model.intercept_[0].round(3))

# Shade P(B) from the fitted model and draw both decision boundaries
gx, gy = np.meshgrid(np.linspace(0, 10, 200), np.linspace(0, 8, 160))
grid = np.c_[gx.ravel(), gy.ravel()]
plt.contourf(gx, gy, model.predict_proba(grid)[:, 1].reshape(gx.shape), levels=10, cmap="RdBu_r", alpha=0.3)
plt.contour(gx, gy, model.decision_function(grid).reshape(gx.shape), levels=[0], colors="k")
plt.contour(gx, gy, (b + grid @ w).reshape(gx.shape), levels=[0], colors="g", linestyles="--")
plt.scatter(X[:, 0], X[:, 1], c=y, cmap="coolwarm", edgecolor="white")
plt.xlabel("leaf length (cm)")
plt.ylabel("leaf width (cm)")
plt.show()
`;

export interface ParamsThree {
	leaves: Leaf[];
	/** Your model: one score per variety, z_k = intercepts[k] + weights[k] · [length, width]. */
	model: { weights: number[][]; intercepts: number[] };
}

export const pythonThree = ({ leaves, model }: ParamsThree) => `import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss

# The leaves shown above: length and width (cm); 0 = variety A, 1 = B, 2 = C
X = np.array([
${leaves.map((p) => `    [${p.x1}, ${p.x2}]`).join(',\n')},
])
y = np.array([${leaves.map((p) => p.label).join(', ')}])

def softmax(z):
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)

# Your model: one score per variety, z = b + W @ [length, width]
W = np.array([${model.weights.map((w) => `[${w.map((v) => num(v, 4)).join(', ')}]`).join(', ')}])
b = np.array([${model.intercepts.map((v) => num(v, 4)).join(', ')}])
your_p = softmax(X @ W.T + b)
print(f"your model:   log loss = {log_loss(y, your_p):.3f}, accuracy = {accuracy_score(y, your_p.argmax(1)):.0%}")

# The algorithm's model: with three classes LogisticRegression fits one score per class (softmax).
# C=1e6 means a practically unpenalised fit.
model = LogisticRegression(C=1e6, max_iter=10_000).fit(X, y)
p = model.predict_proba(X)
print(f"fitted model: log loss = {log_loss(y, p):.3f}, accuracy = {accuracy_score(y, p.argmax(1)):.0%}")
print("weights (one row per variety):")
print(model.coef_.round(2))
print("intercepts:", model.intercept_.round(2))

# Shade the most probable variety and draw the boundaries
gx, gy = np.meshgrid(np.linspace(0, 10, 200), np.linspace(0, 8, 160))
grid = np.c_[gx.ravel(), gy.ravel()]
pred = model.predict(grid).reshape(gx.shape)
plt.contourf(gx, gy, pred, levels=[-0.5, 0.5, 1.5, 2.5], colors=["tab:blue", "tab:orange", "tab:green"], alpha=0.2)
for k in range(3):
    plt.contour(gx, gy, (pred == k).astype(float), levels=[0.5], colors="k", linewidths=1)
plt.scatter(X[:, 0], X[:, 1], c=np.array(["tab:blue", "tab:orange", "tab:green"])[y], edgecolor="white")
plt.xlabel("leaf length (cm)")
plt.ylabel("leaf width (cm)")
plt.show()
`;

import type { LabeledPoint } from '#lib/ml/types.ts';

export interface Params {
	points: LabeledPoint[];
	/** Penalty C for margin violations (a large C approximates the hard margin). */
	C: number;
	/** Your band as a linear model: f(x) = intercept + w1 · sweetness + w2 · bitterness. */
	w1: number;
	w2: number;
	intercept: number;
	outlier: boolean;
}

const num = (v: number, d: number) => Number(v.toFixed(d));

export const python = ({ points, C, w1, w2, intercept, outlier }: Params) => `import numpy as np
import matplotlib.pyplot as plt
from sklearn.svm import SVC

# The coffees shown above: sweetness and bitterness (0-10); 0 = morning blend, 1 = espresso blend
X = np.array([
${points.map((p) => `    [${p.x1}, ${p.x2}]`).join(',\n')},
])
y = np.array([${points.map((p) => p.label).join(', ')}])
${outlier ? '# The last row is the awkward espresso sample that tastes like the morning blend.\n' : ''}C = ${num(C, 4)}

def objective(w, b):
    """Soft-margin objective: 0.5 * ||w||^2 + C * sum of hinge losses."""
    margins = (2 * y - 1) * (X @ w + b)        # y * f(x) with y in {-1, +1}
    return 0.5 * w @ w + C * np.maximum(0, 1 - margins).sum(), (margins < 1).sum()

# The algorithm's band
model = SVC(kernel="linear", C=C).fit(X, y)
w, b = model.coef_[0], model.intercept_[0]
print("weights:", w.round(3), "intercept:", b.round(3))
print("margin width 2/||w||:", round(2 / np.linalg.norm(w), 3))
print("support vectors (row numbers):", model.support_)
obj, inside = objective(w, b)
print(f"fitted band: objective = {obj:.3f}, points on or inside the band = {inside}")

# Your band: f(x) = b + w . x, with ||w|| = 2 / width
w_you, b_you = np.array([${num(w1, 4)}, ${num(w2, 4)}]), ${num(intercept, 4)}
obj, inside = objective(w_you, b_you)
print("your margin width:", round(2 / np.linalg.norm(w_you), 3))
print(f"your band:   objective = {obj:.3f}, points on or inside the band = {inside}")

# Centre line and margin lines (f = -1, 0, +1) of both bands
gx, gy = np.meshgrid(np.linspace(0, 10, 200), np.linspace(0, 10, 200))
grid = np.c_[gx.ravel(), gy.ravel()]
plt.contour(gx, gy, model.decision_function(grid).reshape(gx.shape),
            levels=[-1, 0, 1], colors="darkorange", linestyles=["--", "-", "--"])
plt.contour(gx, gy, (grid @ w_you + b_you).reshape(gx.shape),
            levels=[-1, 0, 1], colors="g", linestyles=["--", "-", "--"], alpha=0.6)
plt.scatter(X[:, 0], X[:, 1], c=y, cmap="coolwarm", edgecolor="white")
plt.scatter(*model.support_vectors_.T, s=200, facecolors="none", edgecolors="k")
plt.xlabel("sweetness")
plt.ylabel("bitterness")
plt.show()
`;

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

export interface KernelParams {
	train: LabeledPoint[];
	test: LabeledPoint[];
	gamma: number;
	C: number;
	/** The γ values of the Algorithm mode's sweep. */
	gammas: number[];
}

const rows = (pts: LabeledPoint[]) => pts.map((p) => `    [${p.x1}, ${p.x2}]`).join(',\n');
const labels = (pts: LabeledPoint[]) => `[${pts.map((p) => p.label).join(', ')}]`;

export const pythonKernel = ({ train, test, gamma, C, gammas }: KernelParams) => `import numpy as np
import matplotlib.pyplot as plt
from sklearn.svm import SVC

# Two interleaving half moons: 80 training points and 100 test points
X_train = np.array([
${rows(train)},
])
y_train = np.array(${labels(train)})
X_test = np.array([
${rows(test)},
])
y_test = np.array(${labels(test)})

# Your settings
gamma, C = ${num(gamma, 4)}, ${num(C, 4)}
model = SVC(kernel="rbf", gamma=gamma, C=C).fit(X_train, y_train)
print(f"train accuracy: {model.score(X_train, y_train):.3f}")
print(f"test accuracy:  {model.score(X_test, y_test):.3f}")
print("support vectors:", len(model.support_))

# The algorithm's sweep: every gamma at your C
gammas = np.array([${gammas.map((g) => num(g, 4)).join(', ')}])
train_acc, test_acc = [], []
for g in gammas:
    m = SVC(kernel="rbf", gamma=g, C=C).fit(X_train, y_train)
    train_acc.append(m.score(X_train, y_train))
    test_acc.append(m.score(X_test, y_test))
best = int(np.argmax(test_acc))
print(f"best gamma on the test set at C = {C}: {gammas[best]} ({test_acc[best]:.3f})")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
# Decision region, boundary (f = 0) and margin lines (f = -1, +1) of your model
gx, gy = np.meshgrid(np.linspace(-2, 3, 250), np.linspace(-1.5, 2, 200))
f = model.decision_function(np.c_[gx.ravel(), gy.ravel()]).reshape(gx.shape)
ax1.contourf(gx, gy, f > 0, cmap="coolwarm", alpha=0.25)
ax1.contour(gx, gy, f, levels=[-1, 0, 1], colors="k", linestyles=["--", "-", "--"])
ax1.scatter(*X_train.T, c=y_train, cmap="coolwarm", edgecolor="white")
ax1.scatter(*model.support_vectors_.T, s=120, facecolors="none", edgecolors="k")
ax1.set(xlabel="x1", ylabel="x2", title=f"gamma = {gamma}, C = {C}")
# Validation curve: train and test accuracy over gamma
ax2.semilogx(gammas, train_acc, "--", label="train")
ax2.semilogx(gammas, test_acc, label="test")
ax2.axvline(gamma, color="g", alpha=0.6)
ax2.set(xlabel="gamma", ylabel="accuracy")
ax2.legend()
plt.show()
`;

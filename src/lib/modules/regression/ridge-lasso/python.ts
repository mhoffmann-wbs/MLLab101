export interface Params {
	sizes: number[];
	distances: number[];
	rents: number[];
	penalty: 'ridge' | 'lasso';
	/** scikit-learn alpha equivalent to the current budget (0 = no shrinkage, Infinity = all weights zero). */
	alpha: number;
	budget: number;
}

const alphaText = (a: number) =>
	!Number.isFinite(a) ? '1e6' : a <= 0 ? '0.001' : Number(a.toPrecision(5)).toString();

export const python = ({
	sizes,
	distances,
	rents,
	penalty,
	alpha,
	budget
}: Params) => `import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.preprocessing import StandardScaler

# The apartments shown above: living area (m²), distance to the centre (km), monthly rent (€)
size = np.array([${sizes.join(', ')}])
distance = np.array([${distances.join(', ')}])
rent = np.array([${rents.join(', ')}])

# Standardise the features: each weight then means "€ per standard deviation"
X = StandardScaler().fit_transform(np.column_stack([size, distance]))
names = ["size", "distance"]

ols = LinearRegression().fit(X, rent)
print("no budget:", {n: round(float(w), 1) for n, w in zip(names, ols.coef_)})

# The budget ${Math.round(budget)} on the current ${penalty === 'ridge' ? 'ridge' : 'lasso'} norm corresponds to this alpha
# (Ridge and Lasso scale alpha differently, so the numbers are not comparable):
alpha = ${alphaText(alpha)}
model = ${penalty === 'ridge' ? 'Ridge' : 'Lasso'}(alpha=alpha).fit(X, rent)
print("${penalty === 'ridge' ? 'Ridge' : 'Lasso'}:    ", {n: round(float(w), 1) for n, w in zip(names, model.coef_)})
print(f"sum |w| = {np.abs(model.coef_).sum():.1f}   norm w = {np.linalg.norm(model.coef_):.1f}")

# Coefficient paths: fit again for many alphas and watch the weights shrink
ridge_alphas = np.logspace(-1, 4, 60)
lasso_alphas = np.logspace(-2, 3, 60)
ridge_w = np.array([Ridge(alpha=a).fit(X, rent).coef_ for a in ridge_alphas])
lasso_w = np.array([Lasso(alpha=a, max_iter=10000).fit(X, rent).coef_ for a in lasso_alphas])

fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), sharey=True)
for ax, alphas, w, title in [
    (axes[0], ridge_alphas, ridge_w, "Ridge"),
    (axes[1], lasso_alphas, lasso_w, "Lasso"),
]:
    for j, name in enumerate(names):
        ax.plot(alphas, w[:, j], label=name)
    ax.set_xscale("log")
    ax.set_xlabel("alpha")
    ax.set_title(title)
    ax.axhline(0, color="gray", linewidth=0.5)
axes[0].set_ylabel("weight (€ per std. dev.)")
axes[0].legend()
plt.tight_layout()
plt.show()
`;

export interface ParamsFive {
	/** One row per apartment: size, distance, rooms, floor, house number, rent. */
	rows: number[][];
	penalty: 'ridge' | 'lasso';
	alpha: number;
	budget: number;
}

export const pythonFive = ({ rows, penalty, alpha, budget }: ParamsFive) => {
	const model = penalty === 'ridge' ? 'Ridge' : 'Lasso';
	return `import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.preprocessing import StandardScaler

# The 40 apartments shown above:
# size (m²), distance (km), rooms, floor, house number, monthly rent (€)
data = np.array([
${rows.map((r) => `    [${r.join(', ')}],`).join('\n')}
])
names = ["size", "distance", "rooms", "floor", "house number"]
X = StandardScaler().fit_transform(data[:, :5])
rent = data[:, 5]

ols = LinearRegression().fit(X, rent)
print("no budget:", {n: round(float(w), 1) for n, w in zip(names, ols.coef_)})

# The budget ${Math.round(budget)} on the current ${penalty} norm corresponds to this alpha:
alpha = ${alphaText(alpha)}
model = ${model}(alpha=alpha).fit(X, rent)
print("${model}:    ", {n: round(float(w), 1) for n, w in zip(names, model.coef_)})
print("exactly 0:", [n for n, w in zip(names, model.coef_) if w == 0])

# Lasso path: refit for many alphas and plot each weight against the budget sum |w|
alphas = np.logspace(-2, 3, 150)
W = np.array([Lasso(alpha=a, max_iter=10000).fit(X, rent).coef_ for a in alphas])
budgets = np.abs(W).sum(axis=1)
for j, name in enumerate(names):
    entry = budgets[W[:, j] != 0].min()
    print(f"{name:>12} enters at budget {entry:.0f}")
    plt.plot(budgets, W[:, j], label=name)
plt.axhline(0, color="gray", linewidth=0.5)
plt.xlabel("budget  sum |w|")
plt.ylabel("weight (€ per std. dev.)")
plt.legend()
plt.tight_layout()
plt.show()
`;
};

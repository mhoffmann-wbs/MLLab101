export interface Params {
	size: number[];
	/** Distance to the centre in `unit`. */
	distance: number[];
	unit: 'km' | 'm';
	rent: number[];
	/** Your factor for the distance column in its unit. */
	s: number;
	/** Index of the query flat. */
	query: number;
}

export const python = ({ size, distance, unit, rent, s, query }: Params) => `import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler

# The 40 flats shown above: size (m²), distance to the centre (${unit}), rent (€)
size = [${size.join(', ')}]
distance = [${distance.join(', ')}]
rent = [${rent.join(', ')}]
X = np.column_stack([size, distance])
y = np.array(rent)

def loo_rmse(model, X):
    """Each flat is predicted from the other 39 (leave-one-out)."""
    pred = cross_val_predict(model, X, y, cv=LeaveOneOut())
    return np.sqrt(np.mean((pred - y) ** 2))

knn = KNeighborsRegressor(n_neighbors=5)

# Your choice: multiply the distance column by s (1 ${unit} counts as s m²)
s = ${s}
print(f"your s = {s:g}:        {loo_rmse(knn, X * [1, s]):.1f} €")
print(f"raw columns (s = 1):  {loo_rmse(knn, X):.1f} €")
# The scalers here are fitted on all 40 flats, as in the chart above
print(f"StandardScaler:       {loo_rmse(knn, StandardScaler().fit_transform(X)):.1f} €")
print(f"MinMaxScaler:         {loo_rmse(knn, MinMaxScaler().fit_transform(X)):.1f} €")
# Strictly, the scaler belongs inside the pipeline so that each fold fits it on its own training rows
print(f"StandardScaler (pipeline): {loo_rmse(make_pipeline(StandardScaler(), knn), X):.1f} €")

# StandardScaler is the same as one particular s: the ratio of the standard deviations
print(f"sd(size) / sd(distance) = {X[:, 0].std() / X[:, 1].std():.3g}")

# The flat you clicked: its 5 nearest neighbours under your s
i = ${query}
scaled = X * [1, s]
model = knn.fit(np.delete(scaled, i, axis=0), np.delete(y, i))
dist, idx = model.kneighbors(scaled[[i]])
idx = np.where(idx[0] >= i, idx[0] + 1, idx[0])  # indices in the full table
print(f"flat {i}: {size[i]} m², {distance[i]} ${unit}, rent {rent[i]} €")
print("neighbours:", idx.tolist(), "rents:", y[idx].tolist())
print(f"prediction: {y[idx].mean():.0f} €")

# Gradient descent needs scaled features too: the largest stable learning rate
# is 2 / (largest eigenvalue of the Hessian (2/n) A'A), with A = [1, features]
def max_lr(F):
    A = np.column_stack([np.ones(len(F)), F])
    return 2 / np.linalg.eigvalsh(2 / len(F) * A.T @ A).max()
${unit === 'm' ? '\n# The descent above uses the distance in km\nX = X / [1, 1000]\n' : ''}
Z = StandardScaler().fit_transform(X)
print(f"max stable learning rate, raw:          {max_lr(X):.2e}")
print(f"max stable learning rate, standardised: {max_lr(Z):.2f}")
ols = LinearRegression().fit(X, y)
print("OLS:", ols.coef_.round(2), round(ols.intercept_, 1))
`;

export interface ScalerParams {
	/** The incomes shown in the gallery, in k€. */
	income: number[];
	/** The income followed through the scalers. */
	probe: number;
	qOutput: 'uniform' | 'normal';
	pMethod: 'yeo-johnson' | 'box-cox';
}

export const scalerPython = ({
	income,
	probe,
	qOutput,
	pMethod
}: ScalerParams) => `import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import (MinMaxScaler, PowerTransformer, QuantileTransformer,
                                   RobustScaler, StandardScaler)

# The ${income.length} yearly household incomes shown above (k€), as one column
income = [${income.join(', ')}]
X = np.array(income).reshape(-1, 1)

scalers = {
    "StandardScaler": StandardScaler(),
    "MinMaxScaler": MinMaxScaler(),
    "RobustScaler": RobustScaler(),  # quantile_range=(25, 75)
    "QuantileTransformer": QuantileTransformer(output_distribution="${qOutput}"),
    "PowerTransformer": PowerTransformer(method="${pMethod}"),  # standardize=True
}

probe = ${probe}  # the income you follow through the scalers
fig, axes = plt.subplots(2, 3, figsize=(11, 6))
axes[0, 0].hist(income, bins=40)
axes[0, 0].set_title("raw incomes (k€)")
for ax, (name, scaler) in zip(axes.flat[1:], scalers.items()):
    Z = scaler.fit_transform(X).ravel()
    z = scaler.transform([[probe]])[0, 0]
    print(f"{name:20s} {probe} k€ -> {z:6.2f}   median {np.median(Z):5.2f}  "
          f"IQR {np.subtract(*np.percentile(Z, [75, 25])):5.2f}  min {Z.min():6.2f}  max {Z.max():6.2f}")
    ax.hist(Z, bins=40, color="tab:orange")
    ax.axvline(z, color="k", ls="--")
    ax.set_title(name)

print("fitted λ of the PowerTransformer:", scalers["PowerTransformer"].lambdas_.round(3))
plt.tight_layout()
plt.show()
`;

export interface KMeansScalingParams {
	flats: { size: number; distance: number; area: number }[];
	/** Your multiplier of the distance column (m² per km). */
	s: number;
}

export const kmeansScalingPython = ({ flats, s }: KMeansScalingParams) => `import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler

# The ${flats.length} flats shown above: size (m²), distance to the centre (km)
X = np.array([${flats.map((f) => `[${f.size}, ${f.distance}]`).join(', ')}])
area = np.array(${JSON.stringify(flats.map((f) => f.area))})  # 0 = centre, 1 = suburb (K-Means never sees it)

def agreement(model, Z):
    labels = model.fit_predict(Z)
    return round(adjusted_rand_score(area, labels), 2)

kmeans = KMeans(n_clusters=2, n_init=50, random_state=0)
s = ${s}  # your multiplier of the distance column
print("distance in km (s = 1):  ", agreement(kmeans, X))
print("distance in m (s = 1000):", agreement(kmeans, X * [1, 1000]))
print(f"your s = {s}:", " " * 9, agreement(kmeans, X * [1, s]))
print("StandardScaler:          ", agreement(make_pipeline(StandardScaler(), kmeans), X))
print("MinMaxScaler:            ", agreement(make_pipeline(MinMaxScaler(), kmeans), X))

# StandardScaler is the same as one particular s: the ratio of the standard deviations
print("StandardScaler's s =", round(X[:, 0].std() / X[:, 1].std(), 2))

# Agreement for every s on a log grid
grid = np.logspace(-1, 3, 81)
curve = [agreement(kmeans, X * [1, g]) for g in grid]

fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4))
labels = kmeans.fit_predict(X * [1, s])
left.scatter(X[:, 0], X[:, 1], c=labels, cmap="coolwarm")
left.set_xlabel("size (m²)")
left.set_ylabel("distance to the centre (km)")
left.set_title(f"K-Means with the distance times {s}")
right.semilogx(grid, curve)
right.axvline(s, color="green")
right.set_xlabel("s (m² per km)")
right.set_ylabel("adjusted Rand index")
plt.tight_layout()
plt.show()
`;

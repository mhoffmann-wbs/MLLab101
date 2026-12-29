export interface Params {
	size: number[];
	distance: number[];
	rent: number[];
	/** The chosen measure as sklearn keyword arguments, e.g. { metric: 'minkowski', p: 3 }. */
	kw: { metric: string; p?: number };
	/** Index of the query flat. */
	query: number;
	/** Your picked neighbours (indices); empty in Algorithm mode. */
	picks: number[];
}

const pyKw = (kw: Params['kw']) =>
	kw.p === undefined ? `metric="${kw.metric}"` : `metric="${kw.metric}", p=${kw.p}`;

export const python = ({ size, distance, rent, kw, query, picks }: Params) => `import numpy as np
from sklearn.metrics import pairwise_distances
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler

# The 40 flats shown above: size (m²), distance to the centre (km), rent (€)
size = [${size.join(', ')}]
distance = [${distance.join(', ')}]
rent = [${rent.join(', ')}]
# Scale first: every measure compares raw differences, so the units would decide otherwise
X = StandardScaler().fit_transform(np.column_stack([size, distance]))
y = np.array(rent)

# Leave-one-out error of 5-NN under each measure: each flat predicted from the other 39
measures = {
    "euclidean": dict(metric="euclidean"),
    "manhattan": dict(metric="manhattan"),
    "chebyshev": dict(metric="chebyshev"),
    "minkowski, p=${kw.p ?? 3}": dict(metric="minkowski", p=${kw.p ?? 3}),
    "cosine": dict(metric="cosine"),
}
for name, kw in measures.items():
    pred = cross_val_predict(KNeighborsRegressor(n_neighbors=5, **kw), X, y, cv=LeaveOneOut())
    print(f"{name:16s} {np.sqrt(np.mean((pred - y) ** 2)):6.1f} €")

# The query flat (row ${query}) and its 5 nearest under your measure
i = ${query}
others = np.delete(np.arange(len(X)), i)
d = pairwise_distances(X[[i]], X[others], ${pyKw(kw)})[0]
nearest = np.argsort(d, kind="stable")[:5]
print("5 nearest rows:", others[nearest].tolist())
print("distances:", d[nearest].round(3).tolist(), "total:", round(d[nearest].sum(), 3))
print(f"prediction: {y[others[nearest]].mean():.0f} €, actual: {y[i]} €")
${
	picks.length
		? `
# Your picks and their total distance
picks = [${picks.join(', ')}]
mine = pairwise_distances(X[[i]], X[picks], ${pyKw(kw)})[0]
print("your picks:", picks, "total:", round(mine.sum(), 3))
`
		: ''
}`;

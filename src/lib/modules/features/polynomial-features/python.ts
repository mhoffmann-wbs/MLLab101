export interface Params {
	temps: number[];
	weekends: number[];
	rentals: number[];
	trainSize: number;
	/** Exponents [of t, of w] of the columns you switched on. */
	yours: number[][];
	/** Settings of the algorithm part. */
	degree: number;
	interactionOnly: boolean;
}

const term = (name: string, e: number) => (e === 0 ? null : e === 1 ? name : `${name}**${e}`);
const expr = (pw: number[]) => [term('t', pw[0]), term('w', pw[1])].filter(Boolean).join(' * ');

export const python = ({
	temps,
	weekends,
	rentals,
	trainSize,
	yours,
	degree,
	interactionOnly
}: Params) => `import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures

# The 60 hours shown above: temperature (°C), weekend (0/1), bike rentals
t = np.array([${temps.join(', ')}])
w = np.array([${weekends.join(', ')}])
y = np.array([${rentals.join(', ')}])
n_train = ${trainSize}  # the first ${trainSize} hours train, the rest is the test set

def rmse(a, b):
    return np.sqrt(np.mean((a - b) ** 2))

def report(name, X):
    model = LinearRegression().fit(X[:n_train], y[:n_train])
    train = rmse(y[:n_train], model.predict(X[:n_train]))
    test = rmse(y[n_train:], model.predict(X[n_train:]))
    print(f"{name}: train RMSE = {train:.1f}, test RMSE = {test:.1f}")
    return model

# Your columns: any column built from t and w is just another input
X_yours = ${
	yours.length
		? `np.column_stack([${yours.map(expr).join(', ')}])`
		: 'np.zeros((len(t), 1))  # no columns: the model predicts the mean'
}
report("your columns", X_yours)

# The algorithm: PolynomialFeatures builds every column up to a degree
poly = PolynomialFeatures(degree=${degree}, interaction_only=${interactionOnly ? 'True' : 'False'}, include_bias=False)
X_poly = poly.fit_transform(np.column_stack([t, w]))
print(poly.get_feature_names_out(["t", "w"]))
report("PolynomialFeatures", X_poly)
`;

export interface Params {
	speeds: number[];
	consumptions: number[];
	mode: 'manual' | 'model';
	degree: number;
	/** Indices of the cars in your test set (You mode). */
	testIdx: number[];
	/** Number of folds (Algorithm mode). */
	k: number;
}

const HEAD = ({ speeds, consumptions, degree }: Params) => `import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import mean_squared_error

# The 30 cars shown above: speed (km/h) and consumption (l/100 km)
speed = np.array([${speeds.join(', ')}])
consumption = np.array([${consumptions.join(', ')}])
u = (speed - 80) / 50          # the polynomial works on u in [-1, 1]
X = u.reshape(-1, 1)
y = consumption

degree = ${degree}
model = make_pipeline(PolynomialFeatures(degree, include_bias=False), LinearRegression())

# The true error is only known because these data are synthetic:
# consumption = 4.2 + 0.0009 (speed - 65)^2 + noise with sd 0.35.
# It is the expected squared error of the model fitted on all 30 cars on new cars.
def true_error(fitted):
    grid = 30 + (np.arange(2000) + 0.5) * 100 / 2000
    truth = 4.2 + 0.0009 * (grid - 65) ** 2
    pred = fitted.predict(((grid - 80) / 50).reshape(-1, 1))
    return 0.35 ** 2 + np.mean((pred - truth) ** 2)

full = model.fit(X, y)
target = true_error(full)
print(f"training MSE on all 30 cars: {mean_squared_error(y, full.predict(X)):.3f}")
print(f"true error on new cars:      {target:.3f}")
`;

export const python = (p: Params) =>
	p.mode === 'manual'
		? `${HEAD(p)}
# Your split: these cars are the test set, the others are the training set
test_idx = [${p.testIdx.join(', ')}]
is_test = np.zeros(len(y), dtype=bool)
is_test[test_idx] = True

fitted = model.fit(X[~is_test], y[~is_test])
train_mse = mean_squared_error(y[~is_test], fitted.predict(X[~is_test]))
test_mse = mean_squared_error(y[is_test], fitted.predict(X[is_test]))
print(f"your split: {is_test.sum()} test cars, {(~is_test).sum()} training cars")
print(f"  training MSE = {train_mse:.3f}")
print(f"  test MSE     = {test_mse:.3f}  (your estimate of the true error)")
print(f"  distance from the true error = {abs(test_mse - target):.3f}")
`
		: `${HEAD(p)}
# K-fold cross-validation: every car is in the test set exactly once
k = ${p.k}
cv = KFold(n_splits=k)           # consecutive blocks, no shuffling
scores = -cross_val_score(model, X, y, cv=cv, scoring="neg_mean_squared_error")

for i, s in enumerate(scores, start=1):
    print(f"fold {i:2d}: MSE = {s:.3f}")
print(f"{k}-fold CV estimate: {scores.mean():.3f} ± {np.std(scores):.3f}")
print(f"distance from the true error = {abs(scores.mean() - target):.3f}")
`;

/** Second example: choosing the degree from one split (You) or by K-fold CV over all degrees (Algorithm). */
export const pythonDegree = (p: Params) => {
	const head = `import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, validation_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import mean_squared_error

# The 30 cars shown above: speed (km/h) and consumption (l/100 km)
speed = np.array([${p.speeds.join(', ')}])
consumption = np.array([${p.consumptions.join(', ')}])
X = ((speed - 80) / 50).reshape(-1, 1)   # the polynomial works on u in [-1, 1]
y = consumption
degrees = np.arange(1, 13)

def poly(degree):
    return make_pipeline(PolynomialFeatures(degree, include_bias=False), LinearRegression())

# Known only because the data are synthetic: the true curve is
# 4.2 + 0.0009 (speed - 65)^2 with noise sd 0.35. The true error of a degree is the
# expected squared error on new cars of the polynomial fitted on all 30 cars.
grid = 30 + (np.arange(2000) + 0.5) * 100 / 2000
def true_error(degree):
    pred = poly(degree).fit(X, y).predict(((grid - 80) / 50).reshape(-1, 1))
    return 0.35 ** 2 + np.mean((pred - (4.2 + 0.0009 * (grid - 65) ** 2)) ** 2)
`;
	if (p.mode === 'manual')
		return `${head}
# Your split: these cars are the validation set, the others the training set
val_idx = [${p.testIdx.join(', ')}]
is_val = np.zeros(len(y), dtype=bool)
is_val[val_idx] = True

print("degree  training MSE (all 30)  validation MSE  true error")
val = []
for d in degrees:
    train_mse = mean_squared_error(y, poly(d).fit(X, y).predict(X))
    fitted = poly(d).fit(X[~is_val], y[~is_val])
    val.append(mean_squared_error(y[is_val], fitted.predict(X[is_val])))
    print(f"{d:6d}  {train_mse:21.3f}  {val[-1]:14.3f}  {true_error(d):10.3f}")

pick = degrees[np.argmin(val)]
print(f"your split picks degree {pick}: true error {true_error(pick):.3f}")
print(f"your degree ${p.degree}: true error {true_error(${p.degree}):.3f}")
`;
	return `${head}
# K-fold cross-validation for every degree: one validation curve
k = ${p.k}
train_scores, test_scores = validation_curve(
    poly(1), X, y, param_name="polynomialfeatures__degree", param_range=degrees,
    cv=KFold(n_splits=k), scoring="neg_mean_squared_error")
cv_mse = -test_scores.mean(axis=1)

print("degree  training MSE (all 30)  CV MSE (mean ± sd)  true error")
for d, m, s in zip(degrees, cv_mse, test_scores.std(axis=1)):
    train_mse = mean_squared_error(y, poly(d).fit(X, y).predict(X))
    print(f"{d:6d}  {train_mse:21.3f}  {m:10.3f} ± {s:7.3f}  {true_error(d):10.3f}")

pick = degrees[np.argmin(cv_mse)]
print(f"{k}-fold CV picks degree {pick}: true error {true_error(pick):.3f}")
`;
};

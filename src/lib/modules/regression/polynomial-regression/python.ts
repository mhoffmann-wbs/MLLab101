export interface Params {
	/** Which curve: fuel consumption against speed, or battery charge against minutes. */
	kind: 'fuel' | 'charge';
	xs: number[];
	ys: number[];
	isTest: boolean[];
	/** Degree shown in the algorithm part. */
	degree: number;
	/** Your coefficients b0 … bd (u-powers 0 … d) at your degree. */
	coefs: number[];
}

const num = (v: number, d: number) => Number(v.toFixed(d));

const KINDS = {
	fuel: {
		comment: 'speed (km/h), consumption (l/100 km)',
		x: 'speed',
		y: 'consumption',
		center: 80,
		scale: 50,
		ylim: '3, 10',
		xLabel: 'speed (km/h)',
		yLabel: 'consumption (l/100 km)'
	},
	charge: {
		comment: 'minutes on the charger, battery charge (%)',
		x: 'minutes',
		y: 'charge',
		center: 60,
		scale: 60,
		ylim: '0, 110',
		xLabel: 'minutes on the charger',
		yLabel: 'battery charge (%)'
	}
};

export const python = ({ kind, xs, ys, isTest, degree, coefs }: Params) => {
	const k = KINDS[kind];
	return `import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import mean_squared_error

# The measurements shown above: ${k.comment}, and whether a point is held out as test data
${k.x} = np.array([${xs.join(', ')}])
${k.y} = np.array([${ys.join(', ')}])
is_test = np.array([${isTest.map((b) => (b ? 'True' : 'False')).join(', ')}])

# The polynomial works on u in [-1, 1], so the coefficients stay readable
u = (${k.x} - ${k.center}) / ${k.scale}
u_train, y_train = u[~is_test], ${k.y}[~is_test]
u_test, y_test = u[is_test], ${k.y}[is_test]

# Your curve: b0 + b1·u + b2·u² + ...
your_coefs = [${coefs.map((c) => num(c, 2)).join(', ')}]
def yours(v):
    return np.polyval(your_coefs[::-1], v)
print(f"your curve: train MSE = {mean_squared_error(y_train, yours(u_train)):.3f}, "
      f"test MSE = {mean_squared_error(y_test, yours(u_test)):.3f}")

# The algorithm: fit on the training points only
def fit(degree):
    if degree == 0:  # PolynomialFeatures cannot do degree 0 without a bias column: predict the mean
        return lambda v: np.full(len(v), y_train.mean())
    poly = PolynomialFeatures(degree, include_bias=False)
    model = LinearRegression().fit(poly.fit_transform(u_train.reshape(-1, 1)), y_train)
    return lambda v: model.predict(poly.transform(np.asarray(v).reshape(-1, 1)))

for d in range(0, 12):
    predict = fit(d)
    train = mean_squared_error(y_train, predict(u_train))
    test = mean_squared_error(y_test, predict(u_test))
    print(f"degree {d:2d}: train MSE = {train:10.3f}   test MSE = {test:14.3f}")

degree = ${degree}
predict = fit(degree)
grid = np.linspace(-1, 1, 200)
plt.scatter(${k.x}[~is_test], ${k.y}[~is_test], label="training")
plt.scatter(${k.x}[is_test], ${k.y}[is_test], facecolors="none", edgecolors="C0", label="test")
plt.plot(grid * ${k.scale} + ${k.center}, predict(grid), label=f"degree {degree}")
plt.ylim(${k.ylim})
plt.xlabel("${k.xLabel}")
plt.ylabel("${k.yLabel}")
plt.legend()
plt.show()
`;
};

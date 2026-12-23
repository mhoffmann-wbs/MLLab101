export interface Params {
	speeds: number[];
	consumptions: number[];
	isTest: boolean[];
	/** Degree shown in the algorithm part. */
	degree: number;
	/** Your coefficients b0 … bd (u-powers 0 … d) at your degree. */
	coefs: number[];
}

const num = (v: number, d: number) => Number(v.toFixed(d));

export const python = ({
	speeds,
	consumptions,
	isTest,
	degree,
	coefs
}: Params) => `import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import mean_squared_error

# The measurements shown above: speed (km/h), consumption (l/100 km), and whether a point is held out as test data
speed = np.array([${speeds.join(', ')}])
consumption = np.array([${consumptions.join(', ')}])
is_test = np.array([${isTest.map((b) => (b ? 'True' : 'False')).join(', ')}])

# The polynomial works on u in [-1, 1], so the coefficients stay readable
u = (speed - 80) / 50
u_train, y_train = u[~is_test], consumption[~is_test]
u_test, y_test = u[is_test], consumption[is_test]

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
plt.scatter(speed[~is_test], consumption[~is_test], label="training")
plt.scatter(speed[is_test], consumption[is_test], facecolors="none", edgecolors="C0", label="test")
plt.plot(grid * 50 + 80, predict(grid), label=f"degree {degree}")
plt.ylim(3, 10)
plt.xlabel("speed (km/h)")
plt.ylabel("consumption (l/100 km)")
plt.legend()
plt.show()
`;

export interface Params {
	sizes: number[];
	distances: number[];
	rents: number[];
	/** The reader's own weights. */
	intercept: number;
	sizeWeight: number;
	distanceWeight: number;
}

const num = (v: number, d: number) => Number(v.toFixed(d));

export const python = ({
	sizes,
	distances,
	rents,
	intercept,
	sizeWeight,
	distanceWeight
}: Params) => `import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# The apartments shown above: living area (m²), distance to the centre (km), monthly rent (€)
size = np.array([${sizes.join(', ')}])
distance = np.array([${distances.join(', ')}])
rent = np.array([${rents.join(', ')}])
X = np.column_stack([size, distance])  # one row per apartment, one column per feature

# Your model
b0, w_size, w_dist = ${num(intercept, 1)}, ${num(sizeWeight, 2)}, ${num(distanceWeight, 1)}
your_pred = b0 + w_size * size + w_dist * distance
print(f"your model:      MSE = {mean_squared_error(rent, your_pred):,.0f}")

# Size alone (the line from the first module)
line = LinearRegression().fit(size.reshape(-1, 1), rent)
line_pred = line.predict(size.reshape(-1, 1))
print(f"size only:       MSE = {mean_squared_error(rent, line_pred):,.0f}, "
      f"rent ≈ {line.intercept_:.0f} + {line.coef_[0]:.2f} · size")

# Size and distance together (least squares)
model = LinearRegression().fit(X, rent)
pred = model.predict(X)
print(f"size + distance: MSE = {mean_squared_error(rent, pred):,.0f}, R² = {r2_score(rent, pred):.3f}")
print(f"rent ≈ {model.intercept_:.0f} + {model.coef_[0]:.2f} · size {model.coef_[1]:+.2f} · distance")

# Predicted against actual: points on the diagonal are perfect predictions
plt.scatter(rent, pred, label="fitted model")
plt.scatter(rent, your_pred, marker="x", label="your model")
plt.plot([rent.min(), rent.max()], [rent.min(), rent.max()], color="gray", linestyle="--")
plt.xlabel("actual rent (€)")
plt.ylabel("predicted rent (€)")
plt.legend()
plt.show()
`;

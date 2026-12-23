export interface Params {
	sizes: number[];
	distances: number[];
	rents: number[];
	/** The reader's own weights. */
	intercept: number;
	sizeWeight: number;
	distanceWeight: number;
	/** Age example: building ages (years) and the reader's age weight. */
	ages?: number[];
	ageWeight?: number;
}

const num = (v: number, d: number) => Number(v.toFixed(d));

export const python = (p: Params) => (p.ages ? pythonAge(p, p.ages) : pythonDistance(p));

const pythonAge = (
	{ sizes, distances, rents, intercept, sizeWeight, distanceWeight, ageWeight = 0 }: Params,
	ages: number[]
) => `import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.inspection import PartialDependenceDisplay

# The apartments shown above: living area (m²), distance to the centre (km),
# age of the building (years), monthly rent (€)
size = np.array([${sizes.join(', ')}])
distance = np.array([${distances.join(', ')}])
age = np.array([${ages.join(', ')}])
rent = np.array([${rents.join(', ')}])
X = np.column_stack([size, distance, age])
names = ["size (m²)", "distance (km)", "building age (years)"]

# Your model
b0, w = ${num(intercept, 1)}, np.array([${num(sizeWeight, 2)}, ${num(distanceWeight, 1)}, ${num(ageWeight, 1)}])
your_pred = b0 + X @ w
print(f"your model:      MSE = {mean_squared_error(rent, your_pred):,.0f}")

# Without age: distance takes over part of the age penalty (old buildings stand near the centre)
two = LinearRegression().fit(X[:, :2], rent)
print(f"size + distance: MSE = {mean_squared_error(rent, two.predict(X[:, :2])):,.0f}, "
      f"distance weight {two.coef_[1]:+.2f} € per km")

# All three features (least squares)
model = LinearRegression().fit(X, rent)
pred = model.predict(X)
print(f"all three:       MSE = {mean_squared_error(rent, pred):,.0f}, R² = {r2_score(rent, pred):.3f}")
print(f"rent ≈ {model.intercept_:.0f} + {model.coef_[0]:.2f} · size "
      f"{model.coef_[1]:+.2f} · distance {model.coef_[2]:+.2f} · age")

# One panel per feature: partial dependence (the model's line with the others at their average)
# plus partial residuals (each rent minus what the other features explain)
display = PartialDependenceDisplay.from_estimator(model, X, [0, 1, 2], feature_names=names)
for j, ax in enumerate(display.axes_.ravel()):
    others = [k for k in range(3) if k != j]
    partial = rent - (X[:, others] - X[:, others].mean(axis=0)) @ model.coef_[others]
    ax.scatter(X[:, j], partial, s=12, alpha=0.7)
plt.show()
`;

const pythonDistance = ({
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

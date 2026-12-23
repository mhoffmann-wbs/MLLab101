export interface Params {
	sizes: number[];
	rents: number[];
	/** The reader's own line. */
	slope: number;
	intercept: number;
}

const num = (v: number, d: number) => Number(v.toFixed(d));

export const python = ({ sizes, rents, slope, intercept }: Params) => `import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

# The apartments shown above: living area (m²) and monthly rent (€)
size = np.array([${sizes.join(', ')}])
rent = np.array([${rents.join(', ')}])

# Your line
your_slope, your_intercept = ${num(slope, 2)}, ${num(intercept, 1)}
your_pred = your_intercept + your_slope * size
print(f"your line:   MSE = {mean_squared_error(rent, your_pred):,.0f}")

# The algorithm's line (least squares); scikit-learn expects a 2-D feature matrix
model = LinearRegression().fit(size.reshape(-1, 1), rent)
pred = model.predict(size.reshape(-1, 1))
print(f"fitted line: MSE = {mean_squared_error(rent, pred):,.0f}")
print(f"rent ≈ {model.intercept_:.1f} + {model.coef_[0]:.2f} · size")

grid = np.linspace(20, 130, 100)
plt.scatter(size, rent)
plt.plot(grid, model.intercept_ + model.coef_[0] * grid, label="fitted line")
plt.plot(grid, your_intercept + your_slope * grid, linestyle="--", label="your line")
plt.xlabel("living area (m²)")
plt.ylabel("rent per month (€)")
plt.legend()
plt.show()
`;

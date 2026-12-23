export interface Params {
	sizes: number[];
	rents: number[];
	/** The reader's own line. */
	slope: number;
	intercept: number;
	/** Outlier example: the extra apartment, and whether the fit uses it. */
	outlier?: { size: number; rent: number; included: boolean };
}

const num = (v: number, d: number) => Number(v.toFixed(d));

const data = ({ sizes, rents, outlier }: Params) =>
	outlier
		? `# The 30 apartments shown above: living area (m²) and monthly rent (€)
size = np.array([${sizes.join(', ')}])
rent = np.array([${rents.join(', ')}])

# Plus the outlier: an old contract that was never raised
size_all = np.append(size, ${outlier.size})
rent_all = np.append(rent, ${outlier.rent})
for label, s, r in [("with outlier", size_all, rent_all), ("without it", size, rent)]:
    m = LinearRegression().fit(s.reshape(-1, 1), r)
    print(f"{label:>12}: slope = {m.coef_[0]:.2f} €/m²")
${
	outlier.included
		? `
# The fit below uses all 31 apartments
size, rent = size_all, rent_all`
		: `
# The fit below leaves the outlier out`
}
`
		: `# The apartments shown above: living area (m²) and monthly rent (€)
size = np.array([${sizes.join(', ')}])
rent = np.array([${rents.join(', ')}])
`;

export const python = (p: Params) => `import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

${data(p)}
# Your line
your_slope, your_intercept = ${num(p.slope, 2)}, ${num(p.intercept, 1)}
your_pred = your_intercept + your_slope * size
print(f"your line:   MSE = {mean_squared_error(rent, your_pred):,.0f}")

# The algorithm's line (least squares); scikit-learn expects a 2-D feature matrix
model = LinearRegression().fit(size.reshape(-1, 1), rent)
pred = model.predict(size.reshape(-1, 1))
print(f"fitted line: MSE = {mean_squared_error(rent, pred):,.0f}")
print(f"rent ≈ {model.intercept_:.1f} + {model.coef_[0]:.2f} · size")

grid = np.linspace(20, 130, 100)
plt.scatter(size, rent)${p.outlier && !p.outlier.included ? `\nplt.scatter([${p.outlier.size}], [${p.outlier.rent}], facecolors="none", edgecolors="gray", label="left out")` : ''}
plt.plot(grid, model.intercept_ + model.coef_[0] * grid, label="fitted line")
plt.plot(grid, your_intercept + your_slope * grid, linestyle="--", label="your line")
plt.xlabel("living area (m²)")
plt.ylabel("rent per month (€)")
plt.legend()
plt.show()
`;

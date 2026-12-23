export interface Params {
	sizes: number[];
	rents: number[];
	/** The reader's picked point on the map. */
	slope: number;
	intercept: number;
	learningRate: number;
	/** Raw example: descend directly in (slope, intercept), without standardising. */
	raw?: boolean;
}

const num = (v: number, d: number) => Number(v.toFixed(d));

const scaledDescent = (
	lr: number
) => `# Gradient descent from your point, on the standardised size (mean 0, sd 1)
lr, steps = ${num(lr, 2)}, 40
mean, sd = size.mean(), size.std()
z = (size - mean) / sd
a = your_intercept + your_slope * mean   # intercept at z = 0
b = your_slope * sd                      # slope per standard deviation
path = [(your_slope, your_intercept)]
for _ in range(steps):
    r = rent - (a + b * z)
    a, b = a + lr * 2 * r.mean(), b + lr * 2 * (r * z).mean()
    path.append((b / sd, a - b * mean / sd))
path = np.array(path)`;

const rawDescent = (
	lr: number
) => `# Gradient descent from your point, directly in slope and intercept (size in m²)
lr, steps = ${num(lr, 8)}, 200
# The largest stable learning rate is 2 / (largest eigenvalue of the MSE's curvature matrix)
H = 2 * np.array([[1, size.mean()], [size.mean(), (size ** 2).mean()]])
eig = np.linalg.eigvalsh(H)
print(f"largest stable learning rate: {2 / eig.max():.2e}  (curvature ratio {eig.max() / eig.min():,.0f})")
m, c = your_slope, your_intercept
path = [(m, c)]
for _ in range(steps):
    r = rent - (c + m * size)
    m, c = m + lr * 2 * (r * size).mean(), c + lr * 2 * r.mean()
    path.append((m, c))
    if not np.isfinite([m, c]).all():
        break
path = np.array(path)
print(f"the intercept moved by {abs(path[-1, 1] - your_intercept):,.0f} €")`;

export const python = ({
	sizes,
	rents,
	slope,
	intercept,
	learningRate,
	raw = false
}: Params) => `import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# The apartments shown above: living area (m²) and monthly rent (€)
size = np.array([${sizes.join(', ')}])
rent = np.array([${rents.join(', ')}])

def mse(slope, intercept):
    return np.mean((rent - (intercept + slope * size)) ** 2)

# Every (slope, intercept) pair is a point on the map; its height is the MSE
slopes = np.linspace(-5, 25, 200)
intercepts = np.linspace(-500, 1500, 200)
S, B = np.meshgrid(slopes, intercepts)
errors = ((rent - (B[..., None] + S[..., None] * size)) ** 2).mean(axis=-1)

# Your point and the lowest point (least squares)
your_slope, your_intercept = ${num(slope, 2)}, ${num(intercept, 1)}
best = LinearRegression().fit(size.reshape(-1, 1), rent)
best_slope, best_intercept = best.coef_[0], best.intercept_
print(f"your point:   MSE = {mse(your_slope, your_intercept):,.0f}")
print(f"lowest point: MSE = {mse(best_slope, best_intercept):,.0f}")

${raw ? rawDescent(learningRate) : scaledDescent(learningRate)}
print(f"after {steps} steps: MSE = {mse(*path[-1]):,.0f}")

# Contour lines at log-spaced heights
levels = np.geomspace(errors.min() * 1.05, errors.max() / 3, 12)
plt.contour(S, B, errors, levels=levels, cmap="Blues_r")
plt.plot(path[:, 0], path[:, 1], "o-", color="tab:orange", markersize=3, label="gradient descent")
plt.plot(your_slope, your_intercept, "o", color="tab:green", markersize=9, label="your point")
plt.plot(best_slope, best_intercept, "*", color="black", markersize=12, label="lowest point")
plt.xlabel("slope (€ per m²)")
plt.ylabel("intercept (€)")
plt.legend()
plt.show()
`;

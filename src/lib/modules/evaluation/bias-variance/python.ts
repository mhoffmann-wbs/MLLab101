export interface Params {
	/** The 20 training sets, each as speeds and consumptions. */
	sets: { speed: number[]; consumption: number[] }[];
	/** Number of resamples shown in the chart so far (for the plot only). */
	shown: number;
	degree: number;
	noiseSd: number;
}

export const python = ({ sets, shown, degree, noiseSd }: Params) => `import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline

# Twenty training sets of 15 cars each (speed in km/h, consumption in l/100 km), drawn from the same world
sets = [
${sets.map((s) => `    ([${s.speed.join(', ')}],\n     [${s.consumption.join(', ')}]),`).join('\n')}
]

# The true curve and the noise around it (known here, unknown in real life)
def truth(speed):
    return 4.2 + 0.0009 * (speed - 65) ** 2
noise_sd = ${noiseSd}

# Evaluate every fitted curve on the same speeds
grid = np.linspace(30, 130, 41)

def fit_predict(speed, consumption, degree):
    u = (np.asarray(speed) - 80) / 50
    ug = (grid - 80) / 50
    if degree == 0:  # PolynomialFeatures cannot do degree 0 without a bias column: predict the mean
        return np.full(len(grid), np.mean(consumption))
    model = make_pipeline(PolynomialFeatures(degree, include_bias=False), LinearRegression())
    model.fit(u.reshape(-1, 1), consumption)
    return model.predict(ug.reshape(-1, 1))

def decompose(degree):
    preds = np.array([fit_predict(s, c, degree) for s, c in sets])  # 20 x 41
    mean_pred = preds.mean(axis=0)
    bias2 = np.mean((mean_pred - truth(grid)) ** 2)
    variance = np.mean(preds.var(axis=0))  # over the training sets (ddof = 0)
    return preds, bias2, variance, noise_sd ** 2

for d in range(10):
    _, b2, var, noise = decompose(d)
    print(f"degree {d}: bias² = {b2:8.4f}   variance = {var:10.4f}   noise = {noise:.4f}   expected error = {b2 + var + noise:10.4f}")

degree = ${degree}
preds, b2, var, noise = decompose(degree)
print(f"your degree {degree}: bias² + variance + noise = {b2:.4f} + {var:.4f} + {noise:.4f} = {b2 + var + noise:.4f}")

shown = ${shown}
for p in preds[:shown]:
    plt.plot(grid, p, color="C1", alpha=0.3)
plt.plot(grid, preds[:shown].mean(axis=0), color="C2", linewidth=3, label="average of the fits")
plt.plot(grid, truth(grid), "k--", label="true curve")
plt.scatter(sets[shown - 1][0], sets[shown - 1][1], label="latest training set")
plt.ylim(3, 10)
plt.xlabel("speed (km/h)")
plt.ylabel("consumption (l/100 km)")
plt.title(f"degree {degree}")
plt.legend()
plt.show()
`;

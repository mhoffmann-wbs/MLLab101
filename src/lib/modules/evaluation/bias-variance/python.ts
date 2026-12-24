export interface Params {
	/** 'fuel': consumption against speed (a parabola); 'charge': fast charging (a curve with a corner). */
	example: 'fuel' | 'charge';
	/** The 20 training sets, each as x values (speed or minutes) and y values. */
	sets: { x: number[]; y: number[] }[];
	/** Number of resamples shown in the chart so far (for the plot only). */
	shown: number;
	degree: number;
	noiseSd: number;
}

const WORLD = {
	fuel: {
		setsComment:
			'# Twenty training sets of 15 cars each (speed in km/h, consumption in l/100 km), drawn from the same world',
		truth: `def truth(speed):
    return 4.2 + 0.0009 * (speed - 65) ** 2`,
		grid: 'np.linspace(30, 130, 41)',
		toU: (v: string) => `(${v} - 80) / 50`,
		ylim: '3, 10',
		xlabel: 'speed (km/h)',
		ylabel: 'consumption (l/100 km)'
	},
	charge: {
		setsComment:
			'# Twenty training sets of 15 readings each (minutes on the charger, battery charge in %), drawn from the same world',
		truth: `def truth(minutes):
    # straight up to 80 % after 40 minutes, then ever slower: a corner at 40
    minutes = np.asarray(minutes, dtype=float)
    return np.where(minutes <= 40, 5 + 1.875 * minutes, 100 - 20 * np.exp(-(minutes - 40) / 20))`,
		grid: 'np.linspace(0, 120, 41)',
		toU: (v: string) => `(${v} - 60) / 60`,
		ylim: '0, 110',
		xlabel: 'minutes on the charger',
		ylabel: 'battery charge (%)'
	}
};

export const python = ({ example, sets, shown, degree, noiseSd }: Params) => {
	const w = WORLD[example];
	return `import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline

${w.setsComment}
sets = [
${sets.map((s) => `    ([${s.x.join(', ')}],\n     [${s.y.join(', ')}]),`).join('\n')}
]

# The true curve and the noise around it (known here, unknown in real life)
${w.truth}
noise_sd = ${noiseSd}

# Evaluate every fitted curve on the same speeds
grid = ${w.grid}

def fit_predict(x, y, degree):
    u = ${w.toU('np.asarray(x)')}
    ug = ${w.toU('grid')}
    if degree == 0:  # PolynomialFeatures cannot do degree 0 without a bias column: predict the mean
        return np.full(len(grid), np.mean(y))
    model = make_pipeline(PolynomialFeatures(degree, include_bias=False), LinearRegression())
    model.fit(u.reshape(-1, 1), y)
    return model.predict(ug.reshape(-1, 1))

def decompose(degree):
    preds = np.array([fit_predict(s, c, degree) for s, c in sets])  # 20 x 41
    mean_pred = preds.mean(axis=0)
    bias2 = np.mean((mean_pred - truth(grid)) ** 2)
    variance = np.mean(preds.var(axis=0))  # over the training sets (ddof = 0)
    return preds, bias2, variance, noise_sd ** 2

for d in range(8):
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
plt.ylim(${w.ylim})
plt.xlabel("${w.xlabel}")
plt.ylabel("${w.ylabel}")
plt.title(f"degree {degree}")
plt.legend()
plt.show()
`;
};

export interface Params {
	/** All 96 months; the last `test` are held out. */
	y: number[];
	test: number;
	model: 'ses' | 'holt' | 'hw';
	/** Your smoothing weights (beta/gamma only used by models that have them). */
	alpha: number;
	beta: number;
	gamma: number;
	/** Start states used by the app. */
	init: { level: number; trend?: number; seasonal?: number[] };
}

const num = (v: number, d: number) => Number(v.toFixed(d));
const list = (v: number[], d: number) => `[${v.map((x) => num(x, d)).join(', ')}]`;

export const python = ({ y, test, model, alpha, beta, gamma, init }: Params) => {
	const trend = model !== 'ses';
	const season = model === 'hw';
	const name = {
		ses: 'Simple exponential smoothing',
		holt: "Holt's linear trend",
		hw: 'Holt-Winters'
	}[model];
	const knownArgs = [
		`    initial_level=${num(init.level, 6)},`,
		...(trend ? [`    initial_trend=${num(init.trend ?? 0, 6)},`] : []),
		...(season ? [`    initial_seasonal=${list(init.seasonal ?? [], 6)},`] : [])
	].join('\n');
	const modelArgs = [
		trend ? `trend="add"` : '',
		season ? `seasonal="add", seasonal_periods=12` : '',
		`initialization_method="known"`
	]
		.filter(Boolean)
		.join(', ');
	const yours = [
		`smoothing_level=${num(alpha, 2)}`,
		...(trend ? [`smoothing_trend=${num(beta, 2)}`] : []),
		...(season ? [`smoothing_seasonal=${num(gamma, 2)}`] : [])
	].join(', ');
	const names = [
		'alpha (level)',
		...(trend ? ['beta (trend)'] : []),
		...(season ? ['gamma (season)'] : [])
	];
	const getters = [
		'smoothing_level',
		...(trend ? ['smoothing_trend'] : []),
		...(season ? ['smoothing_seasonal'] : [])
	];
	return `import warnings
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.holtwinters import ExponentialSmoothing

warnings.filterwarnings("ignore")

# Monthly bike rentals (thousands), Jan 2017 to Dec 2024; the last ${test} months (2024) are the test window
y = np.array(${list(y, 1)})
train, test = y[:-${test}], y[-${test}:]

# ${name}. Same start states as the app, so the numbers match.
def make_model():
    return ExponentialSmoothing(
        train, ${modelArgs},
${knownArgs.replace(/^ {4}/gm, '        ')}
    )

# Your smoothing weights: optimized=False keeps them as given
mine = make_model().fit(${yours}, optimized=False)
# The algorithm's weights: minimises the in-sample SSE (statsmodels' optimiser can stop at a slightly
# different point than the app's search, so the fitted values may differ a little)
best = make_model().fit()

# Note: statsmodels' Holt-Winters forecast at exactly h = 12 uses the seasonal value from before the last
# update, so its 12th value can differ slightly from the app, which uses the textbook formula.
for label, res in [("yours", mine), ("fitted", best)]:
    fc = res.forecast(${test})
    print(f"{label}: SSE = {res.sse:,.1f}   test MAE = {np.mean(np.abs(test - fc)):.2f}")
${getters.map((g, i) => `print("fitted ${names[i]} =", round(best.params["${g}"], 3))`).join('\n')}

months = np.arange(len(y))
plt.plot(months[:-${test}], train, ".", color="tab:blue", label="training data")
plt.plot(months[-${test}:], test, "o", mfc="white", color="tab:blue", label="test (2024)")
plt.plot(months[:-${test}], best.fittedvalues, color="tab:orange", label="fitted, one step ahead")
plt.plot(months[-${test}:], best.forecast(${test}), color="tab:orange", linestyle=":", label="forecast")
plt.plot(months[:-${test}], mine.fittedvalues, color="tab:green", linestyle="--", label="yours")
plt.plot(months[-${test}:], mine.forecast(${test}), color="tab:green", linestyle=":")
plt.xticks(range(0, 96, 12), range(2017, 2025))
plt.ylabel("rentals (thousands)")
plt.legend()
plt.show()
`;
};

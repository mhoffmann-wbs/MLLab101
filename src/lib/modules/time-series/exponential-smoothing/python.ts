export interface Params {
	/** All 96 months; the last `test` are held out. */
	y: number[];
	test: number;
	/** 'growing': the series whose summer swing grows with the level. */
	example: 'steady' | 'growing';
	/** hwm = Holt-Winters with a multiplicative season. */
	model: 'ses' | 'holt' | 'hw' | 'hwm';
	/** Your smoothing weights (beta/gamma only used by models that have them). */
	alpha: number;
	beta: number;
	gamma: number;
	/** Start states used by the app. */
	init: { level: number; trend?: number; seasonal?: number[] };
}

const num = (v: number, d: number) => Number(v.toFixed(d));
const list = (v: number[], d: number) => `[${v.map((x) => num(x, d)).join(', ')}]`;

export const python = ({ y, test, example, model, alpha, beta, gamma, init }: Params) => {
	const trend = model !== 'ses';
	const season = model === 'hw' || model === 'hwm';
	const mul = model === 'hwm';
	const growing = example === 'growing';
	const name = {
		ses: 'Simple exponential smoothing',
		holt: "Holt's linear trend",
		hw: growing ? 'Holt-Winters with an additive season' : 'Holt-Winters',
		hwm: 'Holt-Winters with a multiplicative season'
	}[model];
	const initNote = growing
		? `statsmodels' heuristic start states (initialization_method="heuristic":
# a moving average over the first five years), written out so you can see them`
		: 'Same start states as the app, so the numbers match';
	const seriesNote = growing
		? 'Monthly bike rentals of a growing scheme (thousands), Jan 2017 to Dec 2024, whose summer swing\n# grows with the level'
		: 'Monthly bike rentals (thousands), Jan 2017 to Dec 2024';
	const knownArgs = [
		`    initial_level=${num(init.level, 6)},`,
		...(trend ? [`    initial_trend=${num(init.trend ?? 0, 6)},`] : []),
		...(season ? [`    initial_seasonal=${list(init.seasonal ?? [], 6)},`] : [])
	].join('\n');
	const modelArgs = [
		trend ? `trend="add"` : '',
		season ? `seasonal="${mul ? 'mul' : 'add'}", seasonal_periods=12` : '',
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

# ${seriesNote}; the last ${test} months (2024) are the test window
y = np.array(${list(y, 1)})
train, test = y[:-${test}], y[-${test}:]

# ${name}. ${initNote}.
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
${
	growing
		? `# July in the season the forecast repeats (the last 12 seasonal states end in December 2023)
july = best.season[-12 + 6]
print("July in the fitted season:", ${mul ? 'f"x{july:.2f}"' : 'f"{july:+.1f} thousand"'})
`
		: ''
}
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

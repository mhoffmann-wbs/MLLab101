export interface Params {
	/** Monthly values, first month = January of `startYear`. */
	y: number[];
	startYear: number;
	/** Your trend line at the first and last month. */
	trendStart: number;
	trendEnd: number;
	/** Your seasonal value per calendar month (Jan … Dec). */
	pattern: number[];
}

const num = (v: number, d: number) => Number(v.toFixed(d));

export const python = ({
	y,
	startYear,
	trendStart,
	trendEnd,
	pattern
}: Params) => `import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.seasonal import seasonal_decompose

# Monthly bike rentals (thousands), as shown above
values = [${y.join(', ')}]
series = pd.Series(values, index=pd.date_range("${startYear}-01-01", periods=len(values), freq="MS"))

# The algorithm: classical additive decomposition with a yearly season
result = seasonal_decompose(series, model="additive", period=12)
print(result.seasonal.iloc[:12].round(1).to_list())  # the seasonal pattern, Jan ... Dec

# Your model: a straight trend line plus your twelve seasonal values
your_trend = np.linspace(${num(trendStart, 1)}, ${num(trendEnd, 1)}, len(series))
your_pattern = np.array([${pattern.map((v) => num(v, 1)).join(', ')}])
your_season = np.tile(your_pattern, len(series) // 12)
your_resid = series.to_numpy() - your_trend - your_season

# Compare over the months where the moving average exists (not the first and last 6)
ok = slice(6, len(series) - 6)
print(f"your residual MSE:      {np.mean(your_resid[ok] ** 2):.2f}")
print(f"algorithm residual MSE: {np.mean(result.resid.to_numpy()[ok] ** 2):.2f}")

fig = result.plot()
axes = fig.axes
axes[1].plot(series.index, your_trend, linestyle="--", label="your trend")
axes[2].plot(series.index, your_season, linestyle="--", label="your season")
axes[3].plot(series.index, your_resid, linestyle="--", label="your residual")
axes[1].legend()
plt.show()
`;

export interface GrowingParams extends Params {
	/** additive: `pattern` in thousands; multiplicative: `pattern` in % of the trend. */
	model: 'additive' | 'multiplicative';
}

export const pythonGrowing = ({
	y,
	startYear,
	trendStart,
	trendEnd,
	pattern,
	model
}: GrowingParams) => `import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.seasonal import seasonal_decompose

# Monthly rentals of a growing bike scheme (thousands), as shown above
values = [${y.join(', ')}]
series = pd.Series(values, index=pd.date_range("${startYear}-01-01", periods=len(values), freq="MS"))
ok = slice(6, len(series) - 6)  # months where the moving average exists

# The algorithm, both ways. The multiplicative seasonal part is a factor around 1, and its
# residual a ratio, so compare both models by series - fit, in thousands
fits = {}
for model in ["additive", "multiplicative"]:
    r = seasonal_decompose(series, model=model, period=12)
    fits[model] = r.trend * r.seasonal if model == "multiplicative" else r.trend + r.seasonal
    resid = (series - fits[model]).to_numpy()
    print(f"{model:15s} residual MSE: {np.mean(resid[ok] ** 2):.2f}")
    print("  seasonal pattern:", r.seasonal.iloc[:12].round(2).to_list())

# Your model (${model}): a straight trend line and twelve seasonal values${model === 'multiplicative' ? ' in % of the trend' : ''}
your_trend = np.linspace(${num(trendStart, 1)}, ${num(trendEnd, 1)}, len(series))
your_pattern = np.array([${pattern.map((v) => num(v, 1)).join(', ')}])
your_season = np.tile(your_pattern, len(series) // 12)
your_fit = ${model === 'multiplicative' ? 'your_trend * (1 + your_season / 100)' : 'your_trend + your_season'}
your_resid = series.to_numpy() - your_fit
print(f"your residual MSE:               {np.mean(your_resid[ok] ** 2):.2f}")

# (When the noise grows with the level too, an additive split of np.log(series) is another
# way to a multiplicative one: log y = log trend + log season + log residual.)

fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
axes[0].plot(series.index, values, marker=".", label="rentals")
axes[0].plot(series.index, fits["${model}"], label="algorithm (${model})")
axes[0].plot(series.index, your_fit, linestyle="--", label="your model")
axes[0].legend()
for model in ["additive", "multiplicative"]:
    axes[1].bar(series.index, series - fits[model], width=20, alpha=0.6, label=f"residual, {model}")
axes[1].legend()
plt.show()
`;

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

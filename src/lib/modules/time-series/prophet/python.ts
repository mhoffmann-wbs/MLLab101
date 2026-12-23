import type { AdditiveParams, AdditiveSpec } from '#lib/ml/additive.ts';

export interface Params {
	y: number[];
	spec: AdditiveSpec;
	/** Your hand-made model. */
	yours: AdditiveParams;
	holidayNames: string[];
}

const num = (v: number, d = 4) => Number(v.toFixed(d));
const list = (v: number[], d = 4) => `[${v.map((x) => num(x, d)).join(', ')}]`;

export const python = ({ y, spec, yours, holidayNames }: Params) => `import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# Daily zoo visitors (hundreds), 2023-01-01 to 2025-12-31, as shown above
y = np.array([${y.join(', ')}])
dates = pd.date_range("${spec.start}", periods=len(y), freq="D")
YEAR = 365.25

# The structure of your model: changepoint days, Fourier orders, holidays (month, day)
changepoints = ${list(spec.changepoints, 0)}
yearly_order, weekly_order = ${spec.yearlyOrder}, ${spec.weeklyOrder}
holidays = [${spec.holidays.map((h) => `(${h.month}, ${h.day})`).join(', ')}]  # ${holidayNames.join(', ')}


def design(dates, start):
    """The columns of the model: trend, hinges, sines/cosines, holiday flags."""
    d = np.asarray((dates - start).days, dtype=float)
    cols = [d / YEAR]
    cols += [np.maximum(0, d - c) / YEAR for c in changepoints]
    for period, order in ((YEAR, yearly_order), (7, weekly_order)):
        for k in range(1, order + 1):
            cols += [np.sin(2 * np.pi * k * d / period), np.cos(2 * np.pi * k * d / period)]
    for month, day in holidays:
        cols.append(((dates.month == month) & (dates.day == day)).astype(float))
    return np.column_stack(cols)


X = design(dates, dates[0])

# Your model: the coefficients you set by hand, in the same column order
your_intercept = ${num(yours.intercept)}
your_coef = np.array(${list([yours.slope, ...yours.deltas, ...yours.yearly.flat(), ...yours.weekly.flat(), ...yours.holidays], 6)})
your_pred = your_intercept + X @ your_coef
print(f"your model:   MSE = {np.mean((y - your_pred) ** 2):.2f}")

# The algorithm: ordinary least squares on the same columns
model = LinearRegression().fit(X, y)
pred = model.predict(X)
print(f"fitted model: MSE = {np.mean((y - pred) ** 2):.2f}")
names = (["slope"] + [f"change at day {c}" for c in changepoints]
         + [f"yearly {f}{k}" for k in range(1, yearly_order + 1) for f in ("sin", "cos")]
         + [f"weekly {f}{k}" for k in range(1, weekly_order + 1) for f in ("sin", "cos")]
         + [f"holiday {m}/{d}" for m, d in holidays])
print(f"intercept: {model.intercept_:.2f}")
for name, w in zip(names, model.coef_):
    print(f"{name:>16}: {w:8.3f}")

# Forecast 90 days beyond the data: the trend just keeps its last slope
future = pd.date_range(dates[-1] + pd.Timedelta(days=1), periods=90, freq="D")
forecast = model.predict(design(future, dates[0]))

# The fitted model split into its parts
def part(lo, hi):
    return model.coef_[lo:hi] @ X[:, lo:hi].T

n_trend = 1 + len(changepoints)
n_year, n_week = 2 * yearly_order, 2 * weekly_order
trend = model.intercept_ + part(0, n_trend)
yearly = part(n_trend, n_trend + n_year)
weekly = part(n_trend + n_year, n_trend + n_year + n_week)
hol = part(n_trend + n_year + n_week, X.shape[1])

fig, axes = plt.subplots(5, 1, figsize=(8, 9), sharex=True)
axes[0].plot(dates, y, ".", ms=2, label="data")
axes[0].plot(dates, pred, label="fitted model")
axes[0].plot(future, forecast, "--", label="forecast")
axes[0].legend(loc="upper left")
for ax, values, title in zip(axes[1:], (trend, yearly, weekly, hol), ("trend", "yearly", "weekly", "holidays")):
    ax.plot(dates, values)
    ax.set_ylabel(title)
plt.tight_layout()
plt.show()

# The same idea with the Prophet library (does not run in the browser; pip install prophet):
#
# from prophet import Prophet
# df = pd.DataFrame({"ds": dates, "y": y})
# holiday_df = pd.DataFrame({
#     "holiday": ["New Year"] * 3 + ["Christmas Eve"] * 3,
#     "ds": pd.to_datetime(["2023-01-01", "2024-01-01", "2025-01-01",
#                           "2023-12-24", "2024-12-24", "2025-12-24"]),
# })
# m = Prophet(changepoints=dates[changepoints], yearly_seasonality=${spec.yearlyOrder || 1},
#             weekly_seasonality=${spec.weeklyOrder || 1}, holidays=holiday_df)
# m.fit(df)
# forecast = m.predict(m.make_future_dataframe(periods=90))
# m.plot_components(forecast)
`;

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

export interface AutoParams {
	/** All days: training days followed by the held-out days. */
	y: number[];
	trainN: number;
	candidates: number[];
	/** Your prior scale and the lasso penalty it stands for. */
	tau: number;
	alpha: number;
}

export const pythonAuto = ({ y, trainN, candidates, tau, alpha }: AutoParams) => `import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import Lasso, LinearRegression

# Daily zoo visitors (hundreds), 2023-01-01 to 2025-12-31, as shown above
y = np.array([${y.join(', ')}])
dates = pd.date_range("2023-01-01", periods=len(y), freq="D")
n_train = ${trainN}  # the last ${y.length - trainN} days are held out
YEAR = 365.25

# Prophet's 25 candidate changepoints, spread over the first 80 % of the training days
n_hist = int(np.floor(n_train * 0.8))
candidates = [round((j + 1) * (n_hist - 1) / 25) for j in range(25)]
print("candidates:", candidates)  # the app: ${candidates.join(', ')}


def columns(dates):
    """Free columns (slope, 3 yearly and 3 weekly waves, 2 holidays) and the 25 hinges."""
    d = np.asarray((dates - dates[0]).days, dtype=float)
    free = [d / YEAR]
    for period, order in ((YEAR, 3), (7, 3)):
        for k in range(1, order + 1):
            free += [np.sin(2 * np.pi * k * d / period), np.cos(2 * np.pi * k * d / period)]
    for month, day in ((1, 1), (12, 24)):  # New Year, Christmas Eve
        free.append(((dates.month == month) & (dates.day == day)).astype(float))
    hinges = [np.maximum(0, d - c) / YEAR for c in candidates]
    return np.column_stack(free), np.column_stack(hinges)


F_all, H_all = columns(dates)
F, H, y_train = F_all[:n_train], H_all[:n_train], y[:n_train]

# Your prior scale tau as a lasso penalty: alpha = sigma^2 * T / (n * y_max * tau), with sigma^2
# from the unpenalised fit and T the training span in years (Prophet scales y by its maximum and
# time to [0, 1], and puts a Laplace(0, tau) prior on the slope changes).
tau = ${Number(tau.toPrecision(4))}
X = np.column_stack([F, H])
sigma2 = np.mean((y_train - LinearRegression().fit(X, y_train).predict(X)) ** 2)
alpha = sigma2 * ((n_train - 1) / YEAR) / (n_train * y_train.max() * tau)
print(f"tau = {tau}  ->  alpha = {alpha:.5f}")  # the app: ${alpha.toFixed(5)}

# sklearn's Lasso penalises every column, but only the slope changes should be. So partial the free
# columns out first (Frisch-Waugh): the residuals of the hinges and of y on the free columns.
def resid(target):
    return target - LinearRegression().fit(F, target).predict(F)

lasso = Lasso(alpha=alpha, fit_intercept=False, tol=1e-10, max_iter=1_000_000)
lasso.fit(resid(H), resid(y_train))
delta = lasso.coef_
rest = LinearRegression().fit(F, y_train - H @ delta)  # the free part, given the slope changes

for c, v in zip(candidates, delta):
    if abs(v) > 1e-6:
        print(f"changepoint at day {c:4d}: slope change {v:+6.1f} per year")

pred = rest.predict(F_all) + H_all @ delta
print(f"forecast MSE on the held-out days: {np.mean((y[n_train:] - pred[n_train:]) ** 2):.1f}")

trend = rest.intercept_ + rest.coef_[0] * F_all[:, 0] + H_all @ delta
fig, ax = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
ax[0].plot(dates, y, ".", ms=2, label="data")
ax[0].plot(dates[:n_train], pred[:n_train], label="fit")
ax[0].plot(dates[n_train:], pred[n_train:], "--", label="forecast")
ax[0].legend(loc="upper left")
ax[1].plot(dates, trend, label="trend")
ax[1].vlines(dates[candidates], trend.min(), trend.min() + 2, color="gray")
ax[1].set_ylabel("trend")
plt.tight_layout()
plt.show()

# The same with the Prophet library (does not run in the browser; pip install prophet). Prophet
# solves this with a general optimiser, so its slope changes are small but rarely exactly zero:
#
# from prophet import Prophet
# holidays = pd.DataFrame({"holiday": ["New Year"] * 3 + ["Christmas Eve"] * 3,
#                          "ds": pd.to_datetime(["2023-01-01", "2024-01-01", "2025-01-01",
#                                                "2023-12-24", "2024-12-24", "2025-12-24"])})
# m = Prophet(changepoint_prior_scale=tau, yearly_seasonality=3, weekly_seasonality=3,
#             holidays=holidays)
# m.fit(pd.DataFrame({"ds": dates[:n_train], "y": y_train}))
# print(m.params["delta"] * m.y_scale / ((n_train - 1) / YEAR))  # slope changes per year
`;

export interface Params {
	/** All 96 monthly values (the last 12 are the test window). */
	values: number[];
	/** The reader's forecast for the 12 test months. */
	forecast: number[];
}

const list = (v: number[]) => v.join(', ');

export const python = ({ values, forecast }: Params) => `import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
)

# Monthly bike rentals (thousands), January 2017 to December 2024
values = [${list(values)}]
rentals = pd.Series(values, index=pd.date_range("2017-01-01", periods=len(values), freq="MS"))

h, m = 12, 12  # forecast horizon and season length (months)
train, test = rentals.iloc[:-h], rentals.iloc[-h:]  # the test window comes last in time
y = train.to_numpy()

# Four baselines, each a one-line rule
forecasts = {
    "naive": np.repeat(y[-1], h),
    "mean": np.repeat(y.mean(), h),
    "drift": y[-1] + np.arange(1, h + 1) * (y[-1] - y[0]) / (len(y) - 1),
    "seasonal naive": y[-m:][np.arange(h) % m],
    # Your forecast for the 12 months of the test window
    "yours": np.array([${list(forecast)}]),
}

# MASE divides by the in-sample error of "same month last year"
scale = np.mean(np.abs(y[m:] - y[:-m]))

print(f"{'':16}{'MAE':>7}{'RMSE':>7}{'MAPE %':>8}{'MASE':>7}")
for name, f in forecasts.items():
    mae = mean_absolute_error(test, f)
    rmse = np.sqrt(mean_squared_error(test, f))
    mape = 100 * mean_absolute_percentage_error(test, f)
    print(f"{name:16}{mae:7.2f}{rmse:7.2f}{mape:8.1f}{mae / scale:7.2f}")

plt.plot(rentals.index, rentals, color="tab:blue", label="bike rentals")
for name, f in forecasts.items():
    style = {"yours": dict(color="tab:green", linewidth=2.5)}.get(name, dict(linestyle="--", alpha=0.7))
    plt.plot(test.index, f, label=name, **style)
plt.axvline(test.index[0], color="grey", linewidth=0.8)
plt.ylabel("rentals per month (thousands)")
plt.legend()
plt.show()
`;

export interface DailyParams extends Params {
	/** First day of the series, YYYY-MM-DD (a Monday). */
	start: string;
}

export const pythonDaily = ({ values, forecast, start }: DailyParams) => `import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
)

# Loaves a bakery sold per day, from Monday ${start} (12 weeks)
values = [${list(values)}]
loaves = pd.Series(values, index=pd.date_range("${start}", periods=len(values), freq="D"))

h, m = 14, 7  # forecast horizon and season length (days): two weeks, a weekly season
train, test = loaves.iloc[:-h], loaves.iloc[-h:]  # the test window comes last in time
y = train.to_numpy()

# Four baselines, each a one-line rule
forecasts = {
    "naive": np.repeat(y[-1], h),
    "mean": np.repeat(y.mean(), h),
    "drift": y[-1] + np.arange(1, h + 1) * (y[-1] - y[0]) / (len(y) - 1),
    "seasonal naive": y[-m:][np.arange(h) % m],  # last week, twice
    # A challenger: the average of the last k weeks, weekday by weekday
    "last 4 weeks": y[-4 * m:].reshape(4, m).mean(axis=0)[np.arange(h) % m],
    # Your forecast for the 14 days of the test window
    "yours": np.array([${list(forecast)}]),
}

# MASE divides by the in-sample error of "same day last week"
scale = np.mean(np.abs(y[m:] - y[:-m]))

print(f"{'':16}{'MAE':>7}{'RMSE':>7}{'MAPE %':>8}{'MASE':>7}")
for name, f in forecasts.items():
    mae = mean_absolute_error(test, f)
    rmse = np.sqrt(mean_squared_error(test, f))
    mape = 100 * mean_absolute_percentage_error(test, f)
    print(f"{name:16}{mae:7.2f}{rmse:7.2f}{mape:8.1f}{mae / scale:7.2f}")

shown = loaves.iloc[-8 * m:]  # the last six weeks of training and the two test weeks
plt.plot(shown.index, shown, color="tab:blue", marker=".", label="loaves sold")
for name, f in forecasts.items():
    style = {"yours": dict(color="tab:green", linewidth=2.5)}.get(name, dict(linestyle="--", alpha=0.7))
    plt.plot(test.index, f, label=name, **style)
plt.axvline(test.index[0], color="grey", linewidth=0.8)
plt.ylabel("loaves sold per day")
plt.legend()
plt.show()
`;

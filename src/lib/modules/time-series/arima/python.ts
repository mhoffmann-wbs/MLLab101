export interface Params {
	/** The whole series (training days followed by the test window). */
	values: number[];
	trainN: number;
	horizon: number;
	/** The reader's own order. */
	p: number;
	d: number;
	q: number;
}

/** statsmodels only allows a constant as a drift ('t') once d = 1, and no trend term at all for d = 2. */
export const trendFor = (d: number) => (d === 0 ? 'c' : d === 1 ? 't' : 'n');

export const python = ({ values, trainN, horizon, p, d, q }: Params) => {
	const trend = trendFor(d);
	const why =
		d === 0
			? 'with no differencing a plain constant (mean) is allowed'
			: d === 1
				? "with d = 1 the constant is a drift, which statsmodels calls trend='t'"
				: "with d = 2 statsmodels allows no trend term (trend='t' would be a quadratic)";
	return `import warnings

import matplotlib.pyplot as plt
import numpy as np
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.arima.model import ARIMA

warnings.filterwarnings("ignore")  # keep the output short

# The lake level shown above (cm), 180 days: fit on the first ${trainN}, test on the last ${horizon}
level = np.array([${values.join(', ')}])
train, test = level[:${trainN}], level[${trainN}:]

# Step 1: difference ${d} time(s) and read the orders off the ACF and PACF
w = np.diff(train, n=${d})
fig, ax = plt.subplots(1, 2, figsize=(9, 3))
plot_acf(w, lags=20, zero=False, ax=ax[0], title="ACF after d = ${d}")
plot_pacf(w, lags=20, zero=False, method="ywm", ax=ax[1], title="PACF after d = ${d}")
plt.tight_layout()
plt.show()

# Step 2: your model. ${why}.
# (The app fits by conditional least squares, statsmodels by exact maximum likelihood,
# so the coefficients differ slightly. For d = 1 statsmodels' drift is the mean of the daily
# changes; the app's constant c equals drift * (1 - sum of the phi).)
res = ARIMA(train, order=(${p}, ${d}, ${q}), trend="${trend}").fit()
print(res.params.round(3))
print(f"BIC = {res.bic:.1f}")

forecast = res.forecast(${horizon})
print(f"test MAE over ${horizon} days = {np.mean(np.abs(test - forecast)):.2f} cm")

plt.plot(range(100, 180), level[100:], label="lake level")
plt.plot(range(${trainN}, 180), forecast, "--", label="forecast")
plt.axvline(${trainN} - 0.5, color="gray", linewidth=0.8)
plt.xlabel("day")
plt.ylabel("level (cm)")
plt.legend()
plt.show()

# Step 3: the order search for this d (BIC is only comparable between models with the same d)
rows = []
for p in range(4):
    for q in range(3):
        try:
            m = ARIMA(train, order=(p, ${d}, q), trend="${trend}").fit()
            rows.append((m.bic, p, q))
        except Exception:
            pass
for bic, p, q in sorted(rows)[:5]:
    print(f"ARIMA({p},${d},{q})  BIC = {bic:.1f}")
`;
};

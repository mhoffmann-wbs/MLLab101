export interface Params {
	y: number[];
	mode: 'manual' | 'model';
	window: 'expanding' | 'sliding';
	folds: number;
	testSize: number;
	gap: number;
	windowLen: number;
	/** Your split (You mode): training months [trainStart, trainEnd), test months [trainEnd + gap, testEnd). */
	trainStart: number;
	trainEnd: number;
	testEnd: number;
}

const HEAD = ({ y }: Params) => `import warnings
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import TimeSeriesSplit
from statsmodels.tsa.holtwinters import ExponentialSmoothing

warnings.filterwarnings("ignore")

# Monthly bike rentals (thousands), January 2017 - December 2024: the 96 months shown above
y = np.array([${y.join(', ')}])
m = 12

def forecasts(train, h):
    """Seasonal naive and Holt-Winters, both fitted on the training months only."""
    seasonal_naive = np.resize(train[-m:], h)          # repeat the last full year
    hw = ExponentialSmoothing(
        train, trend="add", seasonal="add", seasonal_periods=m,
        initialization_method="estimated",
    ).fit()
    return seasonal_naive, np.asarray(hw.forecast(h))
# initialization_method="estimated" starts the model differently from the app,
# so the numbers differ slightly from the ones above.

def evaluate(train_idx, test_idx):
    h = test_idx[-1] - train_idx[-1]                   # forecast from the end of training; a gap is skipped
    sn, hw = forecasts(y[train_idx], h)
    sn, hw = sn[-len(test_idx):], hw[-len(test_idx):]
    return (np.mean(np.abs(y[test_idx] - sn)), np.mean(np.abs(y[test_idx] - hw)), sn, hw)
`;

export const python = (p: Params) =>
	p.mode === 'manual'
		? `${HEAD(p)}
# Your split: the training window ends after month ${p.trainEnd - 1}, the test window is months ${p.trainEnd + p.gap}-${p.testEnd - 1}
# (month 0 = January 2017; gap = ${p.gap} month${p.gap === 1 ? '' : 's'}, ${p.window} window)
train_idx = np.arange(${p.trainStart}, ${p.trainEnd})
test_idx = np.arange(${p.trainEnd + p.gap}, ${p.testEnd})

mae_sn, mae_hw, sn, hw = evaluate(train_idx, test_idx)
print(f"your split: {len(train_idx)} training months, {len(test_idx)} test months")
print(f"  seasonal naive MAE = {mae_sn:.2f}")
print(f"  Holt-Winters   MAE = {mae_hw:.2f}")

plt.figure(figsize=(7, 3))
plt.plot(y, color="tab:blue", label="rentals")
plt.axvspan(train_idx[0], train_idx[-1] + 1, color="tab:blue", alpha=0.15, label="train")
plt.axvspan(test_idx[0], test_idx[-1] + 1, color="tab:orange", alpha=0.25, label="test")
plt.plot(test_idx, sn, "--", color="gray", label="seasonal naive")
plt.plot(test_idx, hw, color="tab:purple", label="Holt-Winters")
plt.xlabel("month (0 = Jan 2017)")
plt.legend(fontsize=7, ncol=3)
plt.tight_layout()
plt.show()
`
		: `${HEAD(p)}
# Time-ordered cross-validation: always train on the past, test on the months that follow
tscv = TimeSeriesSplit(n_splits=${p.folds}, test_size=${p.testSize}, gap=${p.gap}, max_train_size=${p.window === 'sliding' ? p.windowLen : 'None'})

rows = []
fig, ax = plt.subplots(figsize=(7, 2 + 0.4 * ${p.folds}))
for i, (train_idx, test_idx) in enumerate(tscv.split(y), start=1):
    mae_sn, mae_hw, _, _ = evaluate(train_idx, test_idx)
    rows.append((mae_sn, mae_hw))
    print(f"fold {i}: train {train_idx[0]:2d}-{train_idx[-1]:2d}, test {test_idx[0]:2d}-{test_idx[-1]:2d}  "
          f"MAE seasonal naive = {mae_sn:5.2f}, Holt-Winters = {mae_hw:5.2f}")
    ax.barh(i, len(train_idx), left=train_idx[0], color="tab:blue", alpha=0.6)
    ax.barh(i, len(test_idx), left=test_idx[0], color="tab:orange")

rows = np.array(rows)
print(f"mean MAE   seasonal naive = {rows[:, 0].mean():.2f} +- {rows[:, 0].std():.2f}")
print(f"mean MAE   Holt-Winters   = {rows[:, 1].mean():.2f} +- {rows[:, 1].std():.2f}")

ax.invert_yaxis()
ax.set_xlabel("month (0 = Jan 2017)")
ax.set_ylabel("fold")
plt.tight_layout()
plt.show()
`;

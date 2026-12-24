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

export interface GapParams {
	y: readonly number[];
	mode: 'manual' | 'model';
	folds: number;
	gap: number;
	/** Your split in rows (You mode): training rows [0, trainEnd), test rows [trainEnd + gap, testEnd). */
	trainEnd: number;
	testEnd: number;
	recentM: number;
}

const GAP_HEAD = ({ y, recentM }: GapParams) => `import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import TimeSeriesSplit

# Vegetable boxes sold per day by a farm shop, Monday 1 January - Sunday 29 December 2024
y = np.array([${y.join(', ')}])
h = 7

# One row per day t: features = boxes sold in the last 7 days and in the 7 days before,
# target = boxes sold in the NEXT 7 days. Neighbouring rows share 6 of their target days.
origins = np.arange(2 * h - 1, len(y) - h)
X = np.array([[y[t - h + 1:t + 1].sum(), y[t - 2 * h + 1:t - h + 1].sum()] for t in origins])
target = np.array([y[t + 1:t + h + 1].sum() for t in origins])

MODELS = ["recent average", "linear model"]

def fit_predict(name, train_idx, test_idx):
    if name == "recent average":                 # mean of the last ${recentM} training targets
        return np.full(len(test_idx), target[train_idx][-${recentM}:].mean())
    model = LinearRegression().fit(X[train_idx], target[train_idx])
    return model.predict(X[test_idx])

def mae(test_idx, pred):
    return np.mean(np.abs(target[test_idx] - pred))

def real_use(name, test_idx):
    """Every week, refit on the rows whose 7 days are complete (a gap of h - 1 = 6 rows)."""
    pred = []
    for c in range(test_idx[0], test_idx[-1] + 1, 7):
        week = np.arange(c, min(c + 7, test_idx[-1] + 1))
        pred.extend(fit_predict(name, np.arange(0, c - (h - 1)), week))
    return np.array(pred)
`;

export const pythonGap = (p: GapParams) =>
	p.mode === 'manual'
		? `${GAP_HEAD(p)}
# Your split: training rows 0-${p.trainEnd - 1}, gap ${p.gap}, test rows ${p.trainEnd + p.gap}-${p.testEnd - 1}
train_idx = np.arange(0, ${p.trainEnd})
test_idx = np.arange(${p.trainEnd + p.gap}, ${p.testEnd})
leak = max(0, h - 1 - ${p.gap})
print(f"{leak} training rows have a target that ends after the first test forecast")

for name in MODELS:
    split = mae(test_idx, fit_predict(name, train_idx, test_idx))
    real = mae(test_idx, real_use(name, test_idx))
    print(f"{name:15s} MAE your split = {split:6.1f}   real use = {real:6.1f}")

plt.figure(figsize=(7, 3))
plt.plot(origins, target, color="tab:blue", lw=1, label="next 7 days")
plt.axvspan(origins[train_idx[0]], origins[train_idx[-1]] + 1, color="tab:blue", alpha=0.12, label="train")
plt.axvspan(origins[test_idx[0]], origins[test_idx[-1]] + 1, color="tab:orange", alpha=0.3, label="test")
for name, style in zip(MODELS, ["-", "--"]):
    plt.plot(origins[test_idx], fit_predict(name, train_idx, test_idx), style, lw=2, label=name)
plt.xlabel("day of 2024 (0 = 1 January)")
plt.ylabel("boxes in the next 7 days")
plt.legend(fontsize=7, ncol=3)
plt.tight_layout()
plt.show()
`
		: `${GAP_HEAD(p)}
def cv(name, gap, k=${p.folds}):
    """Mean MAE over TimeSeriesSplit folds: one week of test rows each, \`gap\` rows left out."""
    tscv = TimeSeriesSplit(n_splits=k, test_size=7, gap=gap)
    return [mae(te, fit_predict(name, tr, te)) for tr, te in tscv.split(X)]

for name in MODELS:
    scores = cv(name, gap=${p.gap})
    print(f"{name:15s} gap ${p.gap}: " + " ".join(f"{s:5.1f}" for s in scores)
          + f"   mean {np.mean(scores):5.1f} +- {np.std(scores):4.1f}")

# Real use = a refit every week on complete targets, which is exactly gap = 6
for name in MODELS:
    print(f"{name:15s} real use (gap 6): {np.mean(cv(name, gap=h - 1)):5.1f}")

gaps = range(11)
plt.figure(figsize=(6, 3))
for name, style in zip(MODELS, ["o-", "s--"]):
    plt.plot(gaps, [np.mean(cv(name, g)) for g in gaps], style, label=name)
plt.axvline(h - 1, color="gray", ls=":", label="gap 6 = real use")
plt.xlabel("gap (rows)")
plt.ylabel("CV mean MAE")
plt.legend(fontsize=8)
plt.tight_layout()
plt.show()
`;

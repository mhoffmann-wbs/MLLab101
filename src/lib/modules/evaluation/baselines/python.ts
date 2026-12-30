import type { ClassMetric, DummyStrategy } from '#lib/ml/baseline.ts';

/** The quality model of the threshold module, as a real classifier: flag at score ≥ 0.5. */
export const QUALITY_THRESHOLD = 0.5;

export interface RegressionParams {
	sizes: number[];
	rents: number[];
	/** Your constant rent. */
	constant: number;
	metric: 'mse' | 'mae';
	/** Whether the linear model is shown next to the baseline. */
	linear: boolean;
}

export const pythonRegression = ({
	sizes,
	rents,
	constant,
	metric,
	linear
}: RegressionParams) => `import numpy as np
import matplotlib.pyplot as plt
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# The 30 apartments shown above: living area (m²) and monthly rent (€)
size = np.array([${sizes.join(', ')}])
rent = np.array([${rents.join(', ')}])
X = size.reshape(-1, 1)  # a baseline gets the features too, and ignores them

# Your constant: the same rent for every apartment
yours = np.full(len(rent), ${constant.toFixed(1)})
print(f"your constant ${constant} €: MSE = {mean_squared_error(rent, yours):,.0f}, "
      f"MAE = {mean_absolute_error(rent, yours):.1f}, R² = {r2_score(rent, yours):.3f}")

# The algorithm's baselines: the mean minimises the MSE, the median the MAE
mean_model = DummyRegressor(strategy="mean").fit(X, rent)
median_model = DummyRegressor(strategy="median").fit(X, rent)
for name, model in [("mean", mean_model), ("median", median_model)]:
    pred = model.predict(X)
    print(f"{name:>6} = {pred[0]:.1f} €: MSE = {mean_squared_error(rent, pred):,.0f}, "
          f"MAE = {mean_absolute_error(rent, pred):.1f}, R² = {r2_score(rent, pred):.3f}")
${
	linear
		? `
# A real model has to beat the baseline. R² is exactly that comparison with the mean:
linear = LinearRegression().fit(X, rent)
mse_model = mean_squared_error(rent, linear.predict(X))
mse_base = mean_squared_error(rent, mean_model.predict(X))
print(f"linear model: MSE = {mse_model:,.0f}, 1 - {mse_model:,.0f} / {mse_base:,.0f} = {1 - mse_model / mse_base:.3f}")
print(f"r2_score: {r2_score(rent, linear.predict(X)):.3f}")
`
		: ''
}
# ${metric === 'mse' ? 'MSE' : 'MAE'} for every constant: the minimum sits at the ${metric === 'mse' ? 'mean' : 'median'}
cs = np.linspace(400, 1800, 281)
loss = [${metric === 'mse' ? 'mean_squared_error' : 'mean_absolute_error'}(rent, np.full(len(rent), c)) for c in cs]
best = ${metric === 'mse' ? 'mean_model' : 'median_model'}.predict(X)[0]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
ax1.scatter(size, rent, label="apartments")
ax1.axhline(${constant}, color="g", label="your constant")
ax1.axhline(best, color="tab:orange", label="${metric === 'mse' ? 'mean' : 'median'} (DummyRegressor)")${
	linear
		? `
ax1.plot(size[np.argsort(size)], linear.predict(X)[np.argsort(size)], "--", color="tab:purple", label="linear model")`
		: ''
}
ax1.set(xlabel="living area (m²)", ylabel="rent (€)")
ax1.legend()
ax2.plot(cs, loss, color="gray")
ax2.scatter([${constant}], [${metric === 'mse' ? 'mean_squared_error' : 'mean_absolute_error'}(rent, yours)], color="g", zorder=3, label="your constant")
ax2.axvline(best, color="tab:orange", linestyle=":", label="best constant")
ax2.set(xlabel="constant (€)", ylabel="${metric === 'mse' ? 'MSE' : 'MAE'}")
ax2.legend()
plt.show()
`;

export interface DeliveryParams {
	distances: number[];
	times: number[];
	/** The first nTrain rows are the training rows, the rest the test rows. */
	nTrain: number;
	/** Your constant delivery time. */
	constant: number;
	metric: 'mse' | 'mae';
	linear: boolean;
	/** The rows the scores are shown for. */
	split: 'train' | 'test';
}

export const pythonDeliveries = ({
	distances,
	times,
	nTrain,
	constant,
	metric,
	linear,
	split
}: DeliveryParams) => {
	const lossFn = metric === 'mse' ? 'mean_squared_error' : 'mean_absolute_error';
	const strategy = metric === 'mse' ? 'mean' : 'median';
	const rows = split === 'train' ? 'train' : 'test';
	return `import numpy as np
import matplotlib.pyplot as plt
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# The 40 deliveries shown above: distance (km) and delivery time (min).
# The first ${nTrain} are the training rows, the last ${distances.length - nTrain} the test rows.
distance = np.array([${distances.join(', ')}])
time = np.array([${times.join(', ')}])
X = distance.reshape(-1, 1)
X_train, X_test = X[:${nTrain}], X[${nTrain}:]
y_train, y_test = time[:${nTrain}], time[${nTrain}:]

def scores(name, model_or_value):
    for rows, Xr, yr in [("train", X_train, y_train), ("test", X_test, y_test)]:
        pred = (np.full(len(yr), model_or_value) if np.isscalar(model_or_value)
                else model_or_value.predict(Xr))
        print(f"{name:>14} on {rows:>5}: MSE = {mean_squared_error(yr, pred):6.1f}, "
              f"MAE = {mean_absolute_error(yr, pred):5.2f}, R² = {r2_score(yr, pred):6.3f}")

# A skewed target: a few long deliveries pull the mean above the median
print(f"training rows: mean {y_train.mean():.1f} min, median {np.median(y_train):.1f} min")
print(f"test rows:     mean {y_test.mean():.1f} min, median {np.median(y_test):.1f} min")

# The baselines learn their constant from the training rows only
mean_model = DummyRegressor(strategy="mean").fit(X_train, y_train)
median_model = DummyRegressor(strategy="median").fit(X_train, y_train)
scores("your constant", ${constant.toFixed(1)})
scores("mean", mean_model)
scores("median", median_model)
# On the test rows, r2_score compares with the mean of y_test, which no model knows in
# advance: any constant learned from other rows scores below 0 there.
${
	linear
		? `
linear = LinearRegression().fit(X_train, y_train)
scores("linear model", linear)
`
		: ''
}
# ${metric === 'mse' ? 'MSE' : 'MAE'} on the ${rows} rows for every constant
y_rows = y_${rows}
cs = np.linspace(0, 110, 221)
loss = [${lossFn}(y_rows, np.full(len(y_rows), c)) for c in cs]
fitted = ${strategy}_model.predict(X_test[:1])[0]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
ax1.scatter(distance[:${nTrain}], y_train, label="training rows")
ax1.scatter(distance[${nTrain}:], y_test, facecolors="none", edgecolors="tab:blue", label="test rows")
ax1.axhline(${constant}, color="g", label="your constant")
ax1.axhline(fitted, color="tab:orange", label="${strategy} of the training rows")${
		linear
			? `
ax1.plot([0, 8.5], linear.predict([[0], [8.5]]), "--", color="tab:purple", label="linear model")`
			: ''
	}
ax1.set(xlabel="distance (km)", ylabel="delivery time (min)")
ax1.legend()
ax2.plot(cs, loss, color="gray")
ax2.scatter([${constant}], [${lossFn}(y_rows, np.full(len(y_rows), ${constant.toFixed(1)}))], color="g", zorder=3, label="your constant")
ax2.axvline(fitted, color="tab:orange", linestyle=":", label="baseline (training rows)")
ax2.axvline(np.${strategy}(y_rows), color="gray", linestyle=":", label="best constant for these rows")
ax2.set(xlabel="constant (min)", ylabel="${metric === 'mse' ? 'MSE' : 'MAE'} on the ${rows} rows")
ax2.legend()
plt.show()
`;
};

export interface ClassificationParams {
	labels: number[];
	scores: number[];
	strategy: DummyStrategy;
	metric: ClassMetric;
}

const strategyNames: Record<DummyStrategy, string> = {
	most_frequent: 'always good',
	constant: 'always defective',
	uniform: 'coin flip',
	stratified: 'by share'
};

const metricCode: Record<ClassMetric, string> = {
	accuracy: 'accuracy',
	balancedAccuracy: 'balanced accuracy',
	f1: 'F1'
};

export const pythonClassification = ({
	labels,
	scores,
	strategy,
	metric
}: ClassificationParams) => `import numpy as np
from scipy.stats import binom
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score

# The 100 parts shown above: whether each was really defective (1), and the quality model's defect score
y = np.array([
${chunks(labels)}
])
scores = np.array([
${chunks(scores)}
])
X = np.zeros((len(y), 1))  # a baseline never looks at the part: any features would do

def report(name, pred):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    print(f"{name:>18}: accuracy {accuracy_score(y, pred):.3f}, "
          f"balanced accuracy {balanced_accuracy_score(y, pred):.3f}, "
          f"F1 {f1_score(y, pred, zero_division=0):.3f}  (TP={tp}, FP={fp}, FN={fn}, TN={tn})")

# The four rules. The random ones draw new flags with every seed;
# the app draws with its own generator, so its draw differs from this one.
rules = {
    "always good": DummyClassifier(strategy="most_frequent"),
    "always defective": DummyClassifier(strategy="constant", constant=1),
    "coin flip": DummyClassifier(strategy="uniform", random_state=0),
    "by share": DummyClassifier(strategy="stratified", random_state=0),
}
for name, rule in rules.items():
    rule.fit(X, y)
    report(name + (" (yours)" if name == "${strategyNames[strategy]}" else ""), rule.predict(X))
print("learned share of defective parts:", rules["by share"].class_prior_[1])

# On average over all draws: each part is flagged with probability p, so
# TP ~ Binomial(n_pos, p) and FP ~ Binomial(n_neg, p)
def expected_scores(p):
    n_pos, n_neg = int(y.sum()), int(len(y) - y.sum())
    tp = np.arange(n_pos + 1)[:, None]
    fp = np.arange(n_neg + 1)[None, :]
    weight = binom.pmf(tp, n_pos, p) * binom.pmf(fp, n_neg, p)
    f1 = np.sum(weight * 2 * tp / (tp + fp + n_pos))
    return (n_pos * p + n_neg * (1 - p)) / len(y), 0.5, f1

for name, p in [("coin flip", 0.5), ("by share", y.mean())]:
    acc, bal, f1 = expected_scores(p)
    print(f"{name:>18} on average: accuracy {acc:.3f}, balanced accuracy {bal:.3f}, F1 {f1:.3f}")

# The real model has to beat the best rule for the score you care about (${metricCode[metric]})
report("quality model", (scores >= ${QUALITY_THRESHOLD}).astype(int))
`;

/** Numbers in rows of twenty, indented like the rest of the snippet. */
function chunks(v: number[]): string {
	const rows: string[] = [];
	for (let i = 0; i < v.length; i += 20) rows.push('    ' + v.slice(i, i + 20).join(', ') + ',');
	return rows.join('\n');
}

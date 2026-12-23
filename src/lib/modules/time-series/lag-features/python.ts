import type { FeatureId, ModelKind } from './search.ts';

export interface Params {
	/** The whole series, daily from `start`. */
	values: number[];
	start: string;
	model: ModelKind;
	features: FeatureId[];
	/** Length of the test window (the last days of the series). */
	horizon: number;
}

/** pandas expression for each feature, on a series `s` with a daily DatetimeIndex. */
const COLUMN: Record<FeatureId, string> = {
	lag1: 'X["lag1"] = s.shift(1)',
	lag7: 'X["lag7"] = s.shift(7)',
	lag14: 'X["lag14"] = s.shift(14)',
	roll7: 'X["roll7"] = s.shift(1).rolling(7).mean()  # past days only',
	roll28: 'X["roll28"] = s.shift(1).rolling(28).mean()',
	dayOfWeek: 'X["dayOfWeek"] = s.index.day_of_week  # Monday = 0',
	weekend: 'X["weekend"] = (s.index.day_of_week >= 5).astype(int)',
	month: 'X["month"] = s.index.month',
	roll2Leaky: 'X["roll2Leaky"] = s.rolling(2).mean()  # LEAK: includes today'
};

const chunk = (v: number[], size: number) => {
	const rows: string[] = [];
	for (let i = 0; i < v.length; i += size)
		rows.push('    ' + v.slice(i, i + size).join(', ') + ',');
	return rows.join('\n');
};

export const python = ({ values, start, model, features, horizon }: Params) => {
	const leaky = features.includes('roll2Leaky');
	const none = features.length === 0;
	const make =
		model === 'linear'
			? 'LinearRegression()'
			: 'DecisionTreeRegressor(max_depth=6, min_samples_leaf=5, random_state=0)';
	const importLine =
		model === 'linear'
			? 'from sklearn.linear_model import LinearRegression'
			: 'from sklearn.tree import DecisionTreeRegressor';

	const head = `import numpy as np
import pandas as pd
${importLine}

# Daily zoo visitors (hundreds), the series shown above
values = [
${chunk(values, 20)}
]
y = pd.Series(values, index=pd.date_range("${start}", periods=len(values), freq="D"))

H = ${horizon}  # test window: the last ${horizon} days
fit_part, test = y.iloc[:-H], y.iloc[-H:]  # the model sees only the days before the test window
`;

	const naive = `
# Reference: seasonal naive, repeat the last week
naive = np.tile(fit_part.iloc[-7:].to_numpy(), H // 7)
print(f"seasonal naive: test MAE = {np.abs(test.to_numpy() - naive).mean():.2f}")
`;

	if (none) {
		return `${head}${naive}
# No features: the forecast is the training mean
mean_forecast = np.full(H, fit_part.mean())
print(f"training mean:  test MAE = {np.abs(test.to_numpy() - mean_forecast).mean():.2f}")
`;
	}

	const build = `
def make_features(s):
    """One row per day: lags and rolling means of PAST days, plus calendar columns."""
    X = pd.DataFrame(index=s.index)
${features.map((f) => '    ' + COLUMN[f]).join('\n')}
    return X


X_fit = make_features(fit_part).dropna()
model = ${make}.fit(X_fit, fit_part.loc[X_fit.index])
`;

	const oneStep = `
# One-step check: every row uses the TRUE previous values (what a careless backtest reports)
X_all = make_features(y)
one_step = model.predict(X_all.loc[test.index])
print(f"one-step check: test MAE = {np.abs(test.to_numpy() - one_step).mean():.2f}")
`;

	if (leaky) {
		return `${head}${naive}${build}${oneStep}
# A recursive forecast is impossible with this feature: the mean of today and yesterday
# needs today's value, which is exactly what you want to forecast.
# The one-step check looks excellent only because it peeks at the answer.
`;
	}

	return `${head}${naive}${build}
# Recursive forecast: predict one day, append the prediction, use it as "yesterday", continue
s = fit_part.copy()
forecast = []
for day in test.index:
    s = pd.concat([s, pd.Series([np.nan], index=[day])])
    row = make_features(s).iloc[[-1]]
    yhat = float(model.predict(row)[0])
    forecast.append(yhat)
    s.iloc[-1] = yhat
print(f"recursive:      test MAE = {np.abs(test.to_numpy() - np.array(forecast)).mean():.2f}")
${oneStep}${model === 'tree' ? '\n# A tree predicts averages of training targets, so it cannot follow a trend beyond them.\n# Ties between equally good splits may be broken differently than in the app: numbers can differ slightly.\n' : ''}`;
};

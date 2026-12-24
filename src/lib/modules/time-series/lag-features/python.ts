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

export interface DirectParams {
	values: number[];
	start: string;
	features: FeatureId[];
	horizon: number;
}

const CALENDAR: FeatureId[] = ['dayOfWeek', 'weekend', 'month'];

/** pandas expression for a calendar column of the dates `d` (the target days). */
const CAL_COLUMN: Partial<Record<FeatureId, string>> = {
	dayOfWeek: 'C["dayOfWeek"] = d.day_of_week  # Monday = 0',
	weekend: 'C["weekend"] = (d.day_of_week >= 5).astype(int)',
	month: 'C["month"] = d.month'
};

/** Second example: one linear model per horizon (direct) next to the recursive forecast. */
export const pythonDirect = ({ values, start, features, horizon }: DirectParams) => {
	const past = features.filter((f) => !CALENDAR.includes(f));
	const cal = features.filter((f) => CALENDAR.includes(f));
	const head = `import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

# Daily zoo visitors (hundreds), the series shown above
values = [
${chunk(values, 20)}
]
y = pd.Series(values, index=pd.date_range("${start}", periods=len(values), freq="D"))

H = ${horizon}  # test window: the last ${horizon} days
fit_part, test = y.iloc[:-H], y.iloc[-H:]
`;
	if (!features.length) {
		return `${head}
# No features: every model (recursive or direct) predicts the training mean
mean_forecast = np.full(H, fit_part.mean())
print(f"training mean: test MAE = {np.abs(test.to_numpy() - mean_forecast).mean():.2f}")
`;
	}
	const pastCols = past.length
		? past.map((f) => '    ' + COLUMN[f]).join('\n')
		: '    pass  # no lags or rolling means';
	const calCols = cal.length
		? cal.map((f) => '    ' + CAL_COLUMN[f]).join('\n')
		: '    pass  # no calendar columns';
	return `${head}

def past_features(s):
    """Row t: lags and rolling means of the days BEFORE t (known at the origin t)."""
    X = pd.DataFrame(index=s.index)
${pastCols}
    return X


def calendar(d):
    """Calendar columns of the TARGET days d."""
    C = pd.DataFrame(index=d)
${calCols}
    return C


# Origin = the first test day: its past features use only days before the test window
s_origin = pd.concat([fit_part, pd.Series([np.nan], index=test.index[:1])])
x_origin = past_features(s_origin).iloc[[-1]]
P = past_features(fit_part)

# Direct: one model per horizon h. The target is day t, the past features are those of the
# origin t - h + 1 (shift by h - 1), the calendar columns describe day t itself.
direct = []
for h in range(1, H + 1):
    X = pd.concat([P.shift(h - 1), calendar(fit_part.index)], axis=1).dropna()
    model_h = LinearRegression().fit(X, fit_part.loc[X.index])
    row = pd.concat([x_origin.reset_index(drop=True),
                     calendar(test.index[h - 1:h]).reset_index(drop=True)], axis=1)
    direct.append(float(model_h.predict(row)[0]))
    if h in (1, 7, 28):
        print(f"model for h = {h:2d}:", {c: round(float(w), 3) for c, w in zip(X.columns, model_h.coef_)})

# Recursive: the h = 1 model, its predictions fed back as lags
X1 = pd.concat([P, calendar(fit_part.index)], axis=1).dropna()
one_step = LinearRegression().fit(X1, fit_part.loc[X1.index])
s = fit_part.copy()
recursive = []
for day in test.index:
    s = pd.concat([s, pd.Series([np.nan], index=[day])])
    row = pd.concat([past_features(s).iloc[[-1]], calendar(s.index[-1:])], axis=1)
    s.iloc[-1] = float(one_step.predict(row)[0])
    recursive.append(s.iloc[-1])

err = lambda f: np.abs(test.to_numpy() - np.array(f)).mean()
print(f"recursive: test MAE = {err(recursive):.2f}")
print(f"direct:    test MAE = {err(direct):.2f}")
`;
};

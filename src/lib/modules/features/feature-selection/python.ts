export interface Params {
	/** Column names (features, then the target `rent` last in each row). */
	features: readonly string[];
	/** All 50 rows: the features, then the rent. Rows 0–29 are the training set. */
	rows: number[][];
	trainSize: number;
	/** The subset you chose (feature names). */
	yours: readonly string[];
	/** Number of features the forward selection should pick. */
	k: number;
}

const list = (v: readonly string[]) => '[' + v.map((s) => `"${s}"`).join(', ') + ']';

export const python = ({ features, rows, trainSize, yours, k }: Params) => {
	const data = rows.map((r) => '    [' + r.join(', ') + '],').join('\n');
	const sfs =
		k < features.length
			? `# The algorithm: greedy forward selection, scored by 5-fold CV on the training rows
sfs = SequentialFeatureSelector(
    LinearRegression(), n_features_to_select=${k}, direction="forward",
    scoring="neg_mean_squared_error", cv=cv,
).fit(train[features], train["rent"])
chosen = np.array(features)[sfs.get_support()].tolist()`
			: `# With all ${k} columns there is nothing left to select
chosen = features`;
	return `import numpy as np
import pandas as pd
from sklearn.feature_selection import SequentialFeatureSelector
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, cross_val_score

features = ${list(features)}
rows = [  # the 50 listings shown above, rent last
${data}
]
df = pd.DataFrame(rows, columns=features + ["rent"])
train, test = df.iloc[:${trainSize}], df.iloc[${trainSize}:]  # the test rows stay locked until the end
cv = KFold(5)  # no shuffling: the same folds as in the app


def rmse_cv(cols):
    """RMSE over the 5 CV folds of the training rows (root of the mean fold MSE)."""
    if not cols:
        return float("nan")
    mse = -cross_val_score(
        LinearRegression(), train[cols], train["rent"], cv=cv, scoring="neg_mean_squared_error"
    ).mean()
    return np.sqrt(mse)


mine = ${list(yours)}
${sfs}

for name, cols in [("yours", mine), ("algorithm", chosen)]:
    if not cols:
        print(f"{name}: no columns (the prediction is the mean rent)")
        continue
    m = LinearRegression().fit(train[cols], train["rent"])
    train_rmse = np.sqrt(np.mean((m.predict(train[cols]) - train["rent"]) ** 2))
    print(f"{name}: {cols}")
    print(f"  train RMSE {train_rmse:.1f}   CV RMSE {rmse_cv(cols):.1f}")
    # Only now, when you are done choosing: the locked test rows
    test_rmse = np.sqrt(np.mean((m.predict(test[cols]) - test["rent"]) ** 2))
    print(f"  test RMSE  {test_rmse:.1f}")
`;
};

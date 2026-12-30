import { OP_PY, type Construct, type Task } from '#lib/ml/features.ts';

export interface Params {
	/** One comment line that describes the data. */
	comment: string;
	task: Task;
	/** Python names of the three columns, in the order of `columns`. */
	names: string[];
	/** The three columns, each a list of values. */
	columns: number[][];
	y: number[];
	trainSize: number;
	/** Your constructed columns. */
	yours: Construct[];
	keepRaw: boolean;
	model: { kind: 'tree'; maxDepth: number } | { kind: 'linear' };
}

const list = (v: number[]) => `np.array([${v.join(', ')}])`;

export const python = ({
	comment,
	task,
	names,
	columns,
	y,
	trainSize,
	yours,
	keepRaw,
	model
}: Params) => {
	const clf = task === 'classification';
	const metric = clf ? 'accuracy' : 'RMSE';
	const expr = (c: Construct) => `${names[c.a]} ${OP_PY[c.op]} ${names[c.b]}`;
	const yourCols = [...(keepRaw ? names : []), ...yours.map(expr)];

	const imports =
		model.kind === 'tree'
			? `from sklearn.tree import ${clf ? 'DecisionTreeClassifier' : 'DecisionTreeRegressor'}`
			: clf
				? `import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler`
				: 'from sklearn.linear_model import LinearRegression';

	const makeModel =
		model.kind === 'tree'
			? `def make_model():
    return ${clf ? 'DecisionTreeClassifier' : 'DecisionTreeRegressor'}(max_depth=${model.maxDepth}, random_state=0)`
			: clf
				? `# Scaled columns and an almost absent penalty (scikit-learn 1.10 renamed C to alpha = 1/C)
WEAK = {"alpha": 1e-4} if tuple(int(v) for v in sklearn.__version__.split(".")[:2]) >= (1, 10) else {"C": 1e4}


def make_model():
    return make_pipeline(StandardScaler(), LogisticRegression(**WEAK, tol=1e-10, max_iter=10_000))`
				: `def make_model():
    return LinearRegression()`;

	return `import numpy as np
from sklearn.model_selection import KFold, cross_val_score
${imports}

# ${comment}
${names.map((n, j) => `${n} = ${list(columns[j])}`).join('\n')}
y = ${list(y)}
n_train = ${trainSize}  # the first ${trainSize} rows train the model, the other ${y.length - trainSize} test it


${makeModel}


def test_score(X):
    model = make_model().fit(X[:n_train], y[:n_train])
    pred = model.predict(X[n_train:])
    return ${clf ? 'np.mean(pred == y[n_train:])' : 'np.sqrt(np.mean((pred - y[n_train:]) ** 2))'}


X_raw = np.column_stack([${names.join(', ')}])
print(f"raw columns:  test ${metric} = {test_score(X_raw):.3f}")

# Your columns: a new column is just arithmetic on the raw ones
${
	yourCols.length
		? `X_yours = np.column_stack([${yourCols.join(', ')}])
print(f"your columns: test ${metric} = {test_score(X_yours):.3f}")`
		: '# (no columns chosen: switch the raw columns back on or build one)'
}

# The algorithm: add each pair and operator to the raw columns, score it by 5-fold CV
# on the training rows only
names = ${JSON.stringify(names)}
ops = {"+": np.add, "-": np.subtract, "*": np.multiply, "/": np.divide}


def cv_score(X):
    s = cross_val_score(make_model(), X[:n_train], y[:n_train], cv=KFold(5),
                        scoring="${clf ? 'accuracy' : 'neg_root_mean_squared_error'}")
    return ${clf ? 's.mean()' : '-s.mean()'}


raw = cv_score(X_raw)
print(f"\\nraw columns{'':>12} CV ${metric} = {raw:.3f}")
trials = []
for a in range(3):
    for b in range(a + 1, 3):
        for i, op, j in [(a, "+", b), (a, "-", b), (a, "*", b), (a, "/", b), (b, "/", a)]:
            col = ops[op](X_raw[:, i], X_raw[:, j])
            name = f"{names[i]} {op} {names[j]}"
            trials.append((name, cv_score(np.column_stack([X_raw, col])), col))
            print(f"  + {name:<20} CV ${metric} = {trials[-1][1]:.3f}")

best = ${clf ? 'max' : 'min'}(trials, key=lambda t: t[1])  # the first one on ties
if best[1] ${clf ? '>' : '<'} raw ${clf ? '+' : '-'} 1e-9 * max(1, abs(raw)):  # more than float noise
    X_best = np.column_stack([X_raw, best[2]])
    print(f"best: + {best[0]}, test ${metric} = {test_score(X_best):.3f}")
else:
    print("no new column beats the raw columns")
`;
};

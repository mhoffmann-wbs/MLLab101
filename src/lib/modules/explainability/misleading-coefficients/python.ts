import { randomPermutations } from '#lib/ml/explain.ts';
import { PY_COLUMNS, loanModel, pythonPreamble } from '../model.ts';
import { featuresOf, type Twin, type Units } from './variants.ts';

export interface Params {
	units: Units;
	twin: Twin;
}

/** The coefficient snippet: the same data, split and columns as the app, no boosted model. */
export const python = ({ units, twin }: Params) => {
	const cols = featuresOf(twin).map((f) => `"${PY_COLUMNS[f]}"`);
	const perms = randomPermutations(loanModel().Xtest.length, 5);
	return `${pythonPreamble(
		[
			'from sklearn.linear_model import LogisticRegression',
			'from sklearn.metrics import log_loss',
			'from sklearn.preprocessing import StandardScaler'
		],
		{ model: false }
	)}
cols = [${cols.join(', ')}]
Xtr, Xte = np.array(train[cols], dtype=float), np.array(test[cols], dtype=float)
${
	units === 'eur'
		? `Xtr[:, 0] *= 1000  # income in euros instead of thousands of euros
Xte[:, 0] *= 1000
`
		: ''
}
# C=1e6 is a practically unpenalised fit (plain log loss; the penalty argument changed between
# scikit-learn versions). Fitting on standardised columns is only a numerical convenience; dividing
# by the scale afterwards gives the coefficients for the columns as they are
scaler = StandardScaler().fit(Xtr)
clf = LogisticRegression(C=1e6, max_iter=10_000, tol=1e-10).fit(scaler.transform(Xtr), y_train)
w_std = clf.coef_[0]            # change in log-odds per standard deviation
w_raw = w_std / scaler.scale_   # change in log-odds per unit of the column
print("feature           raw w      per sd")
for name, wr, ws in zip(cols, w_raw, w_std):
    print(f"{name:<14} {wr:>11.7f} {ws:>9.3f}")

def predict_proba(X):
    return clf.predict_proba(scaler.transform(X))[:, 1]

p = predict_proba(Xte)
print(f"test accuracy {((p >= 0.5) == y_test).mean():.3f}, test log loss {log_loss(y_test, p):.4f}")

# Permutation importance on the test rows (rise of the log loss), with the same 5 shufflings as the app
perms = np.array([
${perms.map((p) => '    [' + p.join(', ') + '],').join('\n')}
])
base = log_loss(y_test, p)
print("permutation importance (mean rise in log loss):")
for j, name in enumerate(cols):
    rises = []
    for perm in perms:
        Xp = Xte.copy()
        Xp[:, j] = Xte[perm, j]
        rises.append(log_loss(y_test, predict_proba(Xp)) - base)
    print(f"{name:<14} {np.mean(rises):>8.3f}")
`;
};

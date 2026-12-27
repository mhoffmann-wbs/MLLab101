import { LOAN_MODEL, pythonPreamble } from '../model.ts';

export interface Params {
	/** Which rows the permutation importance is computed on. */
	rows: 'test' | 'train';
	/** Shuffle one column of the fitted model, or drop it and refit. */
	example?: 'shuffle' | 'drop';
}

const shuffle = (rows: Params['rows']) => `${pythonPreamble([
	'import matplotlib.pyplot as plt',
	'from sklearn.inspection import permutation_importance'
])}
X_eval, y_eval = X_${rows}, y_${rows}

# Permutation importance: shuffle one column at a time, 10 repeats, and record the drop in accuracy.
# sklearn draws its own shuffles, so these values differ a little from the app's.
result = permutation_importance(
    model, X_eval, y_eval, scoring="accuracy", n_repeats=10, random_state=0
)

# Built-in impurity importance of the boosted trees: identical to the app's values.
impurity = model.feature_importances_

print("computed on ${rows} rows")
print(f"{'feature':<14}{'permutation (mean ± std)':>26}{'impurity':>10}")
for i, name in enumerate(features):
    print(f"{name:<14}{result.importances_mean[i]:>16.3f} ± {result.importances_std[i]:.3f}{impurity[i]:>10.3f}")

order = np.argsort(result.importances_mean)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 3.2), sharey=True)
ax1.barh(np.array(features)[order], result.importances_mean[order],
         xerr=result.importances_std[order], color="tab:orange")
ax1.set_title("Permutation importance (${rows} rows)")
ax1.set_xlabel("drop in accuracy")
ax2.barh(np.array(features)[order], impurity[order], color="tab:blue")
ax2.set_title("Built-in impurity importance")
plt.tight_layout()
plt.show()
`;

const drop = () => `${pythonPreamble([
	'import matplotlib.pyplot as plt',
	'from sklearn.inspection import permutation_importance',
	'from sklearn.metrics import log_loss'
])}
def refit(columns):
    """The same boosted model, trained on the given columns only; returns its test log loss."""
    m = GradientBoostingClassifier(
        n_estimators=${LOAN_MODEL.nStages}, learning_rate=${LOAN_MODEL.learningRate}, max_depth=${LOAN_MODEL.maxDepth},
        min_samples_leaf=${LOAN_MODEL.minSamplesLeaf}, random_state=0
    ).fit(X_train[columns], y_train)
    return log_loss(y_test, m.predict_proba(X_test[columns])[:, 1])

# Drop-column importance: refit without each column, rise in test log loss (identical to the app)
base = refit(features)
drop = np.array([refit([c for c in features if c != f]) - base for f in features])

# Permutation importance of the full model on the same scale (log loss instead of accuracy).
# sklearn draws its own shuffles, so these values differ a little from the app's.
perm = permutation_importance(
    model, X_test, y_test, scoring="neg_log_loss", n_repeats=10, random_state=0
)

print(f"test log loss with all columns: {base:.3f}")
print(f"{'feature':<16}{'drop column':>12}{'permutation (mean ± std)':>27}")
for i, name in enumerate(features):
    print(f"{name:<16}{drop[i]:>+12.3f}{perm.importances_mean[i]:>17.3f} ± {perm.importances_std[i]:.3f}")
pair = [c for c in features if c not in ("years_in_job", "age")]
print(f"years_in_job and age dropped together: {refit(pair) - base:+.3f}")

order = np.argsort(drop)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 3.2), sharey=True, sharex=True)
ax1.barh(np.array(features)[order], drop[order], color="tab:orange")
ax1.set_title("Drop column (refit)")
ax1.set_xlabel("rise in test log loss")
ax2.barh(np.array(features)[order], perm.importances_mean[order],
         xerr=perm.importances_std[order], color="tab:purple")
ax2.set_title("Permutation (same model)")
ax2.set_xlabel("rise in test log loss")
plt.tight_layout()
plt.show()
`;

export const python = ({ rows, example = 'shuffle' }: Params) =>
	example === 'drop' ? drop() : shuffle(rows);

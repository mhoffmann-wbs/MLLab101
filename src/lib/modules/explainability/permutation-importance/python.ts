import { pythonPreamble } from '../model.ts';

export interface Params {
	/** Which rows the permutation importance is computed on. */
	rows: 'test' | 'train';
}

export const python = ({ rows }: Params) => `${pythonPreamble([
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

import type { LabeledPoint } from '#lib/ml/types.ts';

export interface Cell {
	C: number;
	gamma: number;
}

export interface Params {
	train: LabeledPoint[];
	test: LabeledPoint[];
	Cs: number[];
	gammas: number[];
	/** The cells you picked, in order (You mode); empty in Algorithm mode. */
	picks: Cell[];
}

const rows = (pts: LabeledPoint[]) => pts.map((p) => `    [${p.x1}, ${p.x2}]`).join(',\n');
const labels = (pts: LabeledPoint[]) => `[${pts.map((p) => p.label).join(', ')}]`;

export const python = ({ train, test, Cs, gammas, picks }: Params) => `import numpy as np
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score
from sklearn.svm import SVC

# Two interleaving half moons: 80 points to search on, 100 held-out test points
X_train = np.array([
${rows(train)},
])
y_train = np.array(${labels(train)})
X_test = np.array([
${rows(test)},
])
y_test = np.array(${labels(test)})

Cs = ${JSON.stringify(Cs)}
gammas = ${JSON.stringify(gammas)}
cv = StratifiedKFold(5)  # what GridSearchCV(cv=5) uses for classifiers
${
	picks.length
		? `
# Your picks: the mean 5-fold CV accuracy of each cell you opened, and its test accuracy
for C, gamma in [${picks.map((p) => `(${p.C}, ${p.gamma})`).join(', ')}]:
    svm = SVC(kernel="rbf", C=C, gamma=gamma, tol=1e-8)
    scores = cross_val_score(svm, X_train, y_train, cv=cv)
    test_acc = svm.fit(X_train, y_train).score(X_test, y_test)
    print(f"C={C:<5} gamma={gamma:<5} folds={scores.round(2)} mean={scores.mean():.3f} test={test_acc:.3f}")
`
		: ''
}
# The grid search tries all ${Cs.length * gammas.length} cells (C in the outer loop) and keeps the best mean CV accuracy
grid = GridSearchCV(SVC(kernel="rbf", tol=1e-8), {"C": Cs, "gamma": gammas}, cv=cv)
grid.fit(X_train, y_train)

table = grid.cv_results_["mean_test_score"].reshape(len(Cs), len(gammas))
print("mean CV accuracy (rows: C, columns: gamma)")
print("gamma  ", "  ".join(f"{g:>5}" for g in gammas))
for C, row in zip(Cs, table):
    print(f"C={C:<5}", "  ".join(f"{v:.3f}" for v in row))

print("best cell:", grid.best_params_, "CV accuracy:", round(grid.best_score_, 3))

# The honest last step: the test set was never used to choose anything
test_accuracy = grid.best_estimator_.score(X_test, y_test)
print("test accuracy of the best cell:", round(test_accuracy, 3))
`;

import type { LabeledPoint } from '#lib/ml/types.ts';
import type { Cell } from './search.ts';

export type { Cell };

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

export interface RandomParams {
	train: LabeledPoint[];
	test: LabeledPoint[];
	Cs: number[];
	gammas: number[];
	seed: number;
	/** The 20 log-uniform draws shown on the page. */
	draws: Cell[];
	/** The points you tried, in order (You mode); empty in Algorithm mode. */
	picks: Cell[];
	/** Landscape resolution (n × n cells) and the "good" CV accuracy. */
	n: number;
	good: number;
}

const pairs = (cells: Cell[]) => cells.map((c) => `(${c.C}, ${c.gamma})`);
const wrap = (items: string[], per = 5) =>
	Array.from(
		{ length: Math.ceil(items.length / per) },
		(_, i) => `    ${items.slice(i * per, i * per + per).join(', ')},`
	).join('\n');

export const pythonRandom = ({
	train,
	test,
	Cs,
	gammas,
	seed,
	draws,
	picks,
	n,
	good
}: RandomParams) => `import numpy as np
from sklearn.model_selection import GridSearchCV, StratifiedKFold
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
cv = StratifiedKFold(5)
svm = SVC(kernel="rbf", tol=1e-8)

# Grid search: ${Cs.length} values of C times ${gammas.length} values of gamma = ${Cs.length * gammas.length} machines
grid = GridSearchCV(svm, {"C": ${JSON.stringify(Cs)}, "gamma": ${JSON.stringify(gammas)}}, cv=cv)
grid.fit(X_train, y_train)

# Random search with the same budget: the ${draws.length} draws shown on the page (seed ${seed}),
# C log-uniform on [0.1, 100] and gamma log-uniform on [0.1, 10], rounded to 3 digits.
# scikit-learn draws its own points (other numbers) with
#   RandomizedSearchCV(svm, {"C": loguniform(0.1, 100), "gamma": loguniform(0.1, 10)},
#                      n_iter=${draws.length}, cv=cv, random_state=0)   # loguniform from scipy.stats
draws = [
${wrap(pairs(draws))}
]
rand = GridSearchCV(svm, [{"C": [C], "gamma": [g]} for C, g in draws], cv=cv)
rand.fit(X_train, y_train)
${
	picks.length
		? `
# Your picks, scored the same way
mine = GridSearchCV(svm, [{"C": [C], "gamma": [g]} for C, g in [${pairs(picks).join(', ')}]], cv=cv)
mine.fit(X_train, y_train)
`
		: ''
}
print("different gamma values tried: grid", len(set(${JSON.stringify(gammas)})),
      "random", len({g for _, g in draws}))
for name, search in [("grid", grid), ("random", rand)${picks.length ? ', ("yours", mine)' : ''}]:
    print(f"{name:<7} best {search.best_params_}  CV {search.best_score_:.3f}"
          f"  test {search.score(X_test, y_test):.3f}")

# How likely is a good draw? Scan the box on a ${n} x ${n} grid in log space (${n * n * 5} fits, a few seconds)
log_C = -1 + 3 * (np.arange(${n}) + 0.5) / ${n}
log_g = -1 + 2 * (np.arange(${n}) + 0.5) / ${n}
box = [{"C": [float(f"{10**c:.3g}")], "gamma": [float(f"{10**g:.3g}")]} for c in log_C for g in log_g]
scan = GridSearchCV(svm, box, cv=cv).fit(X_train, y_train).cv_results_["mean_test_score"]
q = np.mean(scan >= ${good} - 1e-9)
print(f"share of the box with CV >= ${good}: {q:.0%}, "
      f"chance that ${draws.length} draws hit it: {1 - (1 - q) ** ${draws.length}:.0%}")
`;

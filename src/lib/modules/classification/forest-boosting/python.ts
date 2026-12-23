import type { Leaf } from '#lib/data/classes.ts';

/** One of your stumps: the question and the step each side adds to the log-odds (learning rate included). */
export interface Stump {
	feature: 0 | 1;
	threshold: number;
	/** Step for "yes" (value ≤ threshold). */
	yes: number;
	/** Step for "no". */
	no: number;
}

export interface Params {
	train: Leaf[];
	test: Leaf[];
	learningRate: number;
	stumps: Stump[];
	nTrees: number;
	/** null = grow until every leaf is pure. */
	maxDepth: number | null;
	maxFeatures: 'sqrt' | 'all';
}

const num = (v: number, d: number) => Number(v.toFixed(d));
const rows = (pts: Leaf[]) => {
	const out: string[] = [];
	for (let i = 0; i < pts.length; i += 4)
		out.push(
			'    ' +
				pts
					.slice(i, i + 4)
					.map((p) => `[${p.x1}, ${p.x2}]`)
					.join(', ') +
				','
		);
	return out.join('\n');
};

export const python = ({
	train,
	test,
	learningRate,
	stumps,
	nTrees,
	maxDepth,
	maxFeatures
}: Params) => `import numpy as np
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, log_loss
from sklearn.tree import DecisionTreeClassifier

# The leaves shown above: length and width (cm); 0 = variety A, 1 = variety B
X = np.array([
${rows(train)}
])
y = np.array([${train.map((p) => p.label).join(', ')}])
X_test = np.array([
${rows(test)}
])
y_test = np.array([${test.map((p) => p.label).join(', ')}])

# --- Boosting -------------------------------------------------------------------------------
# Your stumps: (feature, threshold, step if "yes" (x <= threshold), step if "no").
# The steps already include the learning rate and come from the Newton rule: sum(residual) / sum(p * (1 - p)).
stumps = [
${stumps.map((s) => `    (${s.feature}, ${num(s.threshold, 3)}, ${num(s.yes, 4)}, ${num(s.no, 4)}),`).join('\n')}
]
p1 = y.mean()
F = np.full(len(y), np.log(p1 / (1 - p1)))  # start: log-odds of the class-1 share
for feature, threshold, yes, no in stumps:
    F += np.where(X[:, feature] <= threshold, yes, no)
your_p = 1 / (1 + np.exp(-F))
print(f"your boosting, {len(stumps)} stumps:    log loss = {log_loss(y, your_p):.3f}")

# The algorithm: the same learning rate, stumps (max_depth=1) that are chosen automatically
lr = ${num(learningRate, 3)}
gb = GradientBoostingClassifier(n_estimators=50, learning_rate=lr, max_depth=1, random_state=0).fit(X, y)
staged = [log_loss(y, p[:, 1]) for p in gb.staged_predict_proba(X)]
n = len(stumps)
if n:
    print(f"scikit-learn, {n} stumps:      log loss = {staged[n - 1]:.3f}")
print(f"scikit-learn, 50 stumps:      log loss = {staged[-1]:.3f}")
print(f"  test log loss after 50:     {log_loss(y_test, gb.predict_proba(X_test)[:, 1]):.3f}")

# --- Random forest ---------------------------------------------------------------------------
# Note: scikit-learn uses its own random number generator, so its bootstrap samples and trees differ
# from the ones drawn above. The accuracies come out close, not identical.
tree = DecisionTreeClassifier(random_state=0).fit(X, y)
forest = RandomForestClassifier(
    n_estimators=${nTrees},
    max_depth=${maxDepth ?? 'None'},
    max_features=${maxFeatures === 'sqrt' ? '"sqrt"' : 'None'},
    random_state=0,
).fit(X, y)
for name, model in [("one deep tree", tree), ("forest", forest)]:
    print(
        f"{name:14s} train accuracy = {accuracy_score(y, model.predict(X)):.0%},"
        f" test accuracy = {accuracy_score(y_test, model.predict(X_test)):.0%}"
    )
`;

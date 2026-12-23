import { argmax } from '#lib/ml/metrics.ts';
import { isLeaf, type TreeNode } from '#lib/ml/tree.ts';

export interface Params {
	example: 'seeds' | 'prints';
	x1: number[];
	x2: number[];
	y: number[];
	testX1: number[];
	testX2: number[];
	testY: number[];
	classNames: string[];
	criterion: 'gini' | 'entropy';
	/** null = grow until every leaf is pure. */
	maxDepth: number | null;
	/** Plot range of both features. */
	bounds: [[number, number], [number, number]];
	/** The tree you built, as nested conditions. */
	yours: TreeNode;
}

const SETUP = {
	seeds: {
		features: ['length', 'width'],
		labels: ['length (mm)', 'width (mm)'],
		what: 'seeds',
		intro: 'The seeds shown above: length and width in mm, kind'
	},
	prints: {
		features: ['width', 'height'],
		labels: ['width (cm)', 'height (cm)'],
		what: 'prints',
		intro: 'The photo prints shown above: width and height in cm, orientation'
	}
};

/** Your splits as a Python function with nested if/else. */
function yoursCode(node: TreeNode, indent: string, features: string[]): string {
	if (isLeaf(node) || !node.left || !node.right) return `${indent}return ${argmax(node.value)}\n`;
	const t = Number(node.threshold!.toFixed(4));
	return (
		`${indent}if x[${node.feature}] <= ${t}:  # ${features[node.feature!]}\n` +
		yoursCode(node.left, indent + '    ', features) +
		`${indent}else:\n` +
		yoursCode(node.right, indent + '    ', features)
	);
}

/** The prints only: one extra column, height − width, turns the staircase into a single question. */
const diffFeature = `
# A tree only cuts parallel to the axes. Give it the column height - width,
# and one question (a stump) draws the diagonal exactly.
def with_diff(X):
    return np.column_stack([X, X[:, 1] - X[:, 0]])

stump = DecisionTreeClassifier(max_depth=1).fit(with_diff(X_train), y_train)
print(export_text(stump, feature_names=["width", "height", "height - width"]))
print(f"stump on height - width   train accuracy: {stump.score(with_diff(X_train), y_train):.3f}"
      f"   test accuracy: {stump.score(with_diff(X_test), y_test):.3f}")
`;

export const python = ({
	example,
	x1,
	x2,
	y,
	testX1,
	testX2,
	testY,
	classNames,
	criterion,
	maxDepth,
	bounds,
	yours
}: Params) => {
	const S = SETUP[example];
	const kinds = classNames.map((n, i) => `${i} = ${n}`).join(', ');
	return `import numpy as np
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier, export_text

# ${S.intro} ${kinds}
X_train = np.column_stack([
    [${x1.join(', ')}],
    [${x2.join(', ')}],
])
y_train = np.array([${y.join(', ')}])
# Held-out ${S.what} the tree never sees while it grows
X_test = np.column_stack([
    [${testX1.join(', ')}],
    [${testX2.join(', ')}],
])
y_test = np.array([${testY.join(', ')}])
kinds = [${classNames.map((n) => `"${n}"`).join(', ')}]

# CART: at every node the split with the largest impurity decrease
tree = DecisionTreeClassifier(criterion="${criterion}", max_depth=${maxDepth ?? 'None'}, random_state=0)
tree.fit(X_train, y_train)
print(export_text(tree, feature_names=[${S.features.map((f) => `"${f}"`).join(', ')}]))
print(f"CART   train accuracy: {tree.score(X_train, y_train):.3f}   test accuracy: {tree.score(X_test, y_test):.3f}")
print("depth:", tree.get_depth(), "  leaves:", tree.get_n_leaves())

# The tree you built by hand, as plain conditions
def yours(x):
${yoursCode(yours, '    ', S.features)}
pred_train = np.array([yours(x) for x in X_train])
pred_test = np.array([yours(x) for x in X_test])
print(f"yours  train accuracy: {(pred_train == y_train).mean():.3f}   test accuracy: {(pred_test == y_test).mean():.3f}")
${example === 'prints' ? diffFeature : ''}
# Decision regions of CART, training ${S.what} filled, test ${S.what} hollow
gx, gy = np.meshgrid(np.linspace(${bounds[0][0]}, ${bounds[0][1]}, 200), np.linspace(${bounds[1][0]}, ${bounds[1][1]}, 200))
regions = tree.predict(np.column_stack([gx.ravel(), gy.ravel()])).reshape(gx.shape)
fig, ax = plt.subplots(figsize=(6, 4.5))
ax.contourf(gx, gy, regions, levels=np.arange(len(kinds) + 1) - 0.5, alpha=0.2, cmap="viridis")
for k, name in enumerate(kinds):
    ax.scatter(*X_train[y_train == k].T, label=name)
    ax.scatter(*X_test[y_test == k].T, facecolors="none", edgecolors=f"C{k}", marker="s")
${example === 'prints' ? `ax.plot([${bounds[0][0]}, ${bounds[0][1]}], [${bounds[0][0]}, ${bounds[0][1]}], "k--", lw=1, label="height = width")\n` : ''}ax.set_xlabel("${S.labels[0]}")
ax.set_ylabel("${S.labels[1]}")
ax.set_title("CART regions (filled = train, hollow = test)")
ax.legend()
plt.tight_layout()
plt.show()
`;
};

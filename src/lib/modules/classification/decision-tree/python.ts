import { argmax } from '#lib/ml/metrics.ts';
import { isLeaf, type TreeNode } from '#lib/ml/tree.ts';

export interface Params {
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
	/** The tree you built, as nested conditions. */
	yours: TreeNode;
}

const FEATURES = ['length', 'width'];

/** Your splits as a Python function with nested if/else. */
function yoursCode(node: TreeNode, indent: string): string {
	if (isLeaf(node) || !node.left || !node.right) return `${indent}return ${argmax(node.value)}\n`;
	const t = Number(node.threshold!.toFixed(4));
	return (
		`${indent}if x[${node.feature}] <= ${t}:  # ${FEATURES[node.feature!]}\n` +
		yoursCode(node.left, indent + '    ') +
		`${indent}else:\n` +
		yoursCode(node.right, indent + '    ')
	);
}

export const python = ({
	x1,
	x2,
	y,
	testX1,
	testX2,
	testY,
	classNames,
	criterion,
	maxDepth,
	yours
}: Params) => `import numpy as np
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier, export_text

# The seeds shown above: length and width in mm, kind 0 = ${classNames
	.join(', ')
	.split(', ')
	.map((n, i) => (i === 0 ? n : `${i} = ${n}`))
	.join(', ')}
X_train = np.column_stack([
    [${x1.join(', ')}],
    [${x2.join(', ')}],
])
y_train = np.array([${y.join(', ')}])
# Held-out seeds the tree never sees while it grows
X_test = np.column_stack([
    [${testX1.join(', ')}],
    [${testX2.join(', ')}],
])
y_test = np.array([${testY.join(', ')}])
kinds = [${classNames.map((n) => `"${n}"`).join(', ')}]

# CART: at every node the split with the largest impurity decrease
tree = DecisionTreeClassifier(criterion="${criterion}", max_depth=${maxDepth ?? 'None'}, random_state=0)
tree.fit(X_train, y_train)
print(export_text(tree, feature_names=["length", "width"]))
print(f"CART   train accuracy: {tree.score(X_train, y_train):.3f}   test accuracy: {tree.score(X_test, y_test):.3f}")
print("depth:", tree.get_depth(), "  leaves:", tree.get_n_leaves())

# The tree you built by hand, as plain conditions
def yours(x):
${yoursCode(yours, '    ')}
pred_train = np.array([yours(x) for x in X_train])
pred_test = np.array([yours(x) for x in X_test])
print(f"yours  train accuracy: {(pred_train == y_train).mean():.3f}   test accuracy: {(pred_test == y_test).mean():.3f}")

# Decision regions of CART, training seeds filled, test seeds hollow
gx, gy = np.meshgrid(np.linspace(0, 14, 200), np.linspace(0, 12, 200))
regions = tree.predict(np.column_stack([gx.ravel(), gy.ravel()])).reshape(gx.shape)
fig, ax = plt.subplots(figsize=(6, 4.5))
ax.contourf(gx, gy, regions, levels=np.arange(len(kinds) + 1) - 0.5, alpha=0.2, cmap="viridis")
for k, name in enumerate(kinds):
    ax.scatter(*X_train[y_train == k].T, label=name)
    ax.scatter(*X_test[y_test == k].T, facecolors="none", edgecolors=f"C{k}", marker="s")
ax.set_xlabel("length (mm)")
ax.set_ylabel("width (mm)")
ax.set_title("CART regions (filled = train, hollow = test)")
ax.legend()
plt.tight_layout()
plt.show()
`;

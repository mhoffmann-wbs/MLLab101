import type { Matrix } from './linalg.ts';
import { argmax } from './metrics.ts';

/**
 * CART decision trees as in sklearn's `DecisionTreeClassifier` / `DecisionTreeRegressor`:
 * binary splits "x[feature] ≤ threshold" (true → left), thresholds halfway between neighbouring
 * values, and at every node the split with the largest impurity decrease.
 */
export type Criterion = 'gini' | 'entropy' | 'squared_error';

export interface NodeStats {
	/** Number of training samples in the node. */
	n: number;
	/** Class counts (classification) or [mean] (regression). */
	value: number[];
	impurity: number;
}

export interface TreeNode extends NodeStats {
	depth: number;
	/** Only on inner nodes. */
	feature?: number;
	threshold?: number;
	left?: TreeNode;
	right?: TreeNode;
}

export const isLeaf = (node: TreeNode) => node.left === undefined;

/** A split you choose by hand; `null` children are leaves. */
export interface SplitSpec {
	feature: number;
	threshold: number;
	left?: SplitSpec | null;
	right?: SplitSpec | null;
}

export interface TreeOptions {
	criterion?: Criterion;
	/** Number of classes (classification only). */
	nClasses?: number;
	maxDepth?: number;
	minSamplesSplit?: number;
	minSamplesLeaf?: number;
	/** Features to consider at each node (random forests); default: all, in order. */
	featureSampler?: (nFeatures: number) => number[];
}

const EPS = Number.EPSILON;

/** Gini 1 − Σp², entropy −Σp·log₂p from class counts. */
export function classImpurity(counts: ArrayLike<number>, n: number, criterion: Criterion): number {
	if (n === 0) return 0;
	let s = 0;
	for (let k = 0; k < counts.length; k++) {
		const p = counts[k] / n;
		if (p === 0) continue;
		s += criterion === 'entropy' ? -p * Math.log2(p) : p * p;
	}
	return criterion === 'entropy' ? s : 1 - s;
}

/** Impurity and value of the samples `idx`. */
export function nodeStats(
	y: ArrayLike<number>,
	idx: ArrayLike<number>,
	criterion: Criterion,
	nClasses = 2
): NodeStats {
	const n = idx.length;
	if (criterion === 'squared_error') {
		let s = 0;
		for (let i = 0; i < n; i++) s += y[idx[i]];
		const m = n ? s / n : 0;
		let v = 0;
		for (let i = 0; i < n; i++) v += (y[idx[i]] - m) ** 2;
		return { n, value: [m], impurity: n ? v / n : 0 };
	}
	const counts = new Array<number>(nClasses).fill(0);
	for (let i = 0; i < n; i++) counts[y[idx[i]]]++;
	return { n, value: counts, impurity: classImpurity(counts, n, criterion) };
}

/** Parent impurity minus the size-weighted impurity of the two children. */
export const impurityDecrease = (parent: NodeStats, left: NodeStats, right: NodeStats) =>
	parent.impurity - (left.n / parent.n) * left.impurity - (right.n / parent.n) * right.impurity;

export interface SplitResult {
	feature: number;
	threshold: number;
	gain: number;
	left: NodeStats;
	right: NodeStats;
}

/** Statistics of one given split of the samples `idx` (used while you drag a threshold). */
export function evaluateSplit(
	X: Matrix,
	y: ArrayLike<number>,
	idx: ArrayLike<number>,
	feature: number,
	threshold: number,
	criterion: Criterion,
	nClasses = 2
): SplitResult {
	const parent = nodeStats(y, idx, criterion, nClasses);
	const l: number[] = [];
	const r: number[] = [];
	for (let i = 0; i < idx.length; i++) (X[idx[i]][feature] <= threshold ? l : r).push(idx[i]);
	const left = nodeStats(y, l, criterion, nClasses);
	const right = nodeStats(y, r, criterion, nClasses);
	return { feature, threshold, gain: impurityDecrease(parent, left, right), left, right };
}

/** Midpoints between neighbouring distinct values of one feature: every useful threshold. */
export function candidateThresholds(X: Matrix, idx: ArrayLike<number>, feature: number): number[] {
	const vals = [...new Set(Array.from(idx, (i) => X[i][feature]))].sort((a, b) => a - b);
	const out: number[] = [];
	for (let k = 1; k < vals.length; k++) out.push(midpoint(vals[k - 1], vals[k]));
	return out;
}

// sklearn's rule: halfway, unless rounding lands on the upper value
function midpoint(a: number, b: number) {
	const t = a / 2 + b / 2;
	return t === b || !Number.isFinite(t) ? a : t;
}

/**
 * The best split of the samples `idx` on the given features (default: all), or null if no
 * split leaves `minSamplesLeaf` samples on both sides. Like sklearn, it returns the best split
 * even when its gain is zero; ties keep the first feature and the lowest threshold.
 */
export function bestSplit(
	X: Matrix,
	y: ArrayLike<number>,
	idx: ArrayLike<number>,
	{
		criterion = 'gini',
		nClasses = 2,
		minSamplesLeaf = 1,
		features
	}: { criterion?: Criterion; nClasses?: number; minSamplesLeaf?: number; features?: number[] } = {}
): SplitResult | null {
	const n = idx.length;
	const p = X[0]?.length ?? 0;
	const parent = nodeStats(y, idx, criterion, nClasses);
	const reg = criterion === 'squared_error';
	let best: SplitResult | null = null;
	for (const f of features ?? Array.from({ length: p }, (_, j) => j)) {
		const order = Array.from(idx).sort((a, b) => X[a][f] - X[b][f]);
		// Running sums for the left side; the right side is total − left
		const cl = new Array<number>(nClasses).fill(0);
		const ct = reg ? [] : parent.value.slice();
		let sl = 0;
		let sql = 0;
		let st = 0;
		let sqt = 0;
		if (reg)
			for (const i of order) {
				st += y[i];
				sqt += y[i] ** 2;
			}
		for (let k = 0; k < n - 1; k++) {
			const i = order[k];
			if (reg) {
				sl += y[i];
				sql += y[i] ** 2;
			} else cl[y[i]]++;
			const a = X[i][f];
			const b = X[order[k + 1]][f];
			if (b <= a + 1e-7) continue; // sklearn's FEATURE_THRESHOLD
			const nl = k + 1;
			const nr = n - nl;
			if (nl < minSamplesLeaf || nr < minSamplesLeaf) continue;
			let left: NodeStats;
			let right: NodeStats;
			if (reg) {
				const ml = sl / nl;
				const mr = (st - sl) / nr;
				left = { n: nl, value: [ml], impurity: Math.max(0, sql / nl - ml * ml) };
				right = { n: nr, value: [mr], impurity: Math.max(0, (sqt - sql) / nr - mr * mr) };
			} else {
				const cr = ct.map((c, j) => c - cl[j]);
				left = { n: nl, value: cl.slice(), impurity: classImpurity(cl, nl, criterion) };
				right = { n: nr, value: cr, impurity: classImpurity(cr, nr, criterion) };
			}
			const gain = impurityDecrease(parent, left, right);
			if (!best || gain > best.gain + 1e-12) {
				best = { feature: f, threshold: midpoint(a, b), gain, left, right };
			}
		}
	}
	return best;
}

function partition(X: Matrix, idx: number[], feature: number, threshold: number) {
	const l: number[] = [];
	const r: number[] = [];
	for (const i of idx) (X[i][feature] <= threshold ? l : r).push(i);
	return [l, r];
}

/**
 * Grow a tree greedily. `indices` (default: all rows) may repeat rows, which is how bootstrap
 * samples are passed in. A node stays a leaf when it is pure, too deep or too small.
 */
export function growTree(
	X: Matrix,
	y: ArrayLike<number>,
	{
		criterion = 'gini',
		nClasses = 2,
		maxDepth = Infinity,
		minSamplesSplit = 2,
		minSamplesLeaf = 1,
		featureSampler
	}: TreeOptions = {},
	indices?: number[]
): TreeNode {
	const p = X[0]?.length ?? 0;
	const grow = (idx: number[], depth: number): TreeNode => {
		const node: TreeNode = { ...nodeStats(y, idx, criterion, nClasses), depth };
		if (
			depth >= maxDepth ||
			idx.length < minSamplesSplit ||
			idx.length < 2 * minSamplesLeaf ||
			node.impurity <= EPS
		)
			return node;
		const split = bestSplit(X, y, idx, {
			criterion,
			nClasses,
			minSamplesLeaf,
			features: featureSampler?.(p)
		});
		if (!split) return node;
		const [l, r] = partition(X, idx, split.feature, split.threshold);
		node.feature = split.feature;
		node.threshold = split.threshold;
		node.left = grow(l, depth + 1);
		node.right = grow(r, depth + 1);
		return node;
	};
	return grow(indices ?? Array.from({ length: X.length }, (_, i) => i), 0);
}

/** The tree defined by your own splits, with the statistics of every node filled in. */
export function treeFromSpec(
	X: Matrix,
	y: ArrayLike<number>,
	spec: SplitSpec | null,
	criterion: Criterion = 'gini',
	nClasses = 2
): TreeNode {
	const build = (s: SplitSpec | null | undefined, idx: number[], depth: number): TreeNode => {
		const node: TreeNode = { ...nodeStats(y, idx, criterion, nClasses), depth };
		if (!s) return node;
		const [l, r] = partition(X, idx, s.feature, s.threshold);
		node.feature = s.feature;
		node.threshold = s.threshold;
		node.left = build(s.left, l, depth + 1);
		node.right = build(s.right, r, depth + 1);
		return node;
	};
	return build(
		spec,
		Array.from({ length: X.length }, (_, i) => i),
		0
	);
}

/** The leaf a row falls into. */
export function leafOf(tree: TreeNode, row: ArrayLike<number>): TreeNode {
	let node = tree;
	while (node.left && node.right) {
		node = row[node.feature!] <= node.threshold! ? node.left : node.right;
	}
	return node;
}

/** Class probabilities (share of each class in the leaf). An empty leaf predicts uniformly. */
export function treeProba(tree: TreeNode, row: ArrayLike<number>): number[] {
	const leaf = leafOf(tree, row);
	return leaf.value.map((c) => (leaf.n ? c / leaf.n : 1 / leaf.value.length));
}

/** Majority class of the leaf (classification) or its mean (regression). */
export function treePredict(tree: TreeNode, row: ArrayLike<number>, regression = false): number {
	const leaf = leafOf(tree, row);
	return regression ? leaf.value[0] : argmax(leaf.value);
}

export function treeDepth(tree: TreeNode): number {
	return tree.left && tree.right ? 1 + Math.max(treeDepth(tree.left), treeDepth(tree.right)) : 0;
}

export function leafCount(tree: TreeNode): number {
	return tree.left && tree.right ? leafCount(tree.left) + leafCount(tree.right) : 1;
}

/** Every node, depth first, left before right (the order sklearn numbers its nodes). */
export function nodesOf(tree: TreeNode): TreeNode[] {
	const out: TreeNode[] = [];
	const walk = (n: TreeNode) => {
		out.push(n);
		if (n.left && n.right) {
			walk(n.left);
			walk(n.right);
		}
	};
	walk(tree);
	return out;
}

export type Box = [[number, number], [number, number]];

/**
 * For a tree on two features: the line segment of every split inside `bounds`, clipped to the
 * region of its node, and the rectangle of every leaf. This is what the split lines and
 * coloured regions in a 2-D plot are drawn from.
 */
export function treeGeometry(tree: TreeNode, bounds: Box) {
	const segments: { node: TreeNode; x1: number; y1: number; x2: number; y2: number }[] = [];
	const leaves: { node: TreeNode; box: Box }[] = [];
	const walk = (n: TreeNode, box: Box) => {
		if (!n.left || !n.right) {
			leaves.push({ node: n, box });
			return;
		}
		const f = n.feature!;
		const t = Math.min(box[f][1], Math.max(box[f][0], n.threshold!));
		if (f === 0) segments.push({ node: n, x1: t, y1: box[1][0], x2: t, y2: box[1][1] });
		else segments.push({ node: n, x1: box[0][0], y1: t, x2: box[0][1], y2: t });
		const lo = box.map((r) => [...r]) as Box;
		const hi = box.map((r) => [...r]) as Box;
		lo[f][1] = t;
		hi[f][0] = t;
		walk(n.left, lo);
		walk(n.right, hi);
	};
	walk(tree, bounds);
	return { segments, leaves };
}

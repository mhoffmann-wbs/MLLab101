import type { Matrix } from './linalg.ts';
import { argmax, logLoss, sigmoid } from './metrics.ts';
import { createRng } from './rng.ts';
import {
	growTree,
	leafOf,
	treeFromSpec,
	treeProba,
	type Criterion,
	type SplitSpec,
	type TreeNode
} from './tree.ts';

// --- Random forest ------------------------------------------------------------

export interface ForestOptions {
	nTrees?: number;
	criterion?: Criterion;
	nClasses?: number;
	maxDepth?: number;
	minSamplesLeaf?: number;
	/** Features tried at each split: 'sqrt' (sklearn's default for classifiers), a count, or 'all'. */
	maxFeatures?: 'sqrt' | 'all' | number;
	bootstrap?: boolean;
	seed?: number;
}

export interface Forest {
	trees: TreeNode[];
	/** The rows (with repeats) each tree was trained on. */
	samples: number[][];
}

/**
 * A random forest (sklearn `RandomForestClassifier`): every tree grows on a bootstrap sample of
 * the rows and tries a random subset of the features at each split. The randomness comes from
 * `createRng(seed)`, so the trees differ from sklearn's, but the procedure is the same.
 */
export function fitForest(
	X: Matrix,
	y: ArrayLike<number>,
	{
		nTrees = 25,
		criterion = 'gini',
		nClasses = 2,
		maxDepth = Infinity,
		minSamplesLeaf = 1,
		maxFeatures = 'sqrt',
		bootstrap = true,
		seed = 1
	}: ForestOptions = {}
): Forest {
	const rng = createRng(seed);
	const n = X.length;
	const p = X[0]?.length ?? 0;
	const k =
		maxFeatures === 'all'
			? p
			: maxFeatures === 'sqrt'
				? Math.max(1, Math.floor(Math.sqrt(p)))
				: Math.min(p, maxFeatures);
	const featureSampler = (nf: number) => {
		const f = Array.from({ length: nf }, (_, j) => j);
		for (let j = 0; j < k; j++) {
			const r = j + Math.floor(rng.next() * (nf - j));
			[f[j], f[r]] = [f[r], f[j]];
		}
		return f.slice(0, k);
	};
	const trees: TreeNode[] = [];
	const samples: number[][] = [];
	for (let t = 0; t < nTrees; t++) {
		const idx = bootstrap
			? Array.from({ length: n }, () => Math.floor(rng.next() * n))
			: Array.from({ length: n }, (_, i) => i);
		samples.push(idx);
		trees.push(
			growTree(
				X,
				y,
				{
					criterion,
					nClasses,
					maxDepth,
					minSamplesLeaf,
					featureSampler: k < p ? featureSampler : undefined
				},
				idx
			)
		);
	}
	return { trees, samples };
}

/** Mean of the trees' class probabilities (sklearn averages probabilities, not votes). */
export function forestProba(forest: Forest, row: ArrayLike<number>, nTrees?: number): number[] {
	const trees = forest.trees.slice(0, nTrees ?? forest.trees.length);
	const sum = treeProba(trees[0], row).map(() => 0);
	for (const t of trees) treeProba(t, row).forEach((v, j) => (sum[j] += v / trees.length));
	return sum;
}

export function forestPredict(forest: Forest, row: ArrayLike<number>, nTrees?: number): number {
	return argmax(forestProba(forest, row, nTrees));
}

/** Regression forest (criterion 'squared_error'): the mean of the trees' leaf means. */
export function forestRegress(forest: Forest, row: ArrayLike<number>, nTrees?: number): number {
	const trees = forest.trees.slice(0, nTrees ?? forest.trees.length);
	let s = 0;
	for (const t of trees) s += leafOf(t, row).value[0];
	return s / trees.length;
}

// --- Gradient boosting --------------------------------------------------------

export type BoostLoss = 'squared_error' | 'log_loss';

/**
 * A gradient-boosted model, as in sklearn's `GradientBoostingRegressor` (squared error) and
 * `GradientBoostingClassifier` (log loss, binary). The raw score is
 * init + learningRate · Σ (value of the leaf each stage's tree puts the row in);
 * for log loss it is the log-odds of class 1.
 */
export interface Booster {
	loss: BoostLoss;
	init: number;
	learningRate: number;
	/** Regression trees; leaf `value[0]` is the step that leaf adds (before the learning rate). */
	stages: TreeNode[];
}

/** Starting score: the mean (squared error) or the log-odds of the class-1 share (log loss). */
export function initialScore(y: ArrayLike<number>, loss: BoostLoss): number {
	let s = 0;
	for (let i = 0; i < y.length; i++) s += y[i];
	const m = s / y.length;
	return loss === 'squared_error' ? m : Math.log(m / (1 - m));
}

export function emptyBooster(y: ArrayLike<number>, loss: BoostLoss, learningRate = 0.1): Booster {
	return { loss, init: initialScore(y, loss), learningRate, stages: [] };
}

/** Raw score after the first `nStages` stages (default: all). */
export function boostRaw(b: Booster, row: ArrayLike<number>, nStages = b.stages.length): number {
	let f = b.init;
	for (let s = 0; s < nStages; s++) f += b.learningRate * leafOf(b.stages[s], row).value[0];
	return f;
}

/** Prediction: the raw score (squared error) or P(y = 1) (log loss). */
export function boostPredict(b: Booster, row: ArrayLike<number>, nStages?: number): number {
	const f = boostRaw(b, row, nStages);
	return b.loss === 'squared_error' ? f : sigmoid(f);
}

/** What the next stage fits: y − prediction (the negative gradient of either loss). */
export function boostResiduals(b: Booster, X: Matrix, y: ArrayLike<number>): number[] {
	return X.map((row, i) => y[i] - boostPredict(b, row));
}

/** Mean squared error or mean log loss after the first `nStages` stages. */
export function boostLoss(b: Booster, X: Matrix, y: ArrayLike<number>, nStages?: number): number {
	const pred = X.map((row) => boostPredict(b, row, nStages));
	if (b.loss === 'log_loss') return logLoss(y, pred);
	let s = 0;
	for (let i = 0; i < X.length; i++) s += (y[i] - pred[i]) ** 2;
	return s / X.length;
}

/**
 * Add one stage. The tree is fitted to the current residuals: your own splits if `spec` is
 * given, otherwise the best tree of depth `maxDepth`. For log loss every leaf value is then
 * replaced by one Newton step, Σ residual / Σ p(1 − p), as sklearn does.
 */
export function addStage(
	b: Booster,
	X: Matrix,
	y: ArrayLike<number>,
	{
		spec,
		maxDepth = 1,
		minSamplesLeaf = 1
	}: { spec?: SplitSpec | null; maxDepth?: number; minSamplesLeaf?: number } = {}
): Booster {
	const r = boostResiduals(b, X, y);
	const tree =
		spec === undefined
			? growTree(X, r, { criterion: 'squared_error', maxDepth, minSamplesLeaf })
			: treeFromSpec(X, r, spec, 'squared_error');
	if (b.loss === 'log_loss') {
		const num = new Map<TreeNode, number>();
		const den = new Map<TreeNode, number>();
		X.forEach((row, i) => {
			const leaf = leafOf(tree, row);
			const p = y[i] - r[i];
			num.set(leaf, (num.get(leaf) ?? 0) + r[i]);
			den.set(leaf, (den.get(leaf) ?? 0) + p * (1 - p));
		});
		const update = (n: TreeNode) => {
			if (n.left && n.right) {
				update(n.left);
				update(n.right);
			} else {
				const d = den.get(n) ?? 0;
				n.value = [Math.abs(d) < 1e-150 ? 0 : (num.get(n) ?? 0) / d];
			}
		};
		update(tree);
	}
	return { ...b, stages: [...b.stages, tree] };
}

/** Fit `nStages` stages from scratch. Booster prefixes (nStages argument) give the path. */
export function fitBoosting(
	X: Matrix,
	y: ArrayLike<number>,
	{
		loss = 'log_loss',
		nStages = 50,
		learningRate = 0.1,
		maxDepth = 1,
		minSamplesLeaf = 1
	}: {
		loss?: BoostLoss;
		nStages?: number;
		learningRate?: number;
		maxDepth?: number;
		minSamplesLeaf?: number;
	} = {}
): Booster {
	let b = emptyBooster(y, loss, learningRate);
	for (let s = 0; s < nStages; s++) b = addStage(b, X, y, { maxDepth, minSamplesLeaf });
	return b;
}

import type { Matrix } from './linalg.ts';
import { createRng } from './rng.ts';
import type { TreeNode } from './tree.ts';

/**
 * Model explanation and fairness. Every function takes the model as a black box,
 * `predict(X) → one number per row` (a probability, a class or a regression value), so the
 * same code explains a forest, a boosted model or a linear model.
 */
export type Predict = (X: Matrix) => number[];
/** A score where higher is better (accuracy, R², AUC, …). */
export type Score = (yTrue: ArrayLike<number>, yPred: ArrayLike<number>) => number;

/** A copy of X whose column `feature` is reordered by `perm` (row i gets row perm[i]'s value). */
export function permuteColumn(X: Matrix, feature: number, perm: ArrayLike<number>): Matrix {
	return X.map((row, i) => {
		const r = row.slice();
		r[feature] = X[perm[i]][feature];
		return r;
	});
}

/** A copy of X with column `feature` set to `value` in every row. */
export function setColumn(X: Matrix, feature: number, value: number): Matrix {
	return X.map((row) => {
		const r = row.slice();
		r[feature] = value;
		return r;
	});
}

/** `count` random orderings of 0…n−1 (Fisher–Yates), from `createRng(seed)`. */
export function randomPermutations(n: number, count: number, seed = 1): number[][] {
	const rng = createRng(seed);
	return Array.from({ length: count }, () => {
		const p = Array.from({ length: n }, (_, i) => i);
		for (let i = n - 1; i > 0; i--) {
			const j = Math.floor(rng.next() * (i + 1));
			[p[i], p[j]] = [p[j], p[i]];
		}
		return p;
	});
}

export interface PermutationImportance {
	/** Score with no column shuffled. */
	baseline: number;
	/** importances[feature][repeat] = baseline − score with that feature shuffled. */
	importances: number[][];
	mean: number[];
	/** Population standard deviation over the repeats (ddof 0, as sklearn). */
	std: number[];
}

/**
 * Permutation importance (sklearn `permutation_importance`): how much the score drops when
 * one feature's column is shuffled, breaking its link to the target while keeping its
 * distribution. Every feature is shuffled with the same orderings, `permutations[r]` in
 * repeat r, as sklearn does (it seeds every column alike). Default: 5 orderings from seed 1.
 */
export function permutationImportance(
	predict: Predict,
	X: Matrix,
	y: ArrayLike<number>,
	score: Score,
	{ features, permutations }: { features?: number[]; permutations?: number[][] } = {}
): PermutationImportance {
	const p = X[0]?.length ?? 0;
	const perms = permutations ?? randomPermutations(X.length, 5);
	const baseline = score(y, predict(X));
	const importances = (features ?? Array.from({ length: p }, (_, j) => j)).map((f) =>
		perms.map((perm) => baseline - score(y, predict(permuteColumn(X, f, perm))))
	);
	const mean = importances.map((v) => v.reduce((a, b) => a + b, 0) / v.length);
	const std = importances.map((v, j) =>
		Math.sqrt(v.reduce((a, b) => a + (b - mean[j]) ** 2, 0) / v.length)
	);
	return { baseline, importances, mean, std };
}

/** A copy of X without column `feature`. */
export function dropColumn(X: Matrix, feature: number): Matrix {
	return X.map((row) => row.filter((_, j) => j !== feature));
}

export interface DropColumnImportance {
	/** Score of the model fitted on all columns. */
	baseline: number;
	/** scores[feature] = score of the model refitted without that column. */
	scores: number[];
	/** baseline − scores[feature]: how much worse the refitted model is. */
	importances: number[];
	/** Predictions on the evaluation rows: of the full model, and of each refit. */
	basePredictions: number[];
	predictions: number[][];
}

/**
 * Drop-column importance: refit the model once per feature without that column and score it
 * on the evaluation rows. Unlike permutation importance it asks how much the *model family*
 * needs a feature, not how much one fitted model uses it: a correlated twin can take over,
 * and a noise column the model overfitted on gets a negative importance.
 * `fit(X, y)` returns the fitted model's predict function.
 */
export function dropColumnImportance(
	fit: (X: Matrix, y: ArrayLike<number>) => Predict,
	Xtrain: Matrix,
	ytrain: ArrayLike<number>,
	Xeval: Matrix,
	yeval: ArrayLike<number>,
	score: Score,
	{ features }: { features?: number[] } = {}
): DropColumnImportance {
	const p = Xtrain[0]?.length ?? 0;
	const basePredictions = fit(Xtrain, ytrain)(Xeval);
	const baseline = score(yeval, basePredictions);
	const predictions = (features ?? Array.from({ length: p }, (_, j) => j)).map((f) =>
		fit(dropColumn(Xtrain, f), ytrain)(dropColumn(Xeval, f))
	);
	const scores = predictions.map((pr) => score(yeval, pr));
	return {
		baseline,
		scores,
		importances: scores.map((s) => baseline - s),
		basePredictions,
		predictions
	};
}

/**
 * Impurity decrease per feature of one tree (sklearn `tree_.compute_feature_importances`):
 * Σ over the splits on a feature of n·impurity − n_left·impurity_left − n_right·impurity_right,
 * divided by the root's n. With `normalize` the values are scaled to sum to 1.
 */
export function treeImportances(tree: TreeNode, nFeatures: number, normalize = true): number[] {
	const imp = new Array<number>(nFeatures).fill(0);
	const walk = (n: TreeNode) => {
		if (!n.left || !n.right) return;
		imp[n.feature!] += n.n * n.impurity - n.left.n * n.left.impurity - n.right.n * n.right.impurity;
		walk(n.left);
		walk(n.right);
	};
	walk(tree);
	const out = imp.map((v) => v / tree.n);
	return normalize ? normalizeSum(out) : out;
}

function normalizeSum(v: number[]): number[] {
	const s = v.reduce((a, b) => a + b, 0);
	return s > 0 ? v.map((x) => x / s) : v.map(() => 0);
}

/**
 * Impurity ("MDI") importance of an ensemble, skipping trees that never split, as sklearn:
 * a random forest averages the trees' normalised importances, gradient boosting their raw
 * ones (`normalizeTrees = false`); the average is then scaled to sum to 1.
 */
export function ensembleImportances(
	trees: TreeNode[],
	nFeatures: number,
	normalizeTrees = true
): number[] {
	const relevant = trees.filter((t) => t.left && t.right);
	const avg = new Array<number>(nFeatures).fill(0);
	for (const t of relevant) {
		treeImportances(t, nFeatures, normalizeTrees).forEach(
			(v, j) => (avg[j] += v / relevant.length)
		);
	}
	return normalizeSum(avg);
}

/**
 * The grid sklearn's `partial_dependence` uses for one feature: its sorted distinct values if
 * there are fewer than `resolution`, otherwise `resolution` evenly spaced points between two
 * percentiles (linear interpolation, numpy's default).
 */
export function pdGrid(
	values: ArrayLike<number>,
	resolution = 100,
	percentiles: [number, number] = [0.05, 0.95]
): number[] {
	const sorted = Array.from(values).sort((a, b) => a - b);
	const uniq = [...new Set(sorted)];
	if (uniq.length < resolution) return uniq;
	const q = (p: number) => {
		const h = (sorted.length - 1) * p;
		const lo = Math.floor(h);
		const hi = Math.min(lo + 1, sorted.length - 1);
		return sorted[lo] + (h - lo) * (sorted[hi] - sorted[lo]);
	};
	const [a, b] = percentiles.map(q);
	return Array.from({ length: resolution }, (_, k) => a + ((b - a) * k) / (resolution - 1));
}

export interface PartialDependence {
	grid: number[];
	/** ice[row][k]: the prediction for that row with the feature set to grid[k]. */
	ice: number[][];
	/** The mean of the ICE lines at every grid value: the partial dependence. */
	average: number[];
}

/**
 * Individual conditional expectation and partial dependence (sklearn `partial_dependence`,
 * method 'brute', kind 'both'): for every grid value, set the feature to it in every row,
 * keep the other columns, and predict.
 */
export function partialDependence(
	predict: Predict,
	X: Matrix,
	feature: number,
	grid: number[] = pdGrid(
		X.map((r) => r[feature]),
		20
	)
): PartialDependence {
	const cols = grid.map((v) => predict(setColumn(X, feature, v)));
	const ice = X.map((_, i) => cols.map((c) => c[i]));
	const average = cols.map((c) => c.reduce((a, b) => a + b, 0) / c.length);
	return { grid, ice, average };
}

/**
 * Centred ICE lines (c-ICE, sklearn's `centered=True`): every line minus its own value at the
 * first grid point, so all lines start at 0 and differ only in how far they move. The average
 * of the centred lines is the PD curve shifted to start at 0.
 */
export function centerIce(pd: PartialDependence): PartialDependence {
	const ice = pd.ice.map((l) => l.map((v) => v - l[0]));
	return { grid: pd.grid, ice, average: pd.average.map((v) => v - pd.average[0]) };
}

/**
 * The value of a coalition S for one row x (interventional): the mean prediction over the
 * background rows with the features in S replaced by x's values. With S empty this is the
 * base value (the mean prediction), with every feature it is the prediction for x.
 */
export function coalitionValue(
	predict: Predict,
	x: ArrayLike<number>,
	background: Matrix,
	S: Iterable<number>
): number {
	const fs = [...S];
	const rows = background.map((b) => {
		const r = b.slice();
		for (const f of fs) r[f] = x[f];
		return r;
	});
	const pred = predict(rows);
	return pred.reduce((a, c) => a + c, 0) / pred.length;
}

/**
 * Add the features one at a time in `order` and book each change of the coalition value to
 * the feature just added. The contributions sum to prediction − base value for every order,
 * but how that total is shared out depends on the order.
 */
export function orderContributions(
	predict: Predict,
	x: ArrayLike<number>,
	background: Matrix,
	order: number[]
): { base: number; values: number[]; contributions: number[] } {
	const p = background[0]?.length ?? 0;
	const values = [coalitionValue(predict, x, background, [])];
	const contributions = new Array<number>(p).fill(0);
	order.forEach((f, k) => {
		values.push(coalitionValue(predict, x, background, order.slice(0, k + 1)));
		contributions[f] = values[k + 1] - values[k];
	});
	return { base: values[0], values, contributions };
}

/** Every ordering of 0…n−1, in lexicographic order. */
export function allOrders(n: number): number[][] {
	if (n === 0) return [[]];
	const out: number[][] = [];
	for (const rest of allOrders(n - 1)) {
		for (let k = 0; k <= rest.length; k++) out.push([...rest.slice(0, k), n - 1, ...rest.slice(k)]);
	}
	return out.sort((a, b) => {
		for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return a[i] - b[i];
		return 0;
	});
}

export interface Shapley {
	/** Mean prediction over the background rows. */
	base: number;
	/** The prediction for x. */
	prediction: number;
	/** One value per feature; they sum to prediction − base. */
	values: number[];
}

/**
 * Exact Shapley values of one row (interventional, as SHAP's exact explainer with an
 * independent masker): the average of `orderContributions` over all p! orders, computed as
 * the equivalent weighted sum over the 2^p coalitions. Practical up to about 10 features.
 */
export function shapleyValues(predict: Predict, x: ArrayLike<number>, background: Matrix): Shapley {
	const p = background[0]?.length ?? 0;
	const v = new Map<number, number>();
	for (let mask = 0; mask < 1 << p; mask++) {
		const S: number[] = [];
		for (let f = 0; f < p; f++) if (mask & (1 << f)) S.push(f);
		v.set(mask, coalitionValue(predict, x, background, S));
	}
	const fact = [1];
	for (let k = 1; k <= p; k++) fact.push(fact[k - 1] * k);
	const values = new Array<number>(p).fill(0);
	for (let mask = 0; mask < 1 << p; mask++) {
		let size = 0;
		for (let f = 0; f < p; f++) if (mask & (1 << f)) size++;
		const w = (fact[size] * fact[p - size - 1]) / fact[p];
		for (let f = 0; f < p; f++) {
			if (mask & (1 << f)) continue;
			values[f] += w * (v.get(mask | (1 << f))! - v.get(mask)!);
		}
	}
	return { base: v.get(0)!, prediction: v.get((1 << p) - 1)!, values };
}

export interface GroupRates {
	n: number;
	/** Share of actual positives (y = 1). */
	baseRate: number;
	/** Share predicted positive: demographic parity compares these. */
	selectionRate: number;
	/** True positive rate (recall): equal opportunity compares these. */
	tpr: number;
	/** False positive rate: equalised odds compares these together with the TPR. */
	fpr: number;
	/** Precision, P(y = 1 | predicted 1): predictive parity compares these. NaN if nobody is selected. */
	precision: number;
}

/** Confusion-matrix rates of binary predictions within every group (groups 0…k−1). */
export function groupRates(
	yTrue: ArrayLike<number>,
	yPred: ArrayLike<number>,
	group: ArrayLike<number>
): GroupRates[] {
	let k = 0;
	for (let i = 0; i < group.length; i++) k = Math.max(k, group[i] + 1);
	const c = Array.from({ length: k }, () => ({ tp: 0, fp: 0, fn: 0, tn: 0 }));
	for (let i = 0; i < yTrue.length; i++) {
		const g = c[group[i]];
		if (yPred[i] === 1) {
			if (yTrue[i] === 1) g.tp++;
			else g.fp++;
		} else if (yTrue[i] === 1) g.fn++;
		else g.tn++;
	}
	return c.map(({ tp, fp, fn, tn }) => {
		const n = tp + fp + fn + tn;
		return {
			n,
			baseRate: (tp + fn) / n,
			selectionRate: (tp + fp) / n,
			tpr: tp + fn ? tp / (tp + fn) : NaN,
			fpr: fp + tn ? fp / (fp + tn) : NaN,
			precision: tp + fp ? tp / (tp + fp) : NaN
		};
	});
}

export type FairnessCriterion = 'selectionRate' | 'tpr' | 'precision';

export interface ThresholdChoice {
	/** One threshold per group: approve where P(y = 1) ≥ threshold. */
	thresholds: number[];
	/** Largest difference of the criterion between any two groups. */
	gap: number;
	accuracy: number;
	rates: GroupRates[];
}

/** Binary decisions with a threshold per group. */
export function decide(
	proba: ArrayLike<number>,
	group: ArrayLike<number>,
	thresholds: number[]
): number[] {
	return Array.from(proba, (p, i) => (p >= thresholds[group[i]] ? 1 : 0));
}

/**
 * Per-group thresholds that make one fairness criterion equal enough across two groups: among
 * all pairs from `grid` whose gap is at most `tolerance` (or, if no pair gets there, at most the
 * smallest gap found), the one with the highest accuracy; ties go to the pair closest to a
 * single threshold. With small groups the rates move in steps of several points, so demanding
 * a gap of exactly 0 tends to pick degenerate pairs that approve almost nobody.
 * A post-processing search like fairlearn's ThresholdOptimizer, but deterministic.
 */
export function equalizeThresholds(
	proba: ArrayLike<number>,
	y: ArrayLike<number>,
	group: ArrayLike<number>,
	criterion: FairnessCriterion,
	{
		grid = Array.from({ length: 91 }, (_, k) => Math.round((0.05 + k * 0.01) * 100) / 100),
		tolerance = 0.05
	}: { grid?: number[]; tolerance?: number } = {}
): ThresholdChoice {
	const all: ThresholdChoice[] = [];
	for (const t0 of grid) {
		for (const t1 of grid) {
			const thresholds = [t0, t1];
			const pred = decide(proba, group, thresholds);
			const rates = groupRates(y, pred, group);
			const v = rates.map((r) => r[criterion]);
			if (v.some((x) => Number.isNaN(x))) continue;
			let hits = 0;
			for (let i = 0; i < pred.length; i++) if (pred[i] === y[i]) hits++;
			all.push({
				thresholds,
				gap: Math.max(...v) - Math.min(...v),
				accuracy: hits / pred.length,
				rates
			});
		}
	}
	const best = Math.min(...all.map((c) => c.gap));
	const ok = all.filter((c) => c.gap <= Math.max(tolerance, best) + 1e-12);
	ok.sort(
		(a, b) =>
			b.accuracy - a.accuracy ||
			Math.abs(a.thresholds[0] - a.thresholds[1]) - Math.abs(b.thresholds[0] - b.thresholds[1])
	);
	return ok[0];
}

/**
 * The threshold pair whose largest gap over all three criteria (selection rate, TPR,
 * precision) is smallest, among pairs from `grid` with accuracy ≥ `minAccuracy`; ties go to the
 * more accurate pair. Without an accuracy floor the answer tends to approve almost nobody.
 */
export function minimaxThresholds(
	proba: ArrayLike<number>,
	y: ArrayLike<number>,
	group: ArrayLike<number>,
	{
		grid = Array.from({ length: 91 }, (_, k) => Math.round((0.05 + k * 0.01) * 100) / 100),
		minAccuracy = 0
	}: { grid?: number[]; minAccuracy?: number } = {}
): ThresholdChoice | undefined {
	let best: ThresholdChoice | undefined;
	for (const t0 of grid) {
		for (const t1 of grid) {
			const thresholds = [t0, t1];
			const pred = decide(proba, group, thresholds);
			let hits = 0;
			for (let i = 0; i < pred.length; i++) if (pred[i] === y[i]) hits++;
			const accuracy = hits / pred.length;
			if (accuracy < minAccuracy - 1e-12) continue;
			const rates = groupRates(y, pred, group);
			const crit = (['selectionRate', 'tpr', 'precision'] as const).map((c) =>
				rates.map((r) => r[c])
			);
			if (crit.flat().some((x) => Number.isNaN(x))) continue;
			const gap = Math.max(...crit.map((v) => Math.max(...v) - Math.min(...v)));
			if (!best || gap < best.gap - 1e-12 || (gap <= best.gap + 1e-12 && accuracy > best.accuracy))
				best = { thresholds, gap, accuracy, rates };
		}
	}
	return best;
}

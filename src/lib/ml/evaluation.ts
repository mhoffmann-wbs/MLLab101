/**
 * Model evaluation: threshold metrics and curves for binary scores, cross-validation splits,
 * learning curves, grid and random search and the bias–variance decomposition.
 *
 * Conventions follow scikit-learn: a sample counts as positive when score ≥ threshold, and
 * undefined ratios (0 / 0) are 0, like `zero_division=0`.
 */

// --- Threshold metrics ------------------------------------------------------------------

/** The four cells of a binary confusion matrix (label 1 = positive). */
export interface BinaryCounts {
	tp: number;
	fp: number;
	tn: number;
	fn: number;
}

/** Counts when every sample with score ≥ threshold is predicted positive. */
export function countsAt(
	yTrue: ArrayLike<number>,
	scores: ArrayLike<number>,
	threshold: number
): BinaryCounts {
	const c = { tp: 0, fp: 0, tn: 0, fn: 0 };
	for (let i = 0; i < yTrue.length; i++) {
		const positive = scores[i] >= threshold;
		if (yTrue[i] === 1) {
			if (positive) c.tp++;
			else c.fn++;
		} else if (positive) c.fp++;
		else c.tn++;
	}
	return c;
}

const ratio = (a: number, b: number) => (b === 0 ? 0 : a / b);

/** Share of predicted positives that are positive. */
export const precision = (c: BinaryCounts) => ratio(c.tp, c.tp + c.fp);
/** Share of positives that are found (true positive rate, sensitivity). */
export const recall = (c: BinaryCounts) => ratio(c.tp, c.tp + c.fn);
/** Share of negatives wrongly flagged (false positive rate). */
export const falsePositiveRate = (c: BinaryCounts) => ratio(c.fp, c.fp + c.tn);
/** Share of negatives correctly left alone (true negative rate). */
export const specificity = (c: BinaryCounts) => ratio(c.tn, c.fp + c.tn);
/** Harmonic mean of precision and recall, 2·TP / (2·TP + FP + FN). */
export const f1 = (c: BinaryCounts) => ratio(2 * c.tp, 2 * c.tp + c.fp + c.fn);
export const accuracyOf = (c: BinaryCounts) => ratio(c.tp + c.tn, c.tp + c.fp + c.tn + c.fn);
/** Youden's J = recall + specificity − 1: the height of the ROC point above the diagonal. */
export const youden = (c: BinaryCounts) => recall(c) - falsePositiveRate(c);

/** Total cost of the mistakes: fp false alarms at `fp` each plus fn misses at `fn` each. Lower is better. */
export const misclassificationCost = (c: BinaryCounts, { fp = 1, fn = 1 } = {}) =>
	c.fp * fp + c.fn * fn;

/**
 * Cumulative counts at each distinct score, from the highest score down (sklearn's
 * `_binary_clf_curve`): thresholds[i] is the i-th distinct score, tps/fps count the samples
 * with score ≥ thresholds[i].
 */
export function binaryClfCurve(yTrue: ArrayLike<number>, scores: ArrayLike<number>) {
	const order = Array.from(scores, (_, i) => i).sort((a, b) => scores[b] - scores[a]);
	const tps: number[] = [];
	const fps: number[] = [];
	const thresholds: number[] = [];
	let tp = 0;
	for (let k = 0; k < order.length; k++) {
		if (yTrue[order[k]] === 1) tp++;
		const last = k === order.length - 1 || scores[order[k + 1]] !== scores[order[k]];
		if (last) {
			tps.push(tp);
			fps.push(k + 1 - tp);
			thresholds.push(scores[order[k]]);
		}
	}
	return { tps, fps, thresholds };
}

export interface RocCurve {
	fpr: number[];
	tpr: number[];
	/** Decreasing; the first is +∞ (nothing predicted positive). */
	thresholds: number[];
}

/**
 * ROC curve as sklearn's `roc_curve`. With `dropIntermediate`, points on a straight segment
 * of the curve are dropped.
 */
export function rocCurve(
	yTrue: ArrayLike<number>,
	scores: ArrayLike<number>,
	{ dropIntermediate = true } = {}
): RocCurve {
	let { tps, fps, thresholds } = binaryClfCurve(yTrue, scores);
	if (dropIntermediate && tps.length > 2) {
		const keep = tps.map(
			(_, i) =>
				i === 0 ||
				i === tps.length - 1 ||
				fps[i - 1] - 2 * fps[i] + fps[i + 1] !== 0 ||
				tps[i - 1] - 2 * tps[i] + tps[i + 1] !== 0
		);
		tps = tps.filter((_, i) => keep[i]);
		fps = fps.filter((_, i) => keep[i]);
		thresholds = thresholds.filter((_, i) => keep[i]);
	}
	const P = tps[tps.length - 1];
	const N = fps[fps.length - 1];
	return {
		fpr: [0, ...fps.map((v) => v / N)],
		tpr: [0, ...tps.map((v) => v / P)],
		thresholds: [Infinity, ...thresholds]
	};
}

/** Area under a curve by the trapezoidal rule (x sorted, either direction). */
export function trapezoid(x: ArrayLike<number>, y: ArrayLike<number>): number {
	let s = 0;
	for (let i = 1; i < x.length; i++) s += ((x[i] - x[i - 1]) * (y[i] + y[i - 1])) / 2;
	return Math.abs(s);
}

/** Area under the ROC curve (sklearn's `roc_auc_score` for binary labels). */
export function rocAuc(yTrue: ArrayLike<number>, scores: ArrayLike<number>): number {
	const roc = rocCurve(yTrue, scores, { dropIntermediate: false });
	return trapezoid(roc.fpr, roc.tpr);
}

export interface PrCurve {
	/** Ends with 1 (the point at recall 0). */
	precision: number[];
	/** Decreasing, ends with 0. */
	recall: number[];
	/** Increasing distinct scores; one fewer than precision/recall. */
	thresholds: number[];
}

/** Precision–recall curve as sklearn's `precision_recall_curve`, lowest threshold first. */
export function precisionRecallCurve(yTrue: ArrayLike<number>, scores: ArrayLike<number>): PrCurve {
	const { tps, fps, thresholds } = binaryClfCurve(yTrue, scores);
	const P = tps[tps.length - 1];
	const prec = tps.map((tp, i) => ratio(tp, tp + fps[i]));
	const rec = tps.map((tp) => tp / P);
	return {
		precision: [...prec.reverse(), 1],
		recall: [...rec.reverse(), 0],
		thresholds: [...thresholds].reverse()
	};
}

/** Average precision, Σ (Rₙ − Rₙ₋₁) · Pₙ (sklearn's `average_precision_score`). */
export function averagePrecision(yTrue: ArrayLike<number>, scores: ArrayLike<number>): number {
	const { precision: p, recall: r } = precisionRecallCurve(yTrue, scores);
	let s = 0;
	for (let i = 0; i < r.length - 1; i++) s += (r[i] - r[i + 1]) * p[i];
	return s;
}

export interface ThresholdPoint extends BinaryCounts {
	threshold: number;
}

/**
 * Counts at every threshold that changes a prediction: +∞ (all negative), then each distinct
 * score from high to low (the last one predicts all positive).
 */
export function thresholdSweep(
	yTrue: ArrayLike<number>,
	scores: ArrayLike<number>
): ThresholdPoint[] {
	const { tps, fps, thresholds } = binaryClfCurve(yTrue, scores);
	const P = tps[tps.length - 1];
	const N = fps[fps.length - 1];
	return [
		{ threshold: Infinity, tp: 0, fp: 0, tn: N, fn: P },
		...thresholds.map((threshold, i) => ({
			threshold,
			tp: tps[i],
			fp: fps[i],
			tn: N - fps[i],
			fn: P - tps[i]
		}))
	];
}

/** The sweep point with the highest metric; the first (highest threshold) on ties. */
export function bestThreshold(
	yTrue: ArrayLike<number>,
	scores: ArrayLike<number>,
	metric: (c: BinaryCounts) => number
): ThresholdPoint & { value: number } {
	let best: (ThresholdPoint & { value: number }) | null = null;
	for (const p of thresholdSweep(yTrue, scores)) {
		const value = metric(p);
		if (best === null || value > best.value) best = { ...p, value };
	}
	return best!;
}

// --- Cross-validation -------------------------------------------------------------------

/** Row indices of one train/test split. */
export interface Split {
	train: number[];
	test: number[];
}

function splitsFromFolds(fold: number[], k: number): Split[] {
	return Array.from({ length: k }, (_, f) => ({
		train: fold.flatMap((g, i) => (g === f ? [] : [i])),
		test: fold.flatMap((g, i) => (g === f ? [i] : []))
	}));
}

/** Fold number (0…k−1) of each sample for consecutive folds, like `KFold(k)` without shuffling. */
export function kFoldAssignment(n: number, k: number): number[] {
	const fold: number[] = [];
	for (let f = 0; f < k; f++) {
		const size = Math.floor(n / k) + (f < n % k ? 1 : 0);
		for (let s = 0; s < size; s++) fold.push(f);
	}
	return fold;
}

/** sklearn's `KFold(k)` (no shuffling): consecutive blocks, the first n mod k one sample larger. */
export const kFold = (n: number, k: number) => splitsFromFolds(kFoldAssignment(n, k), k);

/**
 * Fold number of each sample as in sklearn's `StratifiedKFold(k)` without shuffling: each
 * class is dealt over the folds in order, so every fold gets about the same class shares.
 */
export function stratifiedFoldAssignment(y: ArrayLike<number>, k: number): number[] {
	// Classes numbered by first appearance, as sklearn encodes them
	const code = new Map<number, number>();
	for (let i = 0; i < y.length; i++) if (!code.has(y[i])) code.set(y[i], code.size);
	const enc = Array.from(y, (v) => code.get(v)!);
	const sorted = [...enc].sort((a, b) => a - b);
	const nClasses = code.size;
	// allocation[f][c] = samples of class c in fold f (bincount of sorted[f::k])
	const allocation = Array.from({ length: k }, () => new Array<number>(nClasses).fill(0));
	for (let i = 0; i < sorted.length; i++) allocation[i % k][sorted[i]]++;
	const fold = new Array<number>(enc.length);
	for (let c = 0; c < nClasses; c++) {
		const folds = allocation.flatMap((row, f) => new Array<number>(row[c]).fill(f));
		let next = 0;
		for (let i = 0; i < enc.length; i++) if (enc[i] === c) fold[i] = folds[next++];
	}
	return fold;
}

export const stratifiedKFold = (y: ArrayLike<number>, k: number) =>
	splitsFromFolds(stratifiedFoldAssignment(y, k), k);

/** Splits from a hand-made fold assignment (fold numbers 0…k−1; −1 leaves a sample out). */
export const splitsFromAssignment = (fold: number[], k: number) => splitsFromFolds(fold, k);

export const meanOf = (v: ArrayLike<number>) => {
	let s = 0;
	for (let i = 0; i < v.length; i++) s += v[i];
	return s / v.length;
};

/** Population standard deviation (ddof = 0), as sklearn reports for CV scores. */
export const stdOf = (v: ArrayLike<number>) => {
	const m = meanOf(v);
	let s = 0;
	for (let i = 0; i < v.length; i++) s += (v[i] - m) ** 2;
	return Math.sqrt(s / v.length);
};

/**
 * sklearn's `learning_curve` with a fixed CV: for each split and each size n, the model is
 * trained on the first n training rows and scored on those rows and on the test fold.
 * Returns train[sizeIndex][split] and test[sizeIndex][split].
 */
export function learningCurve(
	splits: Split[],
	sizes: number[],
	fitScore: (train: number[], test: number[]) => { train: number; test: number }
): { sizes: number[]; train: number[][]; test: number[][] } {
	const train = sizes.map(() => [] as number[]);
	const test = sizes.map(() => [] as number[]);
	for (const split of splits) {
		sizes.forEach((n, s) => {
			const r = fitScore(split.train.slice(0, n), split.test);
			train[s].push(r.train);
			test[s].push(r.test);
		});
	}
	return { sizes, train, test };
}

/**
 * sklearn's `validation_curve` with a fixed CV: for each hyperparameter value and each split,
 * the model is trained on the training rows and scored on those rows and on the test fold.
 * Returns train[valueIndex][split] and test[valueIndex][split].
 */
export function validationCurve<V>(
	splits: Split[],
	values: V[],
	fitScore: (value: V, train: number[], test: number[]) => { train: number; test: number }
): { values: V[]; train: number[][]; test: number[][] } {
	const train = values.map(() => [] as number[]);
	const test = values.map(() => [] as number[]);
	values.forEach((v, i) => {
		for (const split of splits) {
			const r = fitScore(v, split.train, split.test);
			train[i].push(r.train);
			test[i].push(r.test);
		}
	});
	return { values, train, test };
}

// --- Grid search ------------------------------------------------------------------------

export interface GridResult<P> {
	params: P;
	scores: number[];
	mean: number;
	std: number;
}

/**
 * Score every candidate (one score per CV split, higher is better) like `GridSearchCV`.
 * `best` is the index of the highest mean; the first candidate on ties.
 */
export function gridSearch<P>(
	candidates: P[],
	cvScores: (params: P) => number[]
): { results: GridResult<P>[]; best: number } {
	const results = candidates.map((params) => {
		const scores = cvScores(params);
		return { params, scores, mean: meanOf(scores), std: stdOf(scores) };
	});
	let best = 0;
	results.forEach((r, i) => {
		if (r.mean > results[best].mean) best = i;
	});
	return { results, best };
}

/** Round to `digits` significant digits, so a drawn value can be printed exactly. */
const roundSig = (v: number, digits: number) => Number(v.toPrecision(digits));

/**
 * Candidates for a random search, like `RandomizedSearchCV` with `loguniform(lo, hi)` for every
 * parameter: each draw takes the parameters in the order of `ranges`, uniform in log space and
 * rounded to `digits` significant digits. Score them with `gridSearch`.
 */
export function randomSearchCandidates<K extends string>(
	rng: { next(): number },
	n: number,
	ranges: Record<K, [number, number]>,
	digits = 3
): Record<K, number>[] {
	const keys = Object.keys(ranges) as K[];
	return Array.from({ length: n }, () => {
		const draw = {} as Record<K, number>;
		for (const k of keys) {
			const [lo, hi] = ranges[k].map(Math.log10);
			draw[k] = roundSig(10 ** (lo + (hi - lo) * rng.next()), digits);
		}
		return draw;
	});
}

/** Chance that at least one of n independent draws lands in a region that covers share q of the space. */
export const hitProbability = (q: number, n: number) => 1 - (1 - q) ** n;

// --- Bias and variance ------------------------------------------------------------------

export interface BiasVariance {
	/** Average prediction over the training sets, at each grid point. */
	meanPred: number[];
	/** Squared bias at each grid point. */
	bias2At: number[];
	/** Variance over the training sets at each grid point (ddof = 0). */
	varianceAt: number[];
	/** Averages over the grid. */
	bias2: number;
	variance: number;
	noise: number;
	/** Expected squared error on new data: bias² + variance + noise. */
	total: number;
}

/**
 * Decompose the expected squared error of a model trained on many resampled training sets.
 * preds[s][g] is the prediction of the model from training set s at grid point g.
 */
export function biasVariance(preds: number[][], truth: number[], noiseVar: number): BiasVariance {
	const S = preds.length;
	const meanPred = truth.map((_, g) => preds.reduce((s, p) => s + p[g], 0) / S);
	const bias2At = truth.map((f, g) => (meanPred[g] - f) ** 2);
	const varianceAt = truth.map(
		(_, g) => preds.reduce((s, p) => s + (p[g] - meanPred[g]) ** 2, 0) / S
	);
	const bias2 = meanOf(bias2At);
	const variance = meanOf(varianceAt);
	return {
		meanPred,
		bias2At,
		varianceAt,
		bias2,
		variance,
		noise: noiseVar,
		total: bias2 + variance + noiseVar
	};
}

/**
 * Expected squared error of `predict` on new data y = truth(x) + noise, x uniform on
 * [lo, hi]: noise² + mean of (predict − truth)², by the midpoint rule with `steps` cells.
 */
export function expectedTestMse(
	predict: (x: number) => number,
	truth: (x: number) => number,
	noiseSd: number,
	[lo, hi]: [number, number],
	steps = 2000
): number {
	let s = 0;
	for (let i = 0; i < steps; i++) {
		const x = lo + ((i + 0.5) * (hi - lo)) / steps;
		s += (predict(x) - truth(x)) ** 2;
	}
	return noiseSd ** 2 + s / steps;
}

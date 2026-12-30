import type { ModelSpec } from './types.ts';
import type { Rng } from './rng.ts';
import { accuracyOf, f1, meanOf, type BinaryCounts } from './evaluation.ts';

/**
 * Baselines: models that ignore every feature, like scikit-learn's `DummyRegressor` and
 * `DummyClassifier`. A real model is only as good as the margin by which it beats them.
 */

// --- Regression: one constant for every row ------------------------------------------

/** Median as numpy computes it: the mean of the two middle values when n is even. */
export function medianOf(ys: ArrayLike<number>): number {
	const s = Array.from(ys).sort((a, b) => a - b);
	const m = s.length >> 1;
	return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
}

/** Mean squared error of predicting the constant c for every row. */
export function constantMse(c: number, ys: ArrayLike<number>): number {
	let s = 0;
	for (let i = 0; i < ys.length; i++) s += (ys[i] - c) ** 2;
	return s / ys.length;
}

/** Mean absolute error of predicting the constant c for every row. */
export function constantMae(c: number, ys: ArrayLike<number>): number {
	let s = 0;
	for (let i = 0; i < ys.length; i++) s += Math.abs(ys[i] - c);
	return s / ys.length;
}

/** R² of any predictions: 1 − SSE / SSE of the mean (the mean baseline scores exactly 0). */
export function r2Of(ys: ArrayLike<number>, preds: ArrayLike<number>): number {
	const m = meanOf(ys);
	let sse = 0;
	let sst = 0;
	for (let i = 0; i < ys.length; i++) {
		sse += (ys[i] - preds[i]) ** 2;
		sst += (ys[i] - m) ** 2;
	}
	return 1 - sse / sst;
}

/** The best constant per loss: the mean for MSE, the median for MAE. */
export type ConstantLoss = 'mse' | 'mae';
export const bestConstant = (ys: ArrayLike<number>, loss: ConstantLoss) =>
	loss === 'mse' ? meanOf(ys) : medianOf(ys);
export const constantLoss = (c: number, ys: ArrayLike<number>, loss: ConstantLoss) =>
	loss === 'mse' ? constantMse(c, ys) : constantMae(c, ys);

/**
 * "Fitting" the mean baseline, one row at a time: entry k is the mean (or median) of the first
 * k + 1 targets. The last entry is what `DummyRegressor` learns.
 */
export function runningConstant(ys: ArrayLike<number>, loss: ConstantLoss): number[] {
	return Array.from({ length: ys.length }, (_, k) =>
		bestConstant(Array.prototype.slice.call(ys, 0, k + 1), loss)
	);
}

/** `DummyRegressor(strategy="mean")` in the ModelSpec shape: the parameter is the constant. */
export const meanBaseline = {
	loss: (c: number, ys: number[]) => constantMse(c, ys),
	fit: (ys: number[]) => meanOf(ys),
	path: (ys: number[]) => runningConstant(ys, 'mse')
} satisfies ModelSpec<number, number[]>;

// --- Classification: rules that never look at the sample ------------------------------

/**
 * The `DummyClassifier` strategies for a binary target (label 1 = positive):
 * - `most_frequent`: always the majority class;
 * - `constant`: always the positive class (`constant=1`);
 * - `uniform`: a fair coin per sample;
 * - `stratified`: positive with the training share of positives, independently per sample.
 */
export type DummyStrategy = 'most_frequent' | 'constant' | 'uniform' | 'stratified';
export const DUMMY_STRATEGIES: DummyStrategy[] = [
	'most_frequent',
	'constant',
	'uniform',
	'stratified'
];

/** Share of positives in the labels: the only thing a `DummyClassifier` learns. */
export const positiveShare = (y: ArrayLike<number>) => {
	let pos = 0;
	for (let i = 0; i < y.length; i++) if (y[i] === 1) pos++;
	return pos / y.length;
};

/** Probability that the strategy predicts the positive class for any one sample. */
export function flagProbability(strategy: DummyStrategy, prior: number): number {
	switch (strategy) {
		case 'most_frequent':
			// sklearn breaks a 50/50 tie towards the smaller label (0)
			return prior > 0.5 ? 1 : 0;
		case 'constant':
			return 1;
		case 'uniform':
			return 0.5;
		case 'stratified':
			return prior;
	}
}

/** One draw of predictions: each sample is positive with probability p. */
export function drawPredictions(n: number, p: number, rng: Rng): number[] {
	return Array.from({ length: n }, () => (p >= 1 ? 1 : p <= 0 ? 0 : rng.next() < p ? 1 : 0));
}

/** Balanced accuracy: the mean of recall and specificity (sklearn's `balanced_accuracy_score`). */
export function balancedAccuracy(c: BinaryCounts): number {
	const rec = c.tp + c.fn ? c.tp / (c.tp + c.fn) : 0;
	const spec = c.tn + c.fp ? c.tn / (c.tn + c.fp) : 0;
	return (rec + spec) / 2;
}

/** Confusion counts of hard predictions. */
export function countsOf(y: ArrayLike<number>, pred: ArrayLike<number>): BinaryCounts {
	const c = { tp: 0, fp: 0, tn: 0, fn: 0 };
	for (let i = 0; i < y.length; i++) {
		if (y[i] === 1) {
			if (pred[i] === 1) c.tp++;
			else c.fn++;
		} else if (pred[i] === 1) c.fp++;
		else c.tn++;
	}
	return c;
}

export interface ClassScores {
	accuracy: number;
	balancedAccuracy: number;
	f1: number;
}
export type ClassMetric = keyof ClassScores;

export const scoresOf = (c: BinaryCounts): ClassScores => ({
	accuracy: accuracyOf(c),
	balancedAccuracy: balancedAccuracy(c),
	f1: f1(c)
});

function binomPmf(n: number, p: number): number[] {
	if (p <= 0) return Array.from({ length: n + 1 }, (_, k) => (k === 0 ? 1 : 0));
	if (p >= 1) return Array.from({ length: n + 1 }, (_, k) => (k === n ? 1 : 0));
	const out = new Array<number>(n + 1);
	// P(k) from P(k−1) by the ratio (n−k+1)/k · p/(1−p), started in log space
	out[0] = Math.exp(n * Math.log1p(-p));
	for (let k = 1; k <= n; k++) out[k] = (out[k - 1] * (n - k + 1) * p) / (k * (1 - p));
	return out;
}

/**
 * Expected scores when every sample is flagged independently with probability p, for nPos
 * positives and nNeg negatives. TP ~ Bin(nPos, p) and FP ~ Bin(nNeg, p); accuracy and balanced
 * accuracy are linear in them, F1 is averaged exactly over all (TP, FP) pairs.
 */
export function expectedScores(nPos: number, nNeg: number, p: number): ClassScores {
	const n = nPos + nNeg;
	const tpPmf = binomPmf(nPos, p);
	const fpPmf = binomPmf(nNeg, p);
	let ef1 = 0;
	for (let tp = 0; tp <= nPos; tp++) {
		if (tpPmf[tp] === 0) continue;
		for (let fp = 0; fp <= nNeg; fp++) {
			const w = tpPmf[tp] * fpPmf[fp];
			if (w === 0) continue;
			const denom = tp + fp + nPos; // 2·TP + FP + FN
			ef1 += denom ? (w * 2 * tp) / denom : 0;
		}
	}
	return {
		accuracy: (nPos * p + nNeg * (1 - p)) / n,
		balancedAccuracy: nPos && nNeg ? 0.5 : nPos ? p : 1 - p,
		f1: ef1
	};
}

/** The strategy with the highest expected score for a metric (first in list order on ties). */
export function bestStrategy(
	nPos: number,
	nNeg: number,
	metric: ClassMetric,
	strategies: DummyStrategy[] = DUMMY_STRATEGIES
): { strategy: DummyStrategy; score: number } {
	const prior = nPos / (nPos + nNeg);
	let best = { strategy: strategies[0], score: -Infinity };
	for (const s of strategies) {
		const v = expectedScores(nPos, nNeg, flagProbability(s, prior))[metric];
		if (v > best.score + 1e-12) best = { strategy: s, score: v };
	}
	return best;
}

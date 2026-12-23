import { column, type Matrix } from './linalg.ts';

/**
 * Naive Bayes: P(class | x) ∝ P(class) · Π_j P(x_j | class), computed in log space.
 * Labels are 0…K−1.
 */

/** Log of Σ e^v without overflow. */
export function logSumExp(v: number[]): number {
	const m = Math.max(...v);
	if (!Number.isFinite(m)) return m;
	return m + Math.log(v.reduce((s, x) => s + Math.exp(x - m), 0));
}

/** Turn joint log-likelihoods into class probabilities. */
export function normalizeLog(jll: number[]): number[] {
	const z = logSumExp(jll);
	return jll.map((v) => Math.exp(v - z));
}

function classPriors(y: ArrayLike<number>, nClasses: number) {
	const counts = new Array<number>(nClasses).fill(0);
	for (let i = 0; i < y.length; i++) counts[y[i]]++;
	return { counts, logPrior: counts.map((c) => Math.log(c / y.length)) };
}

// --- Multinomial (word counts) ------------------------------------------------

export interface MultinomialNB {
	/** log P(class). */
	classLogPrior: number[];
	/** featureLogProb[k][j] = log P(word j | class k), with Laplace smoothing α. */
	featureLogProb: number[][];
	/** Word totals per class, before smoothing. */
	featureCount: number[][];
}

/** sklearn `MultinomialNB(alpha)` on count rows (one column per word of the vocabulary). */
export function fitMultinomialNB(
	X: Matrix,
	y: ArrayLike<number>,
	{ alpha = 1, nClasses = 2 }: { alpha?: number; nClasses?: number } = {}
): MultinomialNB {
	const p = X[0]?.length ?? 0;
	const featureCount = Array.from({ length: nClasses }, () => new Array<number>(p).fill(0));
	X.forEach((row, i) => row.forEach((v, j) => (featureCount[y[i]][j] += v)));
	const featureLogProb = featureCount.map((fc) => {
		const total = fc.reduce((s, v) => s + v, 0) + alpha * p;
		return fc.map((v) => Math.log((v + alpha) / total));
	});
	return { classLogPrior: classPriors(y, nClasses).logPrior, featureLogProb, featureCount };
}

/** log P(class) + Σ_j count_j · log P(word j | class), per class. */
export function multinomialJLL(m: MultinomialNB, row: ArrayLike<number>): number[] {
	return m.classLogPrior.map((lp, k) => {
		let s = lp;
		for (let j = 0; j < row.length; j++) if (row[j]) s += row[j] * m.featureLogProb[k][j];
		return s;
	});
}

export const multinomialProba = (m: MultinomialNB, row: ArrayLike<number>) =>
	normalizeLog(multinomialJLL(m, row));

// --- Gaussian (continuous features) -------------------------------------------

export interface GaussianNB {
	classLogPrior: number[];
	/** Per class and feature. */
	means: number[][];
	variances: number[][];
}

/**
 * sklearn `GaussianNB`: per class and feature a normal distribution with the class mean and
 * population variance, plus `varSmoothing` × the largest feature variance.
 */
export function fitGaussianNB(
	X: Matrix,
	y: ArrayLike<number>,
	{ nClasses = 2, varSmoothing = 1e-9 }: { nClasses?: number; varSmoothing?: number } = {}
): GaussianNB {
	const p = X[0]?.length ?? 0;
	const variance = (v: number[]) => {
		const m = v.reduce((s, x) => s + x, 0) / v.length;
		return v.reduce((s, x) => s + (x - m) ** 2, 0) / v.length;
	};
	const eps =
		varSmoothing * Math.max(...Array.from({ length: p }, (_, j) => variance(column(X, j))));
	const means: number[][] = [];
	const variances: number[][] = [];
	for (let k = 0; k < nClasses; k++) {
		const rows = X.filter((_, i) => y[i] === k);
		means.push(
			Array.from({ length: p }, (_, j) => rows.reduce((s, r) => s + r[j], 0) / rows.length)
		);
		variances.push(Array.from({ length: p }, (_, j) => variance(column(rows, j)) + eps));
	}
	return { classLogPrior: classPriors(y, nClasses).logPrior, means, variances };
}

/** log N(x | mean, variance). */
export const normalLogPdf = (x: number, mean: number, variance: number) =>
	-0.5 * Math.log(2 * Math.PI * variance) - (x - mean) ** 2 / (2 * variance);

export function gaussianJLL(m: GaussianNB, row: ArrayLike<number>): number[] {
	return m.classLogPrior.map((lp, k) => {
		let s = lp;
		for (let j = 0; j < row.length; j++)
			s += normalLogPdf(row[j], m.means[k][j], m.variances[k][j]);
		return s;
	});
}

export const gaussianProba = (m: GaussianNB, row: ArrayLike<number>) =>
	normalizeLog(gaussianJLL(m, row));

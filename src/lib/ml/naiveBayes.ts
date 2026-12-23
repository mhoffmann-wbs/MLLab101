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

/**
 * Mean negative log-likelihood of the training points under their own class's bells:
 * −(1/n) Σ_i Σ_j log N(x_ij | μ_{y_i j}, σ²_{y_i j}). The priors do not enter. The Gaussian
 * naive Bayes fit (class means and population variances) is exactly the minimum of this loss,
 * so manual bells and fitted ones can be scored with the same function.
 */
export function gaussianNLL(m: GaussianNB, X: Matrix, y: ArrayLike<number>): number {
	let s = 0;
	X.forEach((row, i) => {
		for (let j = 0; j < row.length; j++)
			s -= normalLogPdf(row[j], m.means[y[i]][j], m.variances[y[i]][j]);
	});
	return s / X.length;
}

// --- Full covariance (QDA), for comparison --------------------------------------

export interface QDA {
	classLogPrior: number[];
	means: number[][];
	/** Per class the covariance matrix (n in the denominator, like sklearn ≥ 1.10). */
	covariances: number[][][];
}

/**
 * sklearn `QuadraticDiscriminantAnalysis()` (reg_param = 0): per class one multivariate normal
 * with its own full covariance. Unlike naive Bayes it keeps the correlation between features.
 */
export function fitQDA(X: Matrix, y: ArrayLike<number>, { nClasses = 2 } = {}): QDA {
	const p = X[0]?.length ?? 0;
	const means: number[][] = [];
	const covariances: number[][][] = [];
	for (let k = 0; k < nClasses; k++) {
		const rows = X.filter((_, i) => y[i] === k);
		const mu = Array.from(
			{ length: p },
			(_, j) => rows.reduce((s, r) => s + r[j], 0) / rows.length
		);
		const cov = Array.from({ length: p }, (_, a) =>
			Array.from(
				{ length: p },
				(_, b) => rows.reduce((s, r) => s + (r[a] - mu[a]) * (r[b] - mu[b]), 0) / rows.length
			)
		);
		means.push(mu);
		covariances.push(cov);
	}
	return { classLogPrior: classPriors(y, nClasses).logPrior, means, covariances };
}

/** Lower-triangular L with L Lᵀ = A (A symmetric positive definite). */
function cholesky(A: Matrix): Matrix {
	const n = A.length;
	const L = Array.from({ length: n }, () => new Array<number>(n).fill(0));
	for (let i = 0; i < n; i++)
		for (let j = 0; j <= i; j++) {
			let s = A[i][j];
			for (let k = 0; k < j; k++) s -= L[i][k] * L[j][k];
			L[i][j] = i === j ? Math.sqrt(s) : s / L[j][j];
		}
	return L;
}

/** log N(x | μ, Σ) for a full covariance. */
export function mvnLogPdf(x: ArrayLike<number>, mean: number[], cov: Matrix): number {
	const L = cholesky(cov);
	const p = mean.length;
	// Solve L z = x − μ; then (x − μ)ᵀ Σ⁻¹ (x − μ) = ‖z‖².
	const z = new Array<number>(p).fill(0);
	let logDet = 0;
	for (let i = 0; i < p; i++) {
		let s = x[i] - mean[i];
		for (let k = 0; k < i; k++) s -= L[i][k] * z[k];
		z[i] = s / L[i][i];
		logDet += 2 * Math.log(L[i][i]);
	}
	return -0.5 * (p * Math.log(2 * Math.PI) + logDet + z.reduce((s, v) => s + v * v, 0));
}

export const qdaProba = (m: QDA, row: ArrayLike<number>) =>
	normalizeLog(m.classLogPrior.map((lp, k) => lp + mvnLogPdf(row, m.means[k], m.covariances[k])));

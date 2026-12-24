import { fitKMeans } from './kmeans.ts';
import { createRng } from './rng.ts';
import type { Matrix } from './linalg.ts';
import type { ModelSpec } from './types.ts';

/**
 * Gaussian mixture fitted by EM (sklearn `GaussianMixture`). The E-step gives each point a
 * responsibility per component; the M-step refits weight, mean and covariance from those soft
 * counts. Covariances are always stored as full matrices; the covariance type only restricts
 * their shape (see `CovType`).
 */
export interface Gaussian {
	weight: number;
	mean: number[];
	cov: Matrix;
}

export type Mixture = Gaussian[];

/**
 * sklearn's `covariance_type`: `full` (each component its own tilted ellipse), `tied` (one
 * shared ellipse for all), `diag` (axis-aligned ellipses) or `spherical` (circles).
 */
export type CovType = 'full' | 'tied' | 'diag' | 'spherical';
export const COV_TYPES: CovType[] = ['spherical', 'diag', 'tied', 'full'];

/** sklearn's `reg_covar`: added to the covariance diagonal so no component collapses. */
export const REG_COVAR = 1e-6;

/** Lower Cholesky factor L of a symmetric positive definite matrix (A = L·Lᵀ). */
export function cholesky(A: Matrix): Matrix {
	const p = A.length;
	const L = A.map(() => new Array<number>(p).fill(0));
	for (let i = 0; i < p; i++)
		for (let j = 0; j <= i; j++) {
			let s = A[i][j];
			for (let k = 0; k < j; k++) s -= L[i][k] * L[j][k];
			if (i === j) {
				if (s <= 0) throw new Error('cholesky: matrix is not positive definite');
				L[i][i] = Math.sqrt(s);
			} else L[i][j] = s / L[j][j];
		}
	return L;
}

/** log N(x | mean, cov). */
export function logDensity(x: ArrayLike<number>, mean: ArrayLike<number>, cov: Matrix): number {
	const p = cov.length;
	const L = cholesky(cov);
	// Solve L·z = x − mean; then the Mahalanobis term is ‖z‖².
	const z = new Array<number>(p);
	let maha = 0;
	let logDet = 0;
	for (let i = 0; i < p; i++) {
		let s = x[i] - mean[i];
		for (let k = 0; k < i; k++) s -= L[i][k] * z[k];
		z[i] = s / L[i][i];
		maha += z[i] * z[i];
		logDet += Math.log(L[i][i]);
	}
	return -0.5 * (p * Math.log(2 * Math.PI) + maha) - logDet;
}

function logSumExp(v: number[]): number {
	const m = Math.max(...v);
	if (!Number.isFinite(m)) return m;
	let s = 0;
	for (const x of v) s += Math.exp(x - m);
	return m + Math.log(s);
}

/** log(weight_k) + log N(x | component k), per point and component. */
function weightedLogProb(X: Matrix, mix: Mixture): Matrix {
	return X.map((x) => mix.map((g) => Math.log(g.weight) + logDensity(x, g.mean, g.cov)));
}

/** E-step: the posterior probability of each component for each point (`predict_proba`). */
export function responsibilities(X: Matrix, mix: Mixture): Matrix {
	return weightedLogProb(X, mix).map((row) => {
		const norm = logSumExp(row);
		return row.map((v) => Math.exp(v - norm));
	});
}

/** Mean log-likelihood per point (sklearn `score`). Higher is better. */
export function meanLogLikelihood(X: Matrix, mix: Mixture): number {
	let s = 0;
	for (const row of weightedLogProb(X, mix)) s += logSumExp(row);
	return s / X.length;
}

/**
 * M-step: weights, means and covariances from soft counts (sklearn's formulas, incl. reg_covar).
 * `diag` keeps the diagonal of each full covariance, `spherical` the mean of that diagonal, and
 * `tied` pools every component's scatter into one matrix divided by n.
 */
export function mStep(
	X: Matrix,
	resp: Matrix,
	{ regCovar = REG_COVAR, covType = 'full' }: { regCovar?: number; covType?: CovType } = {}
): Mixture {
	const n = X.length;
	const p = X[0].length;
	const K = resp[0].length;
	const mix: Mixture = [];
	let total = 0;
	for (let k = 0; k < K; k++) {
		let nk = 10 * Number.EPSILON; // as sklearn, so an empty component does not divide by 0
		for (let i = 0; i < n; i++) nk += resp[i][k];
		const mean = new Array<number>(p).fill(0);
		for (let i = 0; i < n; i++) for (let j = 0; j < p; j++) mean[j] += resp[i][k] * X[i][j];
		for (let j = 0; j < p; j++) mean[j] /= nk;
		// Scatter Σ r·(x − μ)(x − μ)ᵀ; divided by nk below (by the total for `tied`).
		const cov = Array.from({ length: p }, () => new Array<number>(p).fill(0));
		for (let i = 0; i < n; i++)
			for (let a = 0; a < p; a++)
				for (let b = 0; b < p; b++)
					cov[a][b] += resp[i][k] * (X[i][a] - mean[a]) * (X[i][b] - mean[b]);
		mix.push({ weight: nk, mean, cov });
		total += nk;
	}
	const shape = (S: Matrix, count: number): Matrix => {
		const c = S.map((row) => row.map((v) => v / count));
		if (covType === 'diag' || covType === 'spherical') {
			let mean = 0;
			for (let a = 0; a < p; a++) mean += c[a][a] / p;
			for (let a = 0; a < p; a++)
				for (let b = 0; b < p; b++) c[a][b] = a !== b ? 0 : covType === 'diag' ? c[a][a] : mean;
		}
		for (let a = 0; a < p; a++) c[a][a] += regCovar;
		return c;
	};
	if (covType === 'tied') {
		const pooled = Array.from({ length: p }, (_, a) =>
			Array.from({ length: p }, (_, b) => mix.reduce((s, g) => s + g.cov[a][b], 0))
		);
		const shared = shape(pooled, total);
		return mix.map((g) => ({ weight: g.weight / total, mean: g.mean, cov: shared }));
	}
	return mix.map((g) => ({ weight: g.weight / total, mean: g.mean, cov: shape(g.cov, g.weight) }));
}

export function emStep(X: Matrix, mix: Mixture, covType: CovType = 'full'): Mixture {
	return mStep(X, responsibilities(X, mix), { covType });
}

/**
 * EM from `start`: the start and the mixture after each iteration. Stops when the mean
 * log-likelihood rises by less than `tol` (sklearn's default 1e-3), or after `maxIter` steps.
 */
export function emPath(
	X: Matrix,
	start: Mixture,
	{
		maxIter = 100,
		tol = 1e-3,
		covType = 'full'
	}: { maxIter?: number; tol?: number; covType?: CovType } = {}
): Mixture[] {
	const path = [start];
	let ll = meanLogLikelihood(X, start);
	for (let i = 0; i < maxIter; i++) {
		const next = emStep(X, path.at(-1)!, covType);
		path.push(next);
		const nextLl = meanLogLikelihood(X, next);
		if (Math.abs(nextLl - ll) < tol) break;
		ll = nextLl;
	}
	return path;
}

/** Hard assignment of each point to its most responsible component (sklearn `predict`). */
export function predictComponent(X: Matrix, mix: Mixture): number[] {
	return responsibilities(X, mix).map((r) => r.indexOf(Math.max(...r)));
}

/** sklearn's default start: one M-step on the hard labels of a k-means fit. */
export function kmeansStart(X: Matrix, k: number, seed = 0, covType: CovType = 'full'): Mixture {
	const { labels } = fitKMeans(X, k, { seed, nInit: 1 });
	return mStep(
		X,
		labels.map((l) => Array.from({ length: k }, (_, j) => (j === l ? 1 : 0))),
		{ covType }
	);
}

export function fitGmm(X: Matrix, k: number, seed = 0, covType: CovType = 'full'): Mixture {
	return emPath(X, kmeansStart(X, k, seed, covType), { maxIter: 500, tol: 1e-6, covType }).at(-1)!;
}

/**
 * Free parameters of a mixture (sklearn `_n_parameters`): k·p means, k − 1 weights and the
 * covariances: k·p(p+1)/2 for `full`, p(p+1)/2 for `tied`, k·p for `diag`, k for `spherical`.
 */
export function nParameters(k: number, p: number, covType: CovType): number {
	const cov = {
		full: (k * p * (p + 1)) / 2,
		tied: (p * (p + 1)) / 2,
		diag: k * p,
		spherical: k
	}[covType];
	return k * p + (k - 1) + cov;
}

/** Bayesian information criterion (sklearn `bic`): −2·log-likelihood + parameters·log n. Lower is better. */
export function bic(X: Matrix, mix: Mixture, covType: CovType): number {
	const n = X.length;
	return (
		-2 * n * meanLogLikelihood(X, mix) + nParameters(mix.length, X[0].length, covType) * Math.log(n)
	);
}

/**
 * Best of `nInit` EM runs from k-means starts with seeds seed, seed + 1, …, like
 * `GaussianMixture(k, covariance_type=covType, n_init=nInit)`, with its BIC.
 */
export function fitGmmBest(
	X: Matrix,
	k: number,
	{
		covType = 'full',
		nInit = 10,
		seed = 0
	}: { covType?: CovType; nInit?: number; seed?: number } = {}
): { mixture: Mixture; logLikelihood: number; bic: number } {
	let best: Mixture | null = null;
	let bestLl = -Infinity;
	for (let r = 0; r < nInit; r++) {
		const mixture = fitGmm(X, k, seed + r, covType);
		const ll = meanLogLikelihood(X, mixture);
		if (ll > bestLl) [best, bestLl] = [mixture, ll];
	}
	return { mixture: best!, logLikelihood: bestLl, bic: bic(X, best!, covType) };
}

/**
 * sklearn's `init_params='random_from_data'`: k distinct random points get responsibility 1 for
 * one component each and every other point 0, so one M-step puts the means on those points with
 * tiny covariances.
 */
export function randomDataStart(X: Matrix, k: number, rng: { next(): number }): Mixture {
	const picks: number[] = [];
	while (picks.length < k) {
		const i = Math.floor(rng.next() * X.length);
		if (!picks.includes(i)) picks.push(i);
	}
	return mStep(
		X,
		X.map((_, i) => Array.from({ length: k }, (_, j) => (picks[j] === i ? 1 : 0)))
	);
}

/**
 * Best of `nInit` EM runs from random data points (highest mean log-likelihood), like
 * `GaussianMixture(init_params='random_from_data', n_init=nInit)`. Useful where the k-means
 * start already sits in the wrong basin, e.g. long thin clusters that k-means cuts across.
 */
export function fitGmmRestarts(
	X: Matrix,
	k: number,
	{ seed = 0, nInit = 10 }: { seed?: number; nInit?: number } = {}
): { mixture: Mixture; logLikelihood: number } {
	const rng = createRng(seed);
	let best: { mixture: Mixture; logLikelihood: number } | null = null;
	for (let r = 0; r < nInit; r++) {
		const mixture = emPath(X, randomDataStart(X, k, rng), { maxIter: 500, tol: 1e-6 }).at(-1)!;
		const logLikelihood = meanLogLikelihood(X, mixture);
		if (!best || logLikelihood > best.logLikelihood) best = { mixture, logLikelihood };
	}
	return best!;
}

/**
 * Axes of the 1-σ ellipse of a 2×2 covariance: standard deviations along the principal axes
 * (rx ≥ ry) and the angle of the rx axis in radians, counter-clockwise from the x-axis.
 */
export function covEllipse(cov: Matrix): { rx: number; ry: number; angle: number } {
	const [[a, b], [, d]] = cov;
	const mid = (a + d) / 2;
	const r = Math.hypot((a - d) / 2, b);
	const l1 = mid + r;
	const l2 = Math.max(0, mid - r);
	const angle = 0.5 * Math.atan2(2 * b, a - d);
	return { rx: Math.sqrt(l1), ry: Math.sqrt(l2), angle };
}

/** The covariance whose 1-σ ellipse has these axes (inverse of `covEllipse`). */
export function ellipseCov(rx: number, ry: number, angle: number): Matrix {
	const c = Math.cos(angle);
	const s = Math.sin(angle);
	const l1 = rx * rx;
	const l2 = ry * ry;
	return [
		[l1 * c * c + l2 * s * s, (l1 - l2) * c * s],
		[(l1 - l2) * c * s, l1 * s * s + l2 * c * c]
	];
}

/** The Gaussian mixture as a `ModelSpec`: loss = minus the mean log-likelihood. */
export const gmm = {
	loss: (mix: Mixture, data: { X: Matrix; k: number }) => -meanLogLikelihood(data.X, mix),
	fit: (data: { X: Matrix; k: number }) => fitGmm(data.X, data.k),
	path: (
		data: { X: Matrix; k: number },
		start: Mixture,
		options?: { maxIter?: number; tol?: number }
	) => emPath(data.X, start, options)
} satisfies ModelSpec<Mixture, { X: Matrix; k: number }, { maxIter?: number; tol?: number }>;

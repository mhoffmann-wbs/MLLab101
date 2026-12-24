import { fitKMeans } from './kmeans.ts';
import { createRng } from './rng.ts';
import type { Matrix } from './linalg.ts';
import type { ModelSpec } from './types.ts';

/**
 * Gaussian mixture with full covariances, fitted by EM (sklearn
 * `GaussianMixture(covariance_type='full')`). The E-step gives each point a responsibility per
 * component; the M-step refits weight, mean and covariance from those soft counts.
 */
export interface Gaussian {
	weight: number;
	mean: number[];
	cov: Matrix;
}

export type Mixture = Gaussian[];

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

/** M-step: weights, means and covariances from soft counts (sklearn's formulas, incl. reg_covar). */
export function mStep(X: Matrix, resp: Matrix, regCovar = REG_COVAR): Mixture {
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
		const cov = Array.from({ length: p }, () => new Array<number>(p).fill(0));
		for (let i = 0; i < n; i++)
			for (let a = 0; a < p; a++)
				for (let b = 0; b < p; b++)
					cov[a][b] += resp[i][k] * (X[i][a] - mean[a]) * (X[i][b] - mean[b]);
		for (let a = 0; a < p; a++) {
			for (let b = 0; b < p; b++) cov[a][b] /= nk;
			cov[a][a] += regCovar;
		}
		mix.push({ weight: nk, mean, cov });
		total += nk;
	}
	return mix.map((g) => ({ ...g, weight: g.weight / total }));
}

export function emStep(X: Matrix, mix: Mixture): Mixture {
	return mStep(X, responsibilities(X, mix));
}

/**
 * EM from `start`: the start and the mixture after each iteration. Stops when the mean
 * log-likelihood rises by less than `tol` (sklearn's default 1e-3), or after `maxIter` steps.
 */
export function emPath(
	X: Matrix,
	start: Mixture,
	{ maxIter = 100, tol = 1e-3 }: { maxIter?: number; tol?: number } = {}
): Mixture[] {
	const path = [start];
	let ll = meanLogLikelihood(X, start);
	for (let i = 0; i < maxIter; i++) {
		const next = emStep(X, path.at(-1)!);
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
export function kmeansStart(X: Matrix, k: number, seed = 0): Mixture {
	const { labels } = fitKMeans(X, k, { seed, nInit: 1 });
	return mStep(
		X,
		labels.map((l) => Array.from({ length: k }, (_, j) => (j === l ? 1 : 0)))
	);
}

export function fitGmm(X: Matrix, k: number, seed = 0): Mixture {
	return emPath(X, kmeansStart(X, k, seed), { maxIter: 500, tol: 1e-6 }).at(-1)!;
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

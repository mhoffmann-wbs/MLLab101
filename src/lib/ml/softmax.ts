import { column, dot, mean, solve, std, type Matrix } from './linalg.ts';
import { argmax } from './metrics.ts';
import { softmax } from './nn.ts';
import type { ModelSpec, XYMatrix } from './types.ts';

/**
 * Multinomial (softmax) logistic regression for K classes, labels 0…K−1:
 * score z_k = intercepts[k] + Σ_j weights[k][j] · x[j], P(class k | x) = softmax(z)_k.
 * Adding the same vector to every class's weights (or the same number to every intercept)
 * changes no probability; fits return the centred parameters (summing to 0 over the classes),
 * as scikit-learn does.
 */
export interface SoftmaxModel {
	/** One row per class, one column per feature. */
	weights: number[][];
	intercepts: number[];
}

export const scores = (m: SoftmaxModel, row: ArrayLike<number>) =>
	m.intercepts.map((b, k) => b + dot(m.weights[k], row));

export const predictProbaSoftmax = (m: SoftmaxModel, row: ArrayLike<number>) =>
	softmax(scores(m, row));

export const predictLabelSoftmax = (m: SoftmaxModel, row: ArrayLike<number>) =>
	argmax(scores(m, row));

/** Mean log loss −log P(true class), computed from the scores (log-sum-exp, no rounding to 0). */
export function logLossSoftmax(m: SoftmaxModel, X: Matrix, y: ArrayLike<number>): number {
	let s = 0;
	for (let i = 0; i < X.length; i++) {
		const z = scores(m, X[i]);
		const max = Math.max(...z);
		const lse = max + Math.log(z.reduce((a, v) => a + Math.exp(v - max), 0));
		s += lse - z[y[i]];
	}
	return s / X.length;
}

/** Subtract the class mean from every weight column and from the intercepts. */
export function centreSoftmax(m: SoftmaxModel): SoftmaxModel {
	const K = m.intercepts.length;
	const p = m.weights[0]?.length ?? 0;
	const mw = Array.from({ length: p }, (_, j) => m.weights.reduce((s, w) => s + w[j], 0) / K);
	const mb = m.intercepts.reduce((s, v) => s + v, 0) / K;
	return {
		weights: m.weights.map((w) => w.map((v, j) => v - mw[j])),
		intercepts: m.intercepts.map((b) => b - mb)
	};
}

/**
 * The model of "nearest class centre": with centres c_k and steepness s,
 * z_k = s · (c_k · x − ‖c_k‖² / 2), so z_k − z_l = s · (‖x − c_l‖² − ‖x − c_k‖²) / 2.
 * Each pairwise boundary is the perpendicular bisector of two centres. Every linear softmax
 * model can be written this way (up to the shift that changes nothing).
 */
export function softmaxFromCentres(centres: number[][], s: number): SoftmaxModel {
	return {
		weights: centres.map((c) => c.map((v) => s * v)),
		intercepts: centres.map((c) => (-s * dot(c, c)) / 2)
	};
}

/**
 * sklearn's objective for multinomial `LogisticRegression(C=C)`: C · Σ log loss + ½‖W‖²
 * (intercepts not penalised). C = Infinity: the summed log loss alone.
 */
export function softmaxObjective(
	m: SoftmaxModel,
	X: Matrix,
	y: ArrayLike<number>,
	C = Infinity
): number {
	const sum = logLossSoftmax(m, X, y) * X.length;
	if (C === Infinity) return sum;
	return C * sum + 0.5 * m.weights.reduce((s, w) => s + dot(w, w), 0);
}

/**
 * Fit by Newton's method on all K·(p+1) parameters. The Hessian is singular along the shifts
 * that change nothing (the same number added to every intercept, and without a penalty to every
 * class's weight j). The gradient is orthogonal to them, so adding u·uᵀ for each such direction u
 * makes the system solvable without changing the step; starting from 0, every iterate stays
 * centred. Needs overlapping classes when C = Infinity.
 */
export function fitSoftmax(
	X: Matrix,
	y: ArrayLike<number>,
	{
		C = Infinity,
		classes,
		tol = 1e-12,
		maxIter = 100
	}: { C?: number; classes?: number; tol?: number; maxIter?: number } = {}
): SoftmaxModel {
	const n = X.length;
	const p = X[0]?.length ?? 0;
	const K = classes ?? Math.max(...Array.from(y)) + 1;
	const q = p + 1;
	const lambda = C === Infinity ? 0 : 1 / C;
	// θ[k·q + a]: a = 0 intercept of class k, a = 1…p its weights
	let theta = new Array<number>(K * q).fill(0);
	for (let it = 0; it < maxIter; it++) {
		const g = new Array<number>(K * q).fill(0);
		const H = Array.from({ length: K * q }, () => new Array<number>(K * q).fill(0));
		for (let i = 0; i < n; i++) {
			const row = [1, ...X[i]];
			const P = softmax(
				Array.from({ length: K }, (_, k) => dot(theta.slice(k * q, (k + 1) * q), row))
			);
			for (let k = 0; k < K; k++) {
				const r = P[k] - (y[i] === k ? 1 : 0);
				for (let a = 0; a < q; a++) {
					g[k * q + a] += r * row[a];
					for (let l = 0; l < K; l++) {
						const w = P[k] * ((k === l ? 1 : 0) - P[l]);
						for (let b = 0; b < q; b++) H[k * q + a][l * q + b] += w * row[a] * row[b];
					}
				}
			}
		}
		for (let k = 0; k < K; k++)
			for (let a = 1; a < q; a++) {
				g[k * q + a] += lambda * theta[k * q + a];
				H[k * q + a][k * q + a] += lambda;
			}
		if (Math.max(...g.map(Math.abs)) <= tol * n) break;
		for (let a = 0; a < (lambda === 0 ? q : 1); a++)
			for (let k = 0; k < K; k++) for (let l = 0; l < K; l++) H[k * q + a][l * q + a] += 1 / K;
		const step = solve(H, g);
		theta = theta.map((v, j) => v - step[j]);
	}
	return centreSoftmax({
		weights: Array.from({ length: K }, (_, k) => theta.slice(k * q + 1, (k + 1) * q)),
		intercepts: Array.from({ length: K }, (_, k) => theta[k * q])
	});
}

/**
 * Full-batch gradient descent on the mean log loss from `start`, on standardised features (one
 * learning rate suits every weight); every state is converted back to the original units.
 * Returns the path including the start.
 */
export function gradientDescentSoftmax(
	X: Matrix,
	y: ArrayLike<number>,
	start: SoftmaxModel,
	{ learningRate = 0.5, steps = 100 } = {}
): SoftmaxModel[] {
	const n = X.length;
	const K = start.intercepts.length;
	const p = start.weights[0]?.length ?? 0;
	const mx = Array.from({ length: p }, (_, j) => mean(column(X, j)));
	const sx = Array.from({ length: p }, (_, j) => std(column(X, j)));
	if (sx.some((s) => s === 0)) throw new Error('gradientDescentSoftmax: a feature is constant');
	const Z = X.map((row) => row.map((v, j) => (v - mx[j]) / sx[j]));
	let B = start.weights.map((w) => w.map((v, j) => v * sx[j]));
	let a = start.intercepts.map((b, k) => b + dot(start.weights[k], mx));
	const toModel = (): SoftmaxModel => {
		const weights = B.map((w) => w.map((v, j) => v / sx[j]));
		return { weights, intercepts: a.map((v, k) => v - dot(weights[k], mx)) };
	};
	const path = [toModel()];
	for (let s = 0; s < steps; s++) {
		const ga = new Array<number>(K).fill(0);
		const gB = Array.from({ length: K }, () => new Array<number>(p).fill(0));
		for (let i = 0; i < n; i++) {
			const P = softmax(a.map((v, k) => v + dot(B[k], Z[i])));
			for (let k = 0; k < K; k++) {
				const r = (P[k] - (y[i] === k ? 1 : 0)) / n;
				ga[k] += r;
				for (let j = 0; j < p; j++) gB[k][j] += r * Z[i][j];
			}
		}
		a = a.map((v, k) => v - learningRate * ga[k]);
		B = B.map((w, k) => w.map((v, j) => v - learningRate * gB[k][j]));
		path.push(toModel());
	}
	return path;
}

/** Unpenalised multinomial logistic regression in the common model shape. */
export const softmaxRegression = {
	loss: (m, d) => logLossSoftmax(m, d.X, d.y),
	fit: (d) => fitSoftmax(d.X, d.y),
	path: (d, start, options) => gradientDescentSoftmax(d.X, d.y, start, options)
} satisfies ModelSpec<SoftmaxModel, XYMatrix, { learningRate?: number; steps?: number }>;

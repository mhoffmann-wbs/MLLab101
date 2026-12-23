import { column, dot, mean, solve, std, type Matrix } from './linalg.ts';
import type { LinearModel } from './linear.ts';
import { sigmoid, softplus } from './metrics.ts';
import type { ModelSpec, XYMatrix } from './types.ts';

/**
 * Binary logistic regression, P(y = 1 | x) = σ(intercept + Σ weights[j] · x[j]), labels 0/1.
 * The decision boundary is the line (plane) where the linear part is 0; ‖weights‖ sets how
 * steeply the probability changes across it.
 */
export type LogisticModel = LinearModel;

export const linearPart = (m: LogisticModel, row: ArrayLike<number>) =>
	m.intercept + dot(m.weights, row);

export function predictProba(m: LogisticModel, row: ArrayLike<number>): number {
	return sigmoid(linearPart(m, row));
}

export function predictLabel(m: LogisticModel, row: ArrayLike<number>): number {
	return linearPart(m, row) > 0 ? 1 : 0;
}

/**
 * Mean log loss of any parameters, computed from the linear part (exact even where σ rounds
 * to 0 or 1): log(1 + e^z) − y·z.
 */
export function logLossLogistic(m: LogisticModel, X: Matrix, y: ArrayLike<number>): number {
	let s = 0;
	for (let i = 0; i < X.length; i++) {
		const z = linearPart(m, X[i]);
		s += softplus(z) - y[i] * z;
	}
	return s / X.length;
}

/**
 * sklearn's objective for `LogisticRegression(C=C)`: C · Σ log loss + ½‖w‖² (intercept not
 * penalised). C = Infinity means no penalty (`penalty=None`); then this is the summed log loss.
 */
export function logisticObjective(
	m: LogisticModel,
	X: Matrix,
	y: ArrayLike<number>,
	C = Infinity
): number {
	const sum = logLossLogistic(m, X, y) * X.length;
	return C === Infinity ? sum : C * sum + 0.5 * dot(m.weights, m.weights);
}

/**
 * Fit by Newton's method on sklearn's objective (exact up to `tol` on the gradient). Needs
 * overlapping classes when C = Infinity: on separable data the weights grow without bound,
 * and the fit stops after `maxIter` steps.
 */
export function fitLogistic(
	X: Matrix,
	y: ArrayLike<number>,
	{ C = Infinity, tol = 1e-12, maxIter = 100 }: { C?: number; tol?: number; maxIter?: number } = {}
): LogisticModel {
	const n = X.length;
	const p = X[0]?.length ?? 0;
	// θ = [intercept, w_1 … w_p]; scale the loss by 1/C so that C = ∞ needs no special case
	const lambda = C === Infinity ? 0 : 1 / C;
	let theta = new Array<number>(p + 1).fill(0);
	for (let it = 0; it < maxIter; it++) {
		const g = new Array<number>(p + 1).fill(0);
		const H = Array.from({ length: p + 1 }, () => new Array<number>(p + 1).fill(0));
		for (let i = 0; i < n; i++) {
			const row = [1, ...X[i]];
			const q = sigmoid(dot(theta, row));
			const r = q - y[i];
			const w = q * (1 - q);
			for (let a = 0; a <= p; a++) {
				g[a] += r * row[a];
				for (let b = 0; b <= p; b++) H[a][b] += w * row[a] * row[b];
			}
		}
		for (let a = 1; a <= p; a++) {
			g[a] += lambda * theta[a];
			H[a][a] += lambda;
		}
		const step = solve(H, g);
		theta = theta.map((v, a) => v - step[a]);
		if (Math.max(...g.map(Math.abs)) <= tol * n) break;
	}
	return { intercept: theta[0], weights: theta.slice(1) };
}

/**
 * Full-batch gradient descent on the mean log loss from `start`. Like `gradientDescentLinear`
 * it steps on standardised features and converts every state back to the original units.
 * Returns the path including the start.
 */
export function gradientDescentLogistic(
	X: Matrix,
	y: ArrayLike<number>,
	start: LogisticModel,
	{ learningRate = 0.5, steps = 100 } = {}
): LogisticModel[] {
	const n = X.length;
	const p = start.weights.length;
	const mx = Array.from({ length: p }, (_, j) => mean(column(X, j)));
	const sx = Array.from({ length: p }, (_, j) => std(column(X, j)));
	if (sx.some((s) => s === 0)) throw new Error('gradientDescentLogistic: a feature is constant');
	const Z = X.map((row) => row.map((v, j) => (v - mx[j]) / sx[j]));
	let b = start.weights.map((w, j) => w * sx[j]);
	let a = start.intercept + dot(start.weights, mx);
	const toModel = (): LogisticModel => {
		const weights = b.map((v, j) => v / sx[j]);
		return { weights, intercept: a - dot(weights, mx) };
	};
	const path = [toModel()];
	for (let s = 0; s < steps; s++) {
		let ga = 0;
		const gb = new Array<number>(p).fill(0);
		for (let i = 0; i < n; i++) {
			const r = sigmoid(a + dot(b, Z[i])) - y[i];
			ga += r / n;
			for (let j = 0; j < p; j++) gb[j] += (r * Z[i][j]) / n;
		}
		a -= learningRate * ga;
		b = b.map((v, j) => v - learningRate * gb[j]);
		path.push(toModel());
	}
	return path;
}

/** Unpenalised logistic regression in the common model shape (loss = mean log loss). */
export const logisticRegression = {
	loss: (m, d) => logLossLogistic(m, d.X, d.y),
	fit: (d) => fitLogistic(d.X, d.y),
	path: (d, start, options) => gradientDescentLogistic(d.X, d.y, start, options)
} satisfies ModelSpec<LogisticModel, XYMatrix, { learningRate?: number; steps?: number }>;

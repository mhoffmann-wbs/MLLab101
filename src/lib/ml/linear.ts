import { column, dot, lstsq, lstsqMinNorm, mean, solve, std, type Matrix } from './linalg.ts';
import type { ModelSpec, XYMatrix } from './types.ts';

/**
 * Linear model with several features, ŷ = intercept + Σ weights[j] · x[j].
 * Used by multiple regression, polynomial regression (on polynomial features) and ridge/lasso.
 * The intercept is never penalised, as in scikit-learn.
 */
export interface LinearModel {
	weights: number[];
	intercept: number;
}

export function predictRow(m: LinearModel, row: ArrayLike<number>): number {
	return m.intercept + dot(m.weights, row);
}

export function predictAll(m: LinearModel, X: Matrix): number[] {
	return X.map((row) => predictRow(m, row));
}

/** Mean squared error on (X, y). */
export function mseLinear(m: LinearModel, X: Matrix, y: ArrayLike<number>): number {
	let s = 0;
	for (let i = 0; i < X.length; i++) s += (y[i] - predictRow(m, X[i])) ** 2;
	return s / X.length;
}

/** 1 − SSE / SST. */
export function r2Linear(m: LinearModel, X: Matrix, y: ArrayLike<number>): number {
	const my = mean(y);
	let sst = 0;
	for (let i = 0; i < y.length; i++) sst += (y[i] - my) ** 2;
	return 1 - (mseLinear(m, X, y) * y.length) / sst;
}

export const l1 = (w: ArrayLike<number>) => Array.from(w).reduce((s, v) => s + Math.abs(v), 0);
export const l2 = (w: ArrayLike<number>) => Math.sqrt(dot(w, w));

/** Column means of X and the centred copies of X and y (how the intercept is split off). */
function centre(X: Matrix, y: ArrayLike<number>) {
	const p = X[0]?.length ?? 0;
	const mx = Array.from({ length: p }, (_, j) => mean(column(X, j)));
	const my = mean(y);
	const Xc = X.map((row) => row.map((v, j) => v - mx[j]));
	const yc = Array.from(y, (v) => v - my);
	return { mx, my, Xc, yc };
}

const withIntercept = (w: number[], mx: number[], my: number): LinearModel => ({
	weights: w,
	intercept: my - dot(mx, w)
});

/**
 * Ordinary least squares with intercept (sklearn `LinearRegression`), solved by QR. With linearly
 * dependent columns it returns sklearn's minimum-norm solution instead of failing.
 */
export function fitLinear(X: Matrix, y: ArrayLike<number>): LinearModel {
	const { mx, my, Xc, yc } = centre(X, y);
	let w: number[];
	try {
		w = lstsq(Xc, yc);
	} catch {
		w = lstsqMinNorm(Xc, yc);
	}
	return withIntercept(w, mx, my);
}

/**
 * Ridge regression with sklearn's objective ‖y − Xw − b‖² + α‖w‖² (sum, not mean, of squares).
 * Closed form on centred data: w = (XcᵀXc + αI)⁻¹ Xcᵀyc.
 */
export function fitRidge(X: Matrix, y: ArrayLike<number>, alpha: number): LinearModel {
	const { mx, my, Xc, yc } = centre(X, y);
	const p = mx.length;
	const n = Xc.length;
	if (p > n && alpha > 0) {
		// Dual form w = Xcᵀ (Xc Xcᵀ + αI)⁻¹ yc: the same solution from an n × n system instead of
		// p × p (feature hashing with 1024 columns and 120 rows would otherwise take seconds).
		const K: Matrix = Xc.map((a, i) => Xc.map((b, j) => dot(a, b) + (i === j ? alpha : 0)));
		const c = solve(K, yc);
		const w = Array.from({ length: p }, (_, j) => {
			let s = 0;
			for (let i = 0; i < n; i++) s += Xc[i][j] * c[i];
			return s;
		});
		return withIntercept(w, mx, my);
	}
	const A: Matrix = Array.from({ length: p }, (_, i) =>
		Array.from({ length: p }, (_, j) => {
			let s = 0;
			for (const row of Xc) s += row[i] * row[j];
			return s + (i === j ? alpha : 0);
		})
	);
	const b = Array.from({ length: p }, (_, j) => dot(column(Xc, j), yc));
	return withIntercept(solve(A, b), mx, my);
}

/**
 * Lasso with sklearn's objective 1/(2n)·‖y − Xw − b‖² + α‖w‖₁, by cyclic coordinate descent on
 * centred data until no weight moves more than `tol`.
 */
export function fitLasso(
	X: Matrix,
	y: ArrayLike<number>,
	alpha: number,
	{
		tol = 1e-12,
		maxIter = 100_000,
		start
	}: { tol?: number; maxIter?: number; start?: number[] } = {}
): LinearModel {
	const { mx, my, Xc, yc } = centre(X, y);
	const n = Xc.length;
	const p = mx.length;
	const cols = Array.from({ length: p }, (_, j) => column(Xc, j));
	const sq = cols.map((c) => dot(c, c) / n);
	const w = start ? start.slice() : new Array<number>(p).fill(0);
	const r = yc.map((v, i) => v - dot(Xc[i], w));
	for (let it = 0; it < maxIter; it++) {
		let maxDelta = 0;
		for (let j = 0; j < p; j++) {
			if (sq[j] === 0) continue;
			const c = cols[j];
			const rho = dot(c, r) / n + sq[j] * w[j];
			const next = (Math.sign(rho) * Math.max(Math.abs(rho) - alpha, 0)) / sq[j];
			const d = next - w[j];
			if (d !== 0) {
				for (let i = 0; i < n; i++) r[i] -= d * c[i];
				w[j] = next;
				maxDelta = Math.max(maxDelta, Math.abs(d));
			}
		}
		if (maxDelta <= tol) break;
	}
	return withIntercept(w, mx, my);
}

/** sklearn's ridge objective for any parameters: SSE + α‖w‖². */
export function ridgeObjective(m: LinearModel, X: Matrix, y: ArrayLike<number>, alpha: number) {
	return mseLinear(m, X, y) * X.length + alpha * dot(m.weights, m.weights);
}

/** sklearn's lasso objective for any parameters: SSE/(2n) + α‖w‖₁. */
export function lassoObjective(m: LinearModel, X: Matrix, y: ArrayLike<number>, alpha: number) {
	return mseLinear(m, X, y) / 2 + alpha * l1(m.weights);
}

export type Penalty = 'ridge' | 'lasso';

export function fitPenalized(X: Matrix, y: ArrayLike<number>, penalty: Penalty, alpha: number) {
	return penalty === 'ridge' ? fitRidge(X, y, alpha) : fitLasso(X, y, alpha);
}

/** The fitted model for every α (coefficient paths). Lasso paths are warm-started. */
export function penaltyPath(
	X: Matrix,
	y: ArrayLike<number>,
	penalty: Penalty,
	alphas: number[]
): LinearModel[] {
	if (penalty === 'ridge') return alphas.map((a) => fitRidge(X, y, a));
	let start: number[] | undefined;
	return alphas.map((a) => {
		const m = fitLasso(X, y, a, { start });
		start = m.weights;
		return m;
	});
}

/**
 * The constrained form of the same models: the lowest MSE with ‖w‖₂ ≤ budget (ridge) or
 * ‖w‖₁ ≤ budget (lasso). Returns the OLS fit if it already lies inside the budget; otherwise
 * the penalised fit whose α puts the weights exactly on the boundary (found by bisection on log α).
 * `alpha` is that α in sklearn's convention for the penalty.
 */
export function fitConstrained(
	X: Matrix,
	y: ArrayLike<number>,
	penalty: Penalty,
	budget: number
): { model: LinearModel; alpha: number } {
	const norm = penalty === 'ridge' ? l2 : l1;
	const ols = fitLinear(X, y);
	if (norm(ols.weights) <= budget) return { model: ols, alpha: 0 };
	if (budget <= 0) {
		return { model: { weights: ols.weights.map(() => 0), intercept: mean(y) }, alpha: Infinity };
	}
	let lo = -12;
	let hi = 12;
	let best = fitPenalized(X, y, penalty, 10 ** hi);
	for (let k = 0; k < 100 && hi - lo > 1e-12; k++) {
		const mid = (lo + hi) / 2;
		const m = fitPenalized(X, y, penalty, 10 ** mid);
		if (norm(m.weights) > budget) lo = mid;
		else {
			hi = mid;
			best = m;
		}
	}
	return { model: best, alpha: 10 ** hi };
}

/**
 * Full-batch gradient descent on the MSE from `start`. Like `linreg.gradientDescent` it works on
 * standardised features (one learning rate suits every weight) and converts each state back to
 * the original units. Returns the path including the start.
 */
export function gradientDescentLinear(
	X: Matrix,
	y: ArrayLike<number>,
	start: LinearModel,
	{ learningRate = 0.1, steps = 50 } = {}
): LinearModel[] {
	const n = X.length;
	const p = start.weights.length;
	const mx = Array.from({ length: p }, (_, j) => mean(column(X, j)));
	const sx = Array.from({ length: p }, (_, j) => std(column(X, j)));
	if (sx.some((s) => s === 0)) throw new Error('gradientDescentLinear: a feature is constant');
	const Z = X.map((row) => row.map((v, j) => (v - mx[j]) / sx[j]));
	// ŷ = a + Σ b_j z_j  ⇔  w_j = b_j / sx_j, intercept = a − Σ b_j mx_j / sx_j
	let b = start.weights.map((w, j) => w * sx[j]);
	let a = start.intercept + dot(start.weights, mx);
	const toModel = (): LinearModel => {
		const weights = b.map((v, j) => v / sx[j]);
		return { weights, intercept: a - dot(weights, mx) };
	};
	const path = [toModel()];
	for (let s = 0; s < steps; s++) {
		let ga = 0;
		const gb = new Array<number>(p).fill(0);
		for (let i = 0; i < n; i++) {
			const r = y[i] - (a + dot(b, Z[i]));
			ga += (-2 * r) / n;
			for (let j = 0; j < p; j++) gb[j] += (-2 * r * Z[i][j]) / n;
		}
		a -= learningRate * ga;
		b = b.map((v, j) => v - learningRate * gb[j]);
		path.push(toModel());
	}
	return path;
}

/** Multiple linear regression in the common model shape. */
export const multipleRegression = {
	loss: (m, d) => mseLinear(m, d.X, d.y),
	fit: (d) => fitLinear(d.X, d.y),
	path: (d, start, options) => gradientDescentLinear(d.X, d.y, start, options)
} satisfies ModelSpec<LinearModel, XYMatrix, { learningRate?: number; steps?: number }>;

/** Standardise columns with the given (or X's own) means and population sds, like StandardScaler. */
export function standardize(X: Matrix, stats?: { mean: number[]; sd: number[] }) {
	const p = X[0]?.length ?? 0;
	const s = stats ?? {
		mean: Array.from({ length: p }, (_, j) => mean(column(X, j))),
		sd: Array.from({ length: p }, (_, j) => std(column(X, j)))
	};
	return {
		mean: s.mean,
		sd: s.sd,
		Z: X.map((row) => row.map((v, j) => (v - s.mean[j]) / s.sd[j]))
	};
}

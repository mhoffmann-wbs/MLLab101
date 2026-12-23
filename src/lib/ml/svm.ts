import { dot, type Matrix } from './linalg.ts';
import type { LinearModel } from './linear.ts';

/**
 * Support vector machines as in sklearn's `SVC` (libsvm). Labels are 0/1 and are used as
 * −1/+1 internally. The decision function is f(x) = Σ coef_i · K(sv_i, x) + intercept, with
 * coef_i = α_i·y_i; class 1 where f(x) > 0.
 */
export type Kernel = { type: 'linear' } | { type: 'rbf'; gamma: number };

export function kernelValue(kernel: Kernel, a: ArrayLike<number>, b: ArrayLike<number>): number {
	if (kernel.type === 'linear') return dot(a, b);
	let s = 0;
	for (let j = 0; j < a.length; j++) s += (a[j] - b[j]) ** 2;
	return Math.exp(-kernel.gamma * s);
}

export interface SvmModel {
	kernel: Kernel;
	/** Support vectors (rows with α > 0), their indices in X and their coefficients α·y. */
	supportVectors: Matrix;
	supportIndices: number[];
	coef: number[];
	intercept: number;
	/** α of every training row (0 for non-support vectors). */
	alpha: number[];
}

export function svmDecision(m: SvmModel, row: ArrayLike<number>): number {
	let f = m.intercept;
	for (let k = 0; k < m.coef.length; k++)
		f += m.coef[k] * kernelValue(m.kernel, m.supportVectors[k], row);
	return f;
}

/** The (weights, intercept) of a linear-kernel SVM, so it can be drawn as a line. */
export function svmLinear(m: SvmModel): LinearModel {
	if (m.kernel.type !== 'linear') throw new Error('svmLinear: kernel is not linear');
	const p = m.supportVectors[0]?.length ?? 0;
	const w = new Array<number>(p).fill(0);
	m.supportVectors.forEach((sv, k) => sv.forEach((v, j) => (w[j] += m.coef[k] * v)));
	return { weights: w, intercept: m.intercept };
}

const sign = (label: number) => (label === 1 ? 1 : -1);

/** Width of the margin band of a linear classifier, 2 / ‖w‖. */
export const marginWidth = (m: LinearModel) => 2 / Math.sqrt(dot(m.weights, m.weights));

/** Signed margins y_i · f(x_i): ≥ 1 outside the band on the right side, < 0 misclassified. */
export function functionalMargins(m: LinearModel, X: Matrix, y: ArrayLike<number>): number[] {
	return X.map((row, i) => sign(y[i]) * (m.intercept + dot(m.weights, row)));
}

/** Hinge loss max(0, 1 − y·f(x)) summed over the data. */
export function hingeLoss(m: LinearModel, X: Matrix, y: ArrayLike<number>): number {
	return functionalMargins(m, X, y).reduce((s, v) => s + Math.max(0, 1 - v), 0);
}

/** The soft-margin objective ½‖w‖² + C · Σ hinge, which `SVC(kernel='linear', C)` minimises. */
export function svmObjective(m: LinearModel, X: Matrix, y: ArrayLike<number>, C: number): number {
	return 0.5 * dot(m.weights, m.weights) + C * hingeLoss(m, X, y);
}

/**
 * Fit the dual problem with libsvm's SMO solver (second-order working-set selection, same
 * stopping rule and intercept). Exact up to `tol` on the KKT violation.
 */
export function fitSvm(
	X: Matrix,
	labels: ArrayLike<number>,
	{
		C = 1,
		kernel = { type: 'linear' },
		tol = 1e-8,
		maxIter = 1_000_000
	}: { C?: number; kernel?: Kernel; tol?: number; maxIter?: number } = {}
): SvmModel {
	const n = X.length;
	const y = Array.from(labels, sign);
	const K = X.map((a) => X.map((b) => kernelValue(kernel, a, b)));
	const Q = (i: number, j: number) => y[i] * y[j] * K[i][j];
	const QD = K.map((row, i) => row[i]);
	const TAU = 1e-12;
	const alpha = new Array<number>(n).fill(0);
	const G = new Array<number>(n).fill(-1); // gradient of ½αᵀQα − eᵀα
	const upper = (t: number) => alpha[t] >= C;
	const lower = (t: number) => alpha[t] <= 0;

	for (let iter = 0; iter < maxIter; iter++) {
		// Working set: i maximises −y·G over I_up, j by the second-order rule
		let Gmax = -Infinity;
		let i = -1;
		for (let t = 0; t < n; t++) {
			if (y[t] === 1 ? !upper(t) : !lower(t)) {
				if (-y[t] * G[t] >= Gmax) {
					Gmax = -y[t] * G[t];
					i = t;
				}
			}
		}
		let Gmax2 = -Infinity;
		let j = -1;
		let objMin = Infinity;
		for (let t = 0; t < n; t++) {
			if (y[t] === 1 ? lower(t) : upper(t)) continue;
			const v = y[t] * G[t];
			if (v >= Gmax2) Gmax2 = v;
			if (i < 0) continue;
			const gradDiff = Gmax + v;
			if (gradDiff > 0) {
				let quad = QD[i] + QD[t] - 2 * K[i][t];
				if (quad <= 0) quad = TAU;
				const obj = -(gradDiff * gradDiff) / quad;
				if (obj <= objMin) {
					objMin = obj;
					j = t;
				}
			}
		}
		if (Gmax + Gmax2 < tol || i < 0 || j < 0) break;

		const ai = alpha[i];
		const aj = alpha[j];
		if (y[i] !== y[j]) {
			let quad = QD[i] + QD[j] + 2 * Q(i, j);
			if (quad <= 0) quad = TAU;
			const delta = (-G[i] - G[j]) / quad;
			const diff = alpha[i] - alpha[j];
			alpha[i] += delta;
			alpha[j] += delta;
			if (diff > 0) {
				if (alpha[j] < 0) [alpha[j], alpha[i]] = [0, diff];
			} else if (alpha[i] < 0) [alpha[i], alpha[j]] = [0, -diff];
			if (diff > 0) {
				if (alpha[i] > C) [alpha[i], alpha[j]] = [C, C - diff];
			} else if (alpha[j] > C) [alpha[j], alpha[i]] = [C, C + diff];
		} else {
			let quad = QD[i] + QD[j] - 2 * Q(i, j);
			if (quad <= 0) quad = TAU;
			const delta = (G[i] - G[j]) / quad;
			const sum = alpha[i] + alpha[j];
			alpha[i] -= delta;
			alpha[j] += delta;
			if (sum > C) {
				if (alpha[i] > C) [alpha[i], alpha[j]] = [C, sum - C];
			} else if (alpha[j] < 0) [alpha[j], alpha[i]] = [0, sum];
			if (sum > C) {
				if (alpha[j] > C) [alpha[j], alpha[i]] = [C, sum - C];
			} else if (alpha[i] < 0) [alpha[i], alpha[j]] = [0, sum];
		}
		const di = alpha[i] - ai;
		const dj = alpha[j] - aj;
		for (let t = 0; t < n; t++) G[t] += Q(i, t) * di + Q(j, t) * dj;
	}

	// libsvm's ρ: mean of y·G over free vectors, else the middle of the feasible interval
	let ub = Infinity;
	let lb = -Infinity;
	let sumFree = 0;
	let nFree = 0;
	for (let t = 0; t < n; t++) {
		const yG = y[t] * G[t];
		if (upper(t)) {
			if (y[t] === -1) ub = Math.min(ub, yG);
			else lb = Math.max(lb, yG);
		} else if (lower(t)) {
			if (y[t] === 1) ub = Math.min(ub, yG);
			else lb = Math.max(lb, yG);
		} else {
			nFree++;
			sumFree += yG;
		}
	}
	const rho = nFree > 0 ? sumFree / nFree : (ub + lb) / 2;

	const supportIndices = alpha.flatMap((a, t) => (a > 0 ? [t] : []));
	return {
		kernel,
		supportVectors: supportIndices.map((t) => X[t].slice()),
		supportIndices,
		coef: supportIndices.map((t) => alpha[t] * y[t]),
		intercept: -rho,
		alpha
	};
}

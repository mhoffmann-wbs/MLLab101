import { fitLinear, mseLinear, predictRow, type LinearModel } from './linear.ts';
import type { Matrix } from './linalg.ts';

/**
 * Polynomial regression in one feature: ŷ = intercept + Σ_{k=1..d} weights[k−1] · u^k.
 * Work on a feature scaled to about [−1, 1] so that the coefficients stay comparable
 * (sklearn: `PolynomialFeatures(degree, include_bias=False)` + `LinearRegression`).
 */
export function polyFeatures(u: ArrayLike<number>, degree: number): Matrix {
	return Array.from(u, (v) => Array.from({ length: degree }, (_, k) => v ** (k + 1)));
}

export function predictPoly(m: LinearModel, u: number): number {
	return predictRow(
		m,
		m.weights.map((_, k) => u ** (k + 1))
	);
}

export function fitPoly(u: ArrayLike<number>, y: ArrayLike<number>, degree: number): LinearModel {
	if (degree === 0) {
		let s = 0;
		for (let i = 0; i < y.length; i++) s += y[i];
		return { weights: [], intercept: s / y.length };
	}
	return fitLinear(polyFeatures(u, degree), y);
}

export function msePoly(m: LinearModel, u: ArrayLike<number>, y: ArrayLike<number>): number {
	return mseLinear(m, polyFeatures(u, m.weights.length), y);
}

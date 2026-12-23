import type { ModelSpec, XY } from './types.ts';

/**
 * Simple linear regression, y ≈ intercept + slope · x.
 * Manual and fitted lines go through the same `predict`/`mse`, so their scores are comparable.
 */
export interface Line {
	slope: number;
	intercept: number;
}

export function predict(line: Line, x: number): number {
	return line.intercept + line.slope * x;
}

/** Mean squared error of the line on the data. */
export function mse(line: Line, xs: ArrayLike<number>, ys: ArrayLike<number>): number {
	let s = 0;
	for (let i = 0; i < xs.length; i++) s += (ys[i] - predict(line, xs[i])) ** 2;
	return s / xs.length;
}

/** Coefficient of determination: 1 − SSE / SST (can be negative for a bad line). */
export function r2(line: Line, xs: ArrayLike<number>, ys: ArrayLike<number>): number {
	const n = ys.length;
	let my = 0;
	for (let i = 0; i < n; i++) my += ys[i] / n;
	let sst = 0;
	for (let i = 0; i < n; i++) sst += (ys[i] - my) ** 2;
	return 1 - (mse(line, xs, ys) * n) / sst;
}

/** Ordinary least squares (closed form). Throws if all x are equal. */
export function fitOls(xs: ArrayLike<number>, ys: ArrayLike<number>): Line {
	const n = xs.length;
	let mx = 0;
	let my = 0;
	for (let i = 0; i < n; i++) {
		mx += xs[i] / n;
		my += ys[i] / n;
	}
	let sxy = 0;
	let sxx = 0;
	for (let i = 0; i < n; i++) {
		sxy += (xs[i] - mx) * (ys[i] - my);
		sxx += (xs[i] - mx) ** 2;
	}
	if (sxx === 0) throw new Error('fitOls: all x values are equal');
	const slope = sxy / sxx;
	return { slope, intercept: my - slope * mx };
}

/**
 * Full-batch gradient descent on the MSE, starting from `start`.
 * Like most ML libraries it works on the standardised feature z = (x − mean) / sd, where one
 * learning rate suits both parameters; each state is converted back to slope/intercept in x units.
 * Returns the path including the start.
 */
export function gradientDescent(
	xs: ArrayLike<number>,
	ys: ArrayLike<number>,
	start: Line,
	{ learningRate = 0.1, steps = 50 } = {}
): Line[] {
	const n = xs.length;
	let mx = 0;
	for (let i = 0; i < n; i++) mx += xs[i] / n;
	let vx = 0;
	for (let i = 0; i < n; i++) vx += (xs[i] - mx) ** 2 / n;
	const sx = Math.sqrt(vx);
	if (sx === 0) throw new Error('gradientDescent: all x values are equal');
	const z = Array.from(xs, (x) => (x - mx) / sx);
	// ŷ = a + b·z  ⇔  slope = b / sx, intercept = a − b·mx / sx
	let b = start.slope * sx;
	let a = start.intercept + start.slope * mx;
	const toLine = (): Line => ({ slope: b / sx, intercept: a - (b * mx) / sx });
	const path = [toLine()];
	for (let s = 0; s < steps; s++) {
		let ga = 0;
		let gb = 0;
		for (let i = 0; i < n; i++) {
			const r = ys[i] - (a + b * z[i]);
			ga += (-2 * r) / n;
			gb += (-2 * r * z[i]) / n;
		}
		a -= learningRate * ga;
		b -= learningRate * gb;
		path.push(toLine());
	}
	return path;
}

/** Linear regression in the common model shape: MSE loss, OLS fit, gradient-descent path. */
export const linearRegression = {
	loss: (line, d) => mse(line, d.x, d.y),
	fit: (d) => fitOls(d.x, d.y),
	path: (d, start, options) => gradientDescent(d.x, d.y, start, options)
} satisfies ModelSpec<Line, XY, { learningRate?: number; steps?: number }>;

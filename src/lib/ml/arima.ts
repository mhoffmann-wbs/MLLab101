import { lstsq } from './linalg.ts';
import { nelderMead } from './optimize.ts';
import { difference } from './timeseries.ts';

/**
 * ARIMA(p, d, q) with a constant, fitted by conditional sum of squares (CSS): difference y d
 * times to w, then
 *
 *   w_t = c + φ_1 w_{t−1} + … + φ_p w_{t−p} + ε_t + θ_1 ε_{t−1} + … + θ_q ε_{t−q},
 *
 * with the first p values of w taken as given and earlier errors set to 0. For q = 0 this is
 * ordinary least squares (statsmodels `AutoReg`); with MA terms it approximates the maximum
 * likelihood fit of statsmodels `ARIMA`/`SARIMAX`.
 */
export interface ArimaOrder {
	p: number;
	d: number;
	q: number;
}

export interface ArimaModel extends ArimaOrder {
	c: number;
	phi: number[];
	theta: number[];
}

/**
 * One-step residuals ε_t of the differenced series. The first `condition` values (default p)
 * are taken as given, their residuals are 0.
 */
export function arimaResiduals(m: ArimaModel, y: ArrayLike<number>, condition = m.p): number[] {
	const w = difference(y, m.d);
	const eps = new Array<number>(w.length).fill(0);
	for (let t = Math.max(condition, m.p); t < w.length; t++) {
		let pred = m.c;
		for (let i = 0; i < m.p; i++) pred += m.phi[i] * w[t - 1 - i];
		for (let j = 0; j < m.q; j++) if (t - 1 - j >= 0) pred += m.theta[j] * eps[t - 1 - j];
		eps[t] = w[t] - pred;
	}
	return eps;
}

/** Conditional sum of squares: Σ ε_t² over t ≥ condition (default p). */
export function cssObjective(m: ArimaModel, y: ArrayLike<number>, condition = m.p): number {
	return arimaResiduals(m, y, condition)
		.slice(Math.max(condition, m.p))
		.reduce((s, e) => s + e * e, 0);
}

/** Number of residuals the CSS sums over. */
export const cssCount = (n: number, { p, d }: ArimaOrder, condition = p) =>
	n - d - Math.max(p, condition);

/** Least squares AR(p) with constant on w (rows t ≥ from): [c, φ_1, …, φ_p]. */
function fitAr(w: number[], p: number, from = p): number[] {
	const rows: number[][] = [];
	const target: number[] = [];
	for (let t = Math.max(p, from); t < w.length; t++) {
		rows.push([1, ...Array.from({ length: p }, (_, i) => w[t - 1 - i])]);
		target.push(w[t]);
	}
	return lstsq(rows, target);
}

/**
 * CSS fit. `condition` (default p) sets how many initial values are taken as given; give all
 * models of a comparison the same value, so their sums of squares cover the same points.
 */
/**
 * Whether 1 + θ_1 z + … + θ_q z^q has all roots safely outside the unit circle (Schur–Cohn
 * step-down: every reflection coefficient below `margin` in absolute value).
 */
export function isInvertible(theta: number[], margin = 0.95): boolean {
	let a = theta.slice();
	for (let m = a.length; m >= 1; m--) {
		const k = a[m - 1];
		if (!(Math.abs(k) < margin)) return false;
		a = a.slice(0, m - 1).map((v, j) => (v - k * a[m - 2 - j]) / (1 - k * k));
	}
	return true;
}

export function fitArima(y: ArrayLike<number>, order: ArimaOrder, condition = order.p): ArimaModel {
	const w = difference(y, order.d);
	const [c, ...phi] = fitAr(w, order.p, condition);
	const start: ArimaModel = { ...order, c, phi, theta: new Array<number>(order.q).fill(0) };
	if (order.q === 0) return start;
	const unpack = (x: number[]): ArimaModel => ({
		...order,
		c: x[0],
		phi: x.slice(1, 1 + order.p),
		theta: x.slice(1 + order.p)
	});
	// Invertible MA terms only, with a margin: near the boundary the CSS (errors started at 0)
	// rewards a slowly dying MA transient that exact maximum likelihood does not.
	const objective = (x: number[]) => {
		const m = unpack(x);
		if (!isInvertible(m.theta)) return Infinity;
		return cssObjective(m, y, condition);
	};
	const r = nelderMead(objective, [c, ...phi, ...start.theta], { step: 0.1, maxIter: 5000 });
	return unpack(r.x);
}

/** Residual variance σ² = CSS / number of residuals. */
export function arimaSigma2(m: ArimaModel, y: ArrayLike<number>): number {
	return cssObjective(m, y) / cssCount(y.length, m);
}

/** −2 · conditional Gaussian log-likelihood, and N and the number of parameters k = p + q + 2 (c, σ²). */
function cssDeviance(m: ArimaModel, y: ArrayLike<number>, condition: number) {
	const N = cssCount(y.length, m, condition);
	return {
		dev: N * (Math.log((2 * Math.PI * cssObjective(m, y, condition)) / N) + 1),
		N,
		k: m.p + m.q + 2
	};
}

/**
 * AIC = deviance + 2k from the conditional likelihood. Only comparable between models with the
 * same d and the same `condition`.
 */
export function arimaAic(m: ArimaModel, y: ArrayLike<number>, condition = m.p): number {
	const { dev, k } = cssDeviance(m, y, condition);
	return dev + 2 * k;
}

/** BIC = deviance + k · log N; punishes extra terms harder than AIC. */
export function arimaBic(m: ArimaModel, y: ArrayLike<number>, condition = m.p): number {
	const { dev, k, N } = cssDeviance(m, y, condition);
	return dev + k * Math.log(N);
}

/** Forecast h steps: future errors are 0, then the differencing is undone d times. */
export function arimaForecast(m: ArimaModel, y: ArrayLike<number>, h: number): number[] {
	const w = difference(y, m.d);
	const eps = arimaResiduals(m, y);
	const wExt = w.slice();
	const eExt = eps.slice();
	for (let k = 0; k < h; k++) {
		const t = wExt.length;
		let pred = m.c;
		for (let i = 0; i < m.p; i++) pred += m.phi[i] * wExt[t - 1 - i];
		for (let j = 0; j < m.q; j++) pred += m.theta[j] * (eExt[t - 1 - j] ?? 0);
		wExt.push(pred);
		eExt.push(0);
	}
	let future = wExt.slice(w.length);
	// Undo each difference: the last value of the series one level up anchors the cumulative sum.
	for (let level = m.d - 1; level >= 0; level--) {
		const base = difference(y, level);
		let prev = base[base.length - 1];
		future = future.map((v) => (prev += v));
	}
	return future;
}

/**
 * All models with p ≤ pMax, q ≤ qMax for the given d, each conditioned on the first pMax values
 * so their scores are comparable, sorted by the chosen criterion (best first).
 */
export function arimaSearch(
	y: ArrayLike<number>,
	d: number,
	{
		pMax = 3,
		qMax = 2,
		criterion = 'aic'
	}: { pMax?: number; qMax?: number; criterion?: 'aic' | 'bic' } = {}
) {
	const out: { model: ArimaModel; aic: number; bic: number }[] = [];
	for (let p = 0; p <= pMax; p++)
		for (let q = 0; q <= qMax; q++) {
			const model = fitArima(y, { p, d, q }, pMax);
			out.push({ model, aic: arimaAic(model, y, pMax), bic: arimaBic(model, y, pMax) });
		}
	return out.sort((a, b) => a[criterion] - b[criterion]);
}

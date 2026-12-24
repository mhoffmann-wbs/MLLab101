import { dot, lstsq, type Matrix } from './linalg.ts';
import { fitLinear } from './linear.ts';

/**
 * An additive model of a daily series in the style of Prophet:
 *
 *   y(d) = trend(d) + yearly(d) + weekly(d) + holidays(d)
 *
 * - trend: piecewise linear, k + slope·t + Σ δ_j · max(0, t − c_j), with t in years since the
 *   start (t = d / 365.25 for day index d) and changepoints c_j given as day indices;
 * - yearly / weekly: Fourier series Σ a_k sin(2πk d / P) + b_k cos(2πk d / P), P = 365.25 or 7;
 * - holidays: one additive bump per holiday (a fixed month/day, every year).
 *
 * Prophet fits the same model with priors (a Bayesian MAP fit); here the algorithm is plain
 * least squares on these columns.
 */
export interface AdditiveSpec {
	/** Date of day 0, the first observation (YYYY-MM-DD). */
	start: string;
	changepoints: number[];
	yearlyOrder: number;
	weeklyOrder: number;
	holidays: { month: number; day: number }[];
}

export interface AdditiveParams {
	intercept: number;
	/** Trend slope per year before the first changepoint. */
	slope: number;
	/** Change of slope per year at each changepoint. */
	deltas: number[];
	/** [a_k (sin), b_k (cos)] for k = 1…order. */
	yearly: [number, number][];
	weekly: [number, number][];
	/** Effect of each holiday. */
	holidays: number[];
}

export const YEAR = 365.25;

const dateOf = (start: string, d: number) =>
	new Date(Date.parse(`${start}T00:00:00Z`) + d * 86_400_000);

export function isHoliday(spec: AdditiveSpec, d: number, h: { month: number; day: number }) {
	const date = dateOf(spec.start, d);
	return date.getUTCMonth() + 1 === h.month && date.getUTCDate() === h.day;
}

function fourier(d: number, period: number, order: number): number[] {
	const out: number[] = [];
	for (let k = 1; k <= order; k++) {
		const a = (2 * Math.PI * k * d) / period;
		out.push(Math.sin(a), Math.cos(a));
	}
	return out;
}

/** Feature row for day d: [t, hinges…, yearly sin/cos…, weekly sin/cos…, holiday flags…]. */
export function additiveRow(spec: AdditiveSpec, d: number): number[] {
	return [
		d / YEAR,
		...spec.changepoints.map((c) => Math.max(0, d - c) / YEAR),
		...fourier(d, YEAR, spec.yearlyOrder),
		...fourier(d, 7, spec.weeklyOrder),
		...spec.holidays.map((h) => (isHoliday(spec, d, h) ? 1 : 0))
	];
}

export function additiveDesign(spec: AdditiveSpec, days: number): Matrix {
	return Array.from({ length: days }, (_, d) => additiveRow(spec, d));
}

const fourierValue = (coef: [number, number][], d: number, period: number) =>
	coef.reduce((s, [a, b], i) => {
		const ang = (2 * Math.PI * (i + 1) * d) / period;
		return s + a * Math.sin(ang) + b * Math.cos(ang);
	}, 0);

/** The four parts of the model at day d (they add up to the prediction). */
export function additiveComponents(spec: AdditiveSpec, p: AdditiveParams, d: number) {
	const t = d / YEAR;
	let trend = p.intercept + p.slope * t;
	spec.changepoints.forEach((c, j) => (trend += (p.deltas[j] ?? 0) * (Math.max(0, d - c) / YEAR)));
	return {
		trend,
		yearly: fourierValue(p.yearly, d, YEAR),
		weekly: fourierValue(p.weekly, d, 7),
		holidays: spec.holidays.reduce(
			(s, h, j) => s + (isHoliday(spec, d, h) ? (p.holidays[j] ?? 0) : 0),
			0
		)
	};
}

export function additivePredict(spec: AdditiveSpec, p: AdditiveParams, d: number): number {
	const c = additiveComponents(spec, p, d);
	return c.trend + c.yearly + c.weekly + c.holidays;
}

/** Splits a coefficient vector in `additiveRow` order into named parameters. */
export function unpackAdditive(spec: AdditiveSpec, intercept: number, w: number[]): AdditiveParams {
	let i = 0;
	const take = (n: number) => w.slice(i, (i += n));
	const pairs = (n: number) => {
		const flat = take(2 * n);
		return Array.from({ length: n }, (_, k) => [flat[2 * k], flat[2 * k + 1]] as [number, number]);
	};
	const [slope] = take(1);
	return {
		intercept,
		slope,
		deltas: take(spec.changepoints.length),
		yearly: pairs(spec.yearlyOrder),
		weekly: pairs(spec.weeklyOrder),
		holidays: take(spec.holidays.length)
	};
}

/** Least squares fit of all parts at once on days 0…y.length − 1. */
export function fitAdditive(spec: AdditiveSpec, y: ArrayLike<number>): AdditiveParams {
	const m = fitLinear(additiveDesign(spec, y.length), y);
	return unpackAdditive(spec, m.intercept, m.weights);
}

/** Amplitude and phase of a Fourier pair: a sin x + b cos x = A sin(x + φ). */
export const toAmplitude = ([a, b]: [number, number]) => ({
	amplitude: Math.hypot(a, b),
	phase: Math.atan2(b, a)
});
export const fromAmplitude = (amplitude: number, phase: number): [number, number] => [
	amplitude * Math.cos(phase),
	amplitude * Math.sin(phase)
];

export function additiveMse(spec: AdditiveSpec, p: AdditiveParams, y: ArrayLike<number>): number {
	let s = 0;
	for (let d = 0; d < y.length; d++) s += (y[d] - additivePredict(spec, p, d)) ** 2;
	return s / y.length;
}

/**
 * Trend parameters of the piecewise line through `knots` (day index and value, sorted by day,
 * at least two): the first two set intercept and slope, every inner knot is a changepoint.
 */
export function trendFromKnots(knots: { day: number; value: number }[]) {
	const slopes = knots
		.slice(1)
		.map((k, i) => ((k.value - knots[i].value) / (k.day - knots[i].day)) * YEAR);
	const slope = slopes[0];
	return {
		intercept: knots[0].value - (slope * knots[0].day) / YEAR,
		slope,
		changepoints: knots.slice(1, -1).map((k) => k.day),
		deltas: slopes.slice(1).map((s, i) => s - slopes[i])
	};
}

/**
 * Prophet's candidate changepoints: `count` days spread evenly over the first `range` share of
 * the n training days (Prophet: n_changepoints = 25, changepoint_range = 0.8).
 */
export function changepointCandidates(n: number, count = 25, range = 0.8): number[] {
	const hist = Math.floor(n * range);
	return Array.from({ length: count }, (_, j) => Math.round(((j + 1) * (hist - 1)) / count));
}

/**
 * Least squares with an L1 penalty on the slope changes only (sklearn's lasso scale):
 *
 *   SSE / (2n) + α Σ_j |δ_j|.
 *
 * Intercept, slope, seasons and holidays are not penalised. They are partialled out first
 * (Frisch–Waugh): the δ columns and y are replaced by their residuals on the unpenalised
 * columns, a plain lasso gives δ, and least squares on y − Σ δ_j·hinge_j gives the rest.
 * Returns a fit function for any α; pass the previous δ as `start` to warm-start a path.
 */
export function changepointLasso(spec: AdditiveSpec, y: ArrayLike<number>) {
	const X = additiveDesign(spec, y.length);
	const yv = Array.from(y);
	const nCp = spec.changepoints.length;
	const pen = Array.from({ length: nCp }, (_, j) => 1 + j);
	const free = X[0].map((_, j) => j).filter((j) => j < 1 || j > nCp);
	const U = X.map((r) => [1, ...free.map((j) => r[j])]);
	const project = (v: number[]) => {
		const b = lstsq(U, v);
		return v.map((x, i) => x - dot(U[i], b));
	};
	const resCols = pen.map((j) => project(X.map((r) => r[j])));
	const ry = project(yv);
	const n = yv.length;
	// Coordinate descent on the Gram matrix: with 25 columns and ~1000 rows a sweep costs 25²
	// instead of 25·n operations, and neighbouring hinges are so collinear that it needs many.
	const G = resCols.map((a) => resCols.map((b) => dot(a, b) / n));
	const c = resCols.map((a) => dot(a, ry) / n);
	const ols = lstsq(G, c);
	return (alpha: number, start?: number[]): AdditiveParams => {
		const delta = alpha > 0 ? gramLasso(G, c, alpha, start) : ols;
		const rest = yv.map((v, i) => v - pen.reduce((s, j, k) => s + X[i][j] * delta[k], 0));
		const b = lstsq(U, rest);
		const w = new Array<number>(X[0].length).fill(0);
		free.forEach((j, k) => (w[j] = b[k + 1]));
		pen.forEach((j, k) => (w[j] = delta[k]));
		return unpackAdditive(spec, b[0], w);
	};
}

/**
 * Lasso by cyclic coordinate descent on the Gram form: minimises ½ wᵀGw − cᵀw + α‖w‖₁ (with
 * G = XᵀX/n, c = Xᵀy/n this is SSE/(2n) + α‖w‖₁ up to a constant), until no weight moves more
 * than `tol`.
 */
export function gramLasso(
	G: Matrix,
	c: number[],
	alpha: number,
	start?: number[],
	{ tol = 1e-10, maxIter = 200_000 } = {}
): number[] {
	const p = c.length;
	const w = start ? start.slice() : new Array<number>(p).fill(0);
	const g = G.map((row) => dot(row, w));
	for (let it = 0; it < maxIter; it++) {
		let maxDelta = 0;
		for (let j = 0; j < p; j++) {
			const gjj = G[j][j];
			if (gjj === 0) continue;
			const rho = c[j] - g[j] + gjj * w[j];
			const next = (Math.sign(rho) * Math.max(Math.abs(rho) - alpha, 0)) / gjj;
			const d = next - w[j];
			if (d !== 0) {
				for (let k = 0; k < p; k++) g[k] += G[k][j] * d;
				w[j] = next;
				maxDelta = Math.max(maxDelta, Math.abs(d));
			}
		}
		if (maxDelta <= tol) break;
	}
	return w;
}

/**
 * Prophet's changepoint prior scale τ as a lasso α. Prophet scales y by its maximum and time to
 * [0, 1] over the history and puts a Laplace(0, τ) prior on the scaled slope changes; its MAP fit
 * then minimises SSE/(2σ²) + Σ|δ|·T/(yMax·τ) in our units (δ per year, T = n − 1 days in years).
 * Multiplied by σ²/n this is the lasso objective with α = σ²·T / (n·yMax·τ).
 */
export const priorScaleToAlpha = (
	tau: number,
	{ sigma2, n, yMax }: { sigma2: number; n: number; yMax: number }
) => (sigma2 * ((n - 1) / YEAR)) / (n * yMax * tau);

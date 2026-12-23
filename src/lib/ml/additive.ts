import type { Matrix } from './linalg.ts';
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

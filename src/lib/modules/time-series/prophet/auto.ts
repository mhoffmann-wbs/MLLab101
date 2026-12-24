import {
	additiveComponents,
	additiveMse,
	additivePredict,
	changepointCandidates,
	changepointLasso,
	fitAdditive,
	priorScaleToAlpha,
	type AdditiveParams,
	type AdditiveSpec
} from '#lib/ml/additive.ts';
import { zooTrueTrend, zooVisitors } from '#lib/data/series.ts';
import { DEFAULT_HOLIDAYS } from '#lib/data/synthetic.ts';

/**
 * The "Automatic changepoints" example: Prophet's 25 candidate changepoints on the zoo series,
 * slope changes shrunk by an L1 penalty set through the prior scale τ. The last 90 days are held
 * out, as a forecast check.
 */
export const START = '2023-01-01';
export const ys = zooVisitors.map((p) => p.y);
export const TEST = 90;
export const TRAIN_N = ys.length - TEST;
export const train = ys.slice(0, TRAIN_N);
export const CANDIDATES = changepointCandidates(TRAIN_N);
export const HOLS = DEFAULT_HOLIDAYS.map(({ month, day }) => ({ month, day }));
export const SPEC: AdditiveSpec = {
	start: START,
	changepoints: CANDIDATES,
	yearlyOrder: 3,
	weeklyOrder: 3,
	holidays: HOLS
};
/** Prophet's default changepoint prior scale. */
export const PROPHET_DEFAULT = 0.05;
export const TAU_MIN = 0.001;
export const TAU_MAX = 0.5;

/** σ² for the τ → α conversion: residual variance of the unpenalised fit. */
export const SIGMA2 = additiveMse(SPEC, fitAdditive(SPEC, train), train);
export const Y_MAX = Math.max(...train);
export const alphaOf = (tau: number) =>
	priorScaleToAlpha(tau, { sigma2: SIGMA2, n: TRAIN_N, yMax: Y_MAX });

const lasso = changepointLasso(SPEC, train);
export const fitTau = (tau: number, start?: number[]): AdditiveParams => lasso(alphaOf(tau), start);

export const trendAt = (p: AdditiveParams, d: number) => additiveComponents(SPEC, p, d).trend;

/**
 * RMSE between the fitted and the true trend over the training days, after removing the mean gap:
 * the fitted weekly wave averages to zero, so the weekend bonus (on average +4) sits in the trend.
 */
export function trendError(p: AdditiveParams): number {
	const gaps = train.map((_, d) => trendAt(p, d) - zooTrueTrend(d));
	const mu = gaps.reduce((s, v) => s + v, 0) / gaps.length;
	return Math.sqrt(gaps.reduce((s, v) => s + (v - mu) ** 2, 0) / gaps.length);
}

/** MSE of the forecast on the 90 held-out days. */
export function testMse(p: AdditiveParams): number {
	let s = 0;
	for (let d = TRAIN_N; d < ys.length; d++) s += (ys[d] - additivePredict(SPEC, p, d)) ** 2;
	return s / TEST;
}

export const active = (p: AdditiveParams, eps = 1e-6) =>
	p.deltas.flatMap((v, j) => (Math.abs(v) > eps ? [{ day: CANDIDATES[j], delta: v }] : []));

/**
 * τ on a log grid that contains Prophet's default: τ_k = 0.05 · 10^(k/20), k = −34 … 20, which
 * spans 0.001 … 0.5, the range Prophet's documentation suggests.
 */
export const K_MIN = -34;
export const K_MAX = 20;
export const tauOf = (k: number) => PROPHET_DEFAULT * 10 ** (k / 20);

export interface GridRow {
	k: number;
	tau: number;
	params: AdditiveParams;
	trendError: number;
	testMse: number;
	active: number;
}
const rows = new Map<number, GridRow>();
/** The fit at grid point k, warm-started from the neighbour with a looser τ if it is known. */
export function gridRow(k: number): GridRow {
	let r = rows.get(k);
	if (!r) {
		const tau = tauOf(k);
		const params = fitTau(tau, rows.get(k + 1)?.params.deltas);
		r = {
			k,
			tau,
			params,
			trendError: trendError(params),
			testMse: testMse(params),
			active: active(params).length
		};
		rows.set(k, r);
	}
	return r;
}
/** Every grid point, from loose (k = 20) to tight (k = −34). */
export const allKs = Array.from({ length: K_MAX - K_MIN + 1 }, (_, i) => K_MAX - i);
/** The algorithm's sweep: every second grid point, loose to tight. */
export const sweepKs = allKs.filter((k) => k % 2 === 0);

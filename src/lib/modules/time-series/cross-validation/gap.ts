/**
 * Second example of the time-series cross-validation module: forecasting next week's total from
 * daily farm-shop sales. Every row (one per day) has the target "boxes sold in the next 7 days",
 * so neighbouring rows share 6 target days. Without a gap the last training rows already contain
 * days after the first test forecast; a gap of 6 rows removes them.
 */
import { farmShopBoxes } from '#lib/data/series.ts';
import { fitLinear, predictRow } from '#lib/ml/linear.ts';
import { forwardTotalRows, mae, timeSeriesSplit, type FitPredict } from '#lib/ml/timeseries.ts';

/** Days per target total, and per test window (one week of forecast origins per fold). */
export const HORIZON = 7;
export const TEST_SIZE = 7;
/** The recent average forecasts the mean of the last RECENT_M training targets. */
export const RECENT_M = 5;
/** The gap that matches real use: a target is complete HORIZON days after its origin. */
export const HONEST_GAP = HORIZON - 1;
export const MAX_GAP = 10;

export const rows = forwardTotalRows(farmShopBoxes, HORIZON, 2);
export const N_ROWS = rows.y.length;

export type ModelId = 'recent' | 'linear';
export const MODEL_IDS: ModelId[] = ['recent', 'linear'];

export const MODELS: Record<ModelId, FitPredict> = {
	recent: (_X, y, Xt) => {
		const last = y.slice(-RECENT_M);
		const m = last.reduce((a, b) => a + b, 0) / last.length;
		return Xt.map(() => m);
	},
	linear: (X, y, Xt) => {
		const fit = fitLinear(X, y);
		return Xt.map((r) => predictRow(fit, r));
	}
};

/** Row indices: training [trainStart, trainEnd), test [testStart, testEnd). */
export interface Span {
	trainStart: number;
	trainEnd: number;
	testStart: number;
	testEnd: number;
}
export interface Scored extends Span {
	pred: Record<ModelId, number[]>;
	mae: Record<ModelId, number>;
}

const take = <T>(a: T[], from: number, to: number) => a.slice(from, to);

/** Fits both models on the training rows of `s` and scores them on its test rows. */
export function scoreSplit(s: Span): Scored {
	const Xtr = take(rows.X, s.trainStart, s.trainEnd);
	const ytr = take(rows.y, s.trainStart, s.trainEnd);
	const Xte = take(rows.X, s.testStart, s.testEnd);
	const yte = take(rows.y, s.testStart, s.testEnd);
	const pred = {} as Record<ModelId, number[]>;
	const err = {} as Record<ModelId, number>;
	for (const id of MODEL_IDS) {
		pred[id] = MODELS[id](Xtr, ytr, Xte);
		err[id] = mae(yte, pred[id]);
	}
	return { ...s, pred, mae: err };
}

/**
 * Real use: every week the shop refits on all rows whose 7-day total is already complete and
 * forecasts the coming week's rows. For the week starting at row c that is rows before c − 6.
 * The test rows of `s` are cut into such weeks; returns the predictions and the MAE over them.
 */
export function realUse(s: Span): Scored {
	const pred: Record<ModelId, number[]> = { recent: [], linear: [] };
	for (let c = s.testStart; c < s.testEnd; c += TEST_SIZE) {
		const week = scoreSplit({
			trainStart: s.trainStart,
			trainEnd: c - HONEST_GAP,
			testStart: c,
			testEnd: Math.min(c + TEST_SIZE, s.testEnd)
		});
		for (const id of MODEL_IDS) pred[id].push(...week.pred[id]);
	}
	const yte = take(rows.y, s.testStart, s.testEnd);
	return {
		...s,
		pred,
		mae: { recent: mae(yte, pred.recent), linear: mae(yte, pred.linear) }
	};
}

/** The folds of `TimeSeriesSplit(n_splits=k, test_size=7, gap)` on the rows, scored. */
export function cvFolds(k: number, gap: number): Scored[] {
	return timeSeriesSplit(N_ROWS, k, { testSize: TEST_SIZE, gap }).map((f) =>
		scoreSplit({
			trainStart: f.train[0],
			trainEnd: f.train[f.train.length - 1] + 1,
			testStart: f.test[0],
			testEnd: f.test[f.test.length - 1] + 1
		})
	);
}

const meanOf = (v: number[]) => v.reduce((a, b) => a + b, 0) / v.length;

export interface CurvePoint {
	gap: number;
	recent: number;
	linear: number;
}

/** Cross-validation mean MAE of both models for every gap from 0 to MAX_GAP. */
export function gapCurve(k: number): CurvePoint[] {
	return Array.from({ length: MAX_GAP + 1 }, (_, gap) => {
		const folds = cvFolds(k, gap);
		return {
			gap,
			recent: meanOf(folds.map((f) => f.mae.recent)),
			linear: meanOf(folds.map((f) => f.mae.linear))
		};
	});
}

/** First day of the series is day 0; a row's origin is the last day it knows. */
export const originOf = (row: number) => rows.origins[row];

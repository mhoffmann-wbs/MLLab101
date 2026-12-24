import type { Matrix } from './linalg.ts';

/**
 * Turning a series into a table for an ordinary regression model: to predict y_t, use lags
 * (y_{t−k}), rolling means of past values and calendar features of day t. A *leaky* rolling
 * mean also includes y_t itself, which is unknown when you forecast: it scores well on data you
 * already have and cannot be used for a real forecast.
 */
export interface FeatureSpec {
	lags: number[];
	/** Window lengths of rolling means over y_{t−w} … y_{t−1}. */
	rolling: number[];
	/** Window lengths of rolling means over y_{t−w+1} … y_t (includes today: leakage). */
	leakyRolling?: number[];
	/** Day of week, Monday = 0 … Sunday = 6 (pandas `day_of_week`). */
	dayOfWeek?: boolean;
	/** One 0/1 column for Saturday and Sunday. */
	weekend?: boolean;
	/** Month 1–12. */
	month?: boolean;
}

export function featureNames(spec: FeatureSpec): string[] {
	return [
		...spec.lags.map((k) => `lag${k}`),
		...spec.rolling.map((w) => `roll${w}`),
		...(spec.leakyRolling ?? []).map((w) => `roll${w}Leaky`),
		...(spec.dayOfWeek ? ['dayOfWeek'] : []),
		...(spec.weekend ? ['weekend'] : []),
		...(spec.month ? ['month'] : [])
	];
}

const dateOf = (start: string, t: number) =>
	new Date(Date.parse(`${start}T00:00:00Z`) + t * 86_400_000);

/**
 * The features for predicting position t from `values` (values[t] is read only by leaky
 * features). null if a lag or window reaches before the start. The calendar columns describe
 * day `calendarT` (default t); the direct forecast sets it to the target day further ahead.
 */
export function featureRow(
	values: ArrayLike<number>,
	t: number,
	start: string,
	spec: FeatureSpec,
	calendarT = t
): number[] | null {
	const need = Math.max(
		0,
		...spec.lags,
		...spec.rolling,
		...(spec.leakyRolling ?? []).map((w) => w - 1)
	);
	if (t - need < 0) return null;
	const avg = (from: number, to: number) => {
		let s = 0;
		for (let i = from; i <= to; i++) s += values[i];
		return s / (to - from + 1);
	};
	const date = dateOf(start, calendarT);
	const dow = (date.getUTCDay() + 6) % 7;
	return [
		...spec.lags.map((k) => values[t - k]),
		...spec.rolling.map((w) => avg(t - w, t - 1)),
		...(spec.leakyRolling ?? []).map((w) => avg(t - w + 1, t)),
		...(spec.dayOfWeek ? [dow] : []),
		...(spec.weekend ? [dow >= 5 ? 1 : 0] : []),
		...(spec.month ? [date.getUTCMonth() + 1] : [])
	];
}

/** The training table: one row per t from `from` (default 0) where every feature exists. */
export function buildFeatures(
	y: ArrayLike<number>,
	start: string,
	spec: FeatureSpec,
	from = 0,
	to = y.length
) {
	const X: Matrix = [];
	const target: number[] = [];
	const index: number[] = [];
	for (let t = from; t < to; t++) {
		const row = featureRow(y, t, start, spec);
		if (!row) continue;
		X.push(row);
		target.push(y[t]);
		index.push(t);
	}
	return { X, y: target, index };
}

/**
 * Forecasts `steps` days after `history`, one at a time: each prediction is appended and used
 * as a lag for the next one. Leaky features are impossible here and throw.
 */
export function recursiveForecast(
	history: ArrayLike<number>,
	start: string,
	steps: number,
	spec: FeatureSpec,
	predict: (row: number[]) => number
): number[] {
	if (spec.leakyRolling?.length)
		throw new Error('recursiveForecast: leaky features need the value being forecast');
	const values = Array.from(history);
	const out: number[] = [];
	for (let k = 0; k < steps; k++) {
		const row = featureRow(values, values.length, start, spec);
		if (!row) throw new Error('recursiveForecast: history too short for the features');
		const yhat = predict(row);
		out.push(yhat);
		values.push(yhat);
	}
	return out;
}

/**
 * Training table of the direct model for horizon h (h = 1 is the ordinary one-step table): the
 * target is y_t, the lags and rolling means are those known at the origin t − h + 1 (so lag k
 * reads y_{t−h+1−k}), the calendar columns describe the target day t.
 */
export function buildDirectFeatures(
	y: ArrayLike<number>,
	start: string,
	spec: FeatureSpec,
	h: number,
	from = 0,
	to = y.length
) {
	if (spec.leakyRolling?.length)
		throw new Error('buildDirectFeatures: leaky features need the value being forecast');
	const X: Matrix = [];
	const target: number[] = [];
	const index: number[] = [];
	for (let t = Math.max(from, h - 1); t < to; t++) {
		const row = featureRow(y, t - h + 1, start, spec, t);
		if (!row) continue;
		X.push(row);
		target.push(y[t]);
		index.push(t);
	}
	return { X, y: target, index };
}

/**
 * Direct multi-step forecast: one model per horizon, `predictors[h − 1]` for the day h steps
 * after `history`. Every model reads only the known history, never another model's prediction.
 */
export function directForecast(
	history: ArrayLike<number>,
	start: string,
	spec: FeatureSpec,
	predictors: ((row: number[]) => number)[]
): number[] {
	const origin = history.length;
	return predictors.map((predict, i) => {
		const row = featureRow(history, origin, start, spec, origin + i);
		if (!row) throw new Error('directForecast: history too short for the features');
		return predict(row);
	});
}

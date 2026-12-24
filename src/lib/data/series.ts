import { createRng } from '#lib/ml/rng.ts';
import { DEFAULT_HOLIDAYS, seasonalSeries, type SeriesPoint } from './synthetic.ts';

/** Datasets for the time-series chapter. Each one is built from known parts, so you can compare with the truth. */

const round = (v: number, digits = 1) => Number(v.toFixed(digits));

export interface MonthPoint {
	/** First day of the month, YYYY-MM-01. */
	month: string;
	y: number;
}

/** True parts of `bikeRentals` (thousands of rentals per month), by month index t = 0, 1, … */
export const BIKE_LEVEL = 42;
export const BIKE_TREND = 0.35;
/** Seasonal effect by calendar month (Jan … Dec); sums to 0. Peak in July. */
export const BIKE_SEASON = [-17, -15, -8, 1, 9, 14, 17, 15, 8, -1, -9, -14];
export const BIKE_NOISE_SD = 2.5;
export const bikeTrend = (t: number) => BIKE_LEVEL + BIKE_TREND * t;

/**
 * Monthly bike rentals in a city (thousands), January 2017 to December 2024 (96 months):
 * a rising trend, a yearly season with the peak in summer, and noise. Rounded to 0.1.
 */
export const bikeRentals: MonthPoint[] = (() => {
	const rng = createRng(91);
	return Array.from({ length: 96 }, (_, t) => {
		const year = 2017 + Math.floor(t / 12);
		const m = t % 12;
		return {
			month: `${year}-${String(m + 1).padStart(2, '0')}-01`,
			y: round(bikeTrend(t) + BIKE_SEASON[m] + rng.normal(0, BIKE_NOISE_SD))
		};
	});
})();

/**
 * True parts of `bikeRentalsGrowing`: the scheme expands into new districts, so the level rises
 * steeply and the summer peak grows with it (a multiplicative season).
 */
export const GROWING_LEVEL = 15;
export const GROWING_TREND = 0.6;
/** Seasonal effect by calendar month in % of the trend (Jan … Dec); sums to 0. */
export const GROWING_SEASON = [-42, -37, -20, 2, 22, 35, 42, 37, 20, -2, -22, -35];
export const GROWING_NOISE_SD = 2.5;
export const growingTrend = (t: number) => GROWING_LEVEL + GROWING_TREND * t;

/**
 * Monthly bike rentals of a growing scheme (thousands), January 2017 to December 2024 (96 months):
 * trend · (1 + season) + noise, so the swing grows with the level. Rounded to 0.1.
 */
export const bikeRentalsGrowing: MonthPoint[] = (() => {
	const rng = createRng(97);
	return Array.from({ length: 96 }, (_, t) => {
		const year = 2017 + Math.floor(t / 12);
		const m = t % 12;
		return {
			month: `${year}-${String(m + 1).padStart(2, '0')}-01`,
			y: round(growingTrend(t) * (1 + GROWING_SEASON[m] / 100) + rng.normal(0, GROWING_NOISE_SD))
		};
	});
})();

/** The last 12 months are the test window of the forecasting modules. */
export const BIKE_TEST_MONTHS = 12;

/**
 * Daily water level of a lake (cm above a gauge mark), 180 days. The level itself wanders like a
 * random walk; its daily *changes* follow an AR(2) process,
 * Δ_t = 0.04 + 0.5 Δ_{t−1} + 0.3 Δ_{t−2} + ε_t, ε ~ N(0, 1), i.e. ARIMA(2, 1, 0) with drift.
 */
export const lakeLevel: number[] = (() => {
	const rng = createRng(93);
	const n = 180;
	const burn = 50;
	const d = [0, 0];
	for (let t = 2; t < n + burn; t++)
		d.push(0.04 + 0.5 * d[t - 1] + 0.3 * d[t - 2] + rng.normal(0, 1));
	let level = 250;
	return d.slice(burn).map((v) => round((level += v), 1));
})();

/** True ARIMA(2, 1, 0) parameters behind `lakeLevel`. */
export const LAKE_TRUTH = { c: 0.04, phi: [0.5, 0.3], sigma: 1 };

/** Changepoints of the zoo series: day index and change of the trend per day. */
export const ZOO_CHANGEPOINTS = [
	{ day: 400, delta: 0.06 },
	{ day: 800, delta: -0.08 }
];

/**
 * Daily visitors of a zoo (hundreds), 2023-01-01 to 2025-12-31 (1096 days): a trend that bends
 * at two changepoints (a new enclosure opens, then a nearby attraction competes), a yearly
 * season with the peak in July, more visitors at weekends, and quiet holidays.
 */
export const zooVisitors: SeriesPoint[] = seasonalSeries(95, {
	start: '2023-01-01',
	days: 1096,
	level: 60,
	trend: 0.02,
	yearly: 18,
	weekend: 14,
	holidays: DEFAULT_HOLIDAYS,
	noise: 4,
	changepoints: ZOO_CHANGEPOINTS
});

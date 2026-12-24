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

/** Weekday effect of `bakeryLoaves` in loaves (Monday … Sunday); sums to 0. Saturday is market day. */
export const BAKERY_WEEKDAY = [-28, -24, -14, -8, 14, 52, 8];
/** Day-to-day step sd of the wandering level, and the sd of the daily noise around it. */
export const BAKERY_LEVEL_SD = 3;
export const BAKERY_NOISE_SD = 2;
/** First day of `bakeryLoaves`, a Monday. */
export const BAKERY_START = '2024-09-02';
/** The last 14 days (two full weeks) are the test window. */
export const BAKERY_TEST_DAYS = 14;

/**
 * Loaves sold per day by a bakery, Monday 2 September to Sunday 24 November 2024 (84 days):
 * a level that wanders like a random walk (it starts at 180), a fixed weekday pattern, and a little
 * noise. Because the level wanders, last week says more about next week than any older week. Whole loaves.
 */
export const bakeryLoaves: number[] = (() => {
	const rng = createRng(108);
	let level = 180;
	return Array.from({ length: 84 }, (_, t) => {
		level += rng.normal(0, BAKERY_LEVEL_SD);
		return Math.round(level + BAKERY_WEEKDAY[t % 7] + rng.normal(0, BAKERY_NOISE_SD));
	});
})();

/** First day of `farmShopBoxes`, a Monday. */
export const FARM_START = '2024-01-01';

/**
 * Vegetable boxes sold per day by a farm shop, Monday 1 January to Sunday 29 December 2024 (364
 * days). Built like `bakeryLoaves`: a level that wanders like a random walk (step sd 3, it starts
 * at 180), the same weekday pattern with Saturday as market day, and noise sd 2. Whole boxes.
 * The time-series cross-validation module forecasts the total of the next 7 days from it.
 */
export const farmShopBoxes: number[] = (() => {
	const rng = createRng(99);
	let level = 180;
	return Array.from({ length: 364 }, (_, t) => {
		level += rng.normal(0, BAKERY_LEVEL_SD);
		return Math.round(level + BAKERY_WEEKDAY[t % 7] + rng.normal(0, BAKERY_NOISE_SD));
	});
})();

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

/** True ARIMA(0, 0, 1) parameters behind `parcelShipments`. */
export const PARCEL_TRUTH = { c: 500, theta: [-0.6], sigma: 30 };

/**
 * Parcels a depot ships per day, 180 days. The number does not wander: it scatters around 500, but
 * a surprise carries over for one day. When trucks are late, 60 % of the parcels left behind go out
 * the next day; on a day with extra early pick-ups, 60 % of them are missing the next day. So
 * y_t = 500 + ε_t − 0.6 ε_{t−1}, ε ~ N(0, 30²), an MA(1) process, i.e. ARIMA(0, 0, 1). Whole parcels.
 */
export const parcelShipments: number[] = (() => {
	const rng = createRng(160);
	let prev = rng.normal(0, PARCEL_TRUTH.sigma);
	return Array.from({ length: 180 }, () => {
		const e = rng.normal(0, PARCEL_TRUTH.sigma);
		const v = Math.round(PARCEL_TRUTH.c + e + PARCEL_TRUTH.theta[0] * prev);
		prev = e;
		return v;
	});
})();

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
export const ZOO_LEVEL = 60;
export const ZOO_TREND = 0.02;
export const zooVisitors: SeriesPoint[] = seasonalSeries(95, {
	start: '2023-01-01',
	days: 1096,
	level: ZOO_LEVEL,
	trend: ZOO_TREND,
	yearly: 18,
	weekend: 14,
	holidays: DEFAULT_HOLIDAYS,
	noise: 4,
	changepoints: ZOO_CHANGEPOINTS
});

/** The true trend of `zooVisitors` at day d (hundreds), without season, weekends and holidays. */
export const zooTrueTrend = (d: number) =>
	ZOO_LEVEL +
	ZOO_TREND * d +
	ZOO_CHANGEPOINTS.reduce((s, c) => s + c.delta * Math.max(0, d - c.day), 0);

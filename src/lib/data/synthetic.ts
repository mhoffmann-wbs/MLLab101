import { createRng, type Rng } from '#lib/ml/rng.ts';
import type { LabeledPoint } from '#lib/ml/types.ts';

const round = (v: number, digits = 2) => Number(v.toFixed(digits));

/**
 * Gaussian blobs: `n` points around each centre (label = index of the centre).
 * Also the clustering dataset: ignore the labels, or use them as the "true" groups.
 */
export function blobs(
	seed: number,
	{
		centers = [
			[2, 2],
			[6, 6]
		],
		n = 40,
		sd = 1
	}: { centers?: [number, number][]; n?: number; sd?: number | number[] } = {}
): LabeledPoint[] {
	const rng = createRng(seed);
	return centers.flatMap(([cx, cy], label) => {
		const s = Array.isArray(sd) ? sd[label] : sd;
		return Array.from({ length: n }, () => ({
			x1: round(rng.normal(cx, s)),
			x2: round(rng.normal(cy, s)),
			label
		}));
	});
}

/** Two interleaving half circles (label 0 = upper moon, 1 = lower moon), like sklearn's make_moons. */
export function moons(seed: number, { n = 50, noise = 0.15 } = {}): LabeledPoint[] {
	const rng = createRng(seed);
	const pts: LabeledPoint[] = [];
	for (let i = 0; i < n; i++) {
		const t = (Math.PI * i) / (n - 1);
		pts.push({
			x1: round(Math.cos(t) + rng.normal(0, noise)),
			x2: round(Math.sin(t) + rng.normal(0, noise)),
			label: 0
		});
		pts.push({
			x1: round(1 - Math.cos(t) + rng.normal(0, noise)),
			x2: round(0.5 - Math.sin(t) + rng.normal(0, noise)),
			label: 1
		});
	}
	return pts;
}

export interface Holiday {
	name: { en: string; de: string };
	/** Month 1–12 and day of month; the effect applies on that date every year. */
	month: number;
	day: number;
	effect: number;
}

export interface SeriesOptions {
	start?: string;
	days?: number;
	level?: number;
	/** Change per day. */
	trend?: number;
	/** Amplitude of the yearly sine wave (peak in mid-July). */
	yearly?: number;
	/** Extra on Saturdays and Sundays. */
	weekend?: number;
	holidays?: Holiday[];
	noise?: number;
	/** Trend changes: from day index `day` on, the trend per day changes by `delta`. */
	changepoints?: { day: number; delta: number }[];
}

export interface SeriesPoint {
	date: string;
	y: number;
}

export const DEFAULT_HOLIDAYS: Holiday[] = [
	{ name: { en: 'New Year', de: 'Neujahr' }, month: 1, day: 1, effect: -25 },
	{ name: { en: 'Christmas Eve', de: 'Heiligabend' }, month: 12, day: 24, effect: -30 }
];

/**
 * Daily series built from known parts: level + trend + yearly season + weekend effect +
 * holidays + noise. Because the parts are known, the time-series modules can compare your
 * hand-built forecast (and the fitted models) with the truth. Dates are UTC ISO dates.
 */
export function seasonalSeries(
	seed: number,
	{
		start = '2023-01-01',
		days = 3 * 365,
		level = 100,
		trend = 0.03,
		yearly = 20,
		weekend = 12,
		holidays = DEFAULT_HOLIDAYS,
		noise = 5,
		changepoints = []
	}: SeriesOptions = {}
): SeriesPoint[] {
	const rng = createRng(seed);
	const t0 = Date.parse(`${start}T00:00:00Z`);
	return Array.from({ length: days }, (_, i) => {
		const d = new Date(t0 + i * 86_400_000);
		const dayOfYear = (d.getTime() - Date.UTC(d.getUTCFullYear(), 0, 1)) / 86_400_000;
		const dow = d.getUTCDay();
		let y = level + trend * i;
		for (const c of changepoints) y += c.delta * Math.max(0, i - c.day);
		y += yearly * Math.sin((2 * Math.PI * (dayOfYear - 105)) / 365.25); // peak ≈ mid-July
		if (dow === 0 || dow === 6) y += weekend;
		for (const h of holidays)
			if (d.getUTCMonth() + 1 === h.month && d.getUTCDate() === h.day) y += h.effect;
		y += rng.normal(0, noise);
		return { date: d.toISOString().slice(0, 10), y: round(y, 1) };
	});
}

export interface FuelPoint {
	/** km/h, whole numbers. */
	speed: number;
	/** litres per 100 km, two decimals. */
	consumption: number;
	set: 'train' | 'test';
}

export const SPEED_DOMAIN: [number, number] = [30, 130];
export const CONSUMPTION_DOMAIN: [number, number] = [3, 10];
/** Polynomial modules work on u = (speed − 80) / 50, which maps the speed range to [−1, 1]. */
export const speedToU = (speed: number) => (speed - 80) / 50;

/** The true consumption curve (litres per 100 km) behind the fuel datasets. */
export const fuelTruth = (speed: number) => 4.2 + 0.0009 * (speed - 65) ** 2;
/** Standard deviation of the noise around `fuelTruth`. */
export const FUEL_NOISE_SD = 0.35;

function fuelPoint(rng: Rng) {
	const speed = Math.round(SPEED_DOMAIN[0] + rng.next() * (SPEED_DOMAIN[1] - SPEED_DOMAIN[0]));
	const consumption = round(fuelTruth(speed) + rng.normal(0, FUEL_NOISE_SD));
	return { speed, consumption };
}

/** A fresh training sample of n cars from the same curve (one seed per resample). */
export function fuelSample(seed: number, n = 15): { speed: number; consumption: number }[] {
	const rng = createRng(seed);
	return Array.from({ length: n }, () => fuelPoint(rng));
}

/**
 * A car's fuel consumption against speed: high in slow traffic, lowest around 65 km/h, rising
 * again with air drag. True curve 4.2 + 0.0009 · (speed − 65)², noise sd 0.35.
 * Half the points (every other one after a seeded shuffle) are the test set.
 */
export function fuelConsumption(seed = 5, n = 30): FuelPoint[] {
	const rng = createRng(seed);
	const pts = Array.from({ length: n }, () => fuelPoint(rng));
	const order = Array.from({ length: n }, (_, i) => i);
	for (let i = n - 1; i > 0; i--) {
		const j = Math.floor(rng.next() * (i + 1));
		[order[i], order[j]] = [order[j], order[i]];
	}
	const isTest = new Set(order.filter((_, k) => k % 2 === 1));
	return pts.map((p, i) => ({ ...p, set: isTest.has(i) ? 'test' : 'train' }));
}

export const CHARGE_TIME_DOMAIN: [number, number] = [0, 120];
export const CHARGE_DOMAIN: [number, number] = [0, 110];
/** Polynomial modules work on u = (minutes − 60) / 60, which maps the time range to [−1, 1]. */
export const minutesToU = (minutes: number) => (minutes - 60) / 60;
/** The true charge curve (%) behind `phoneCharging`: fast at first, then ever slower, never falling. */
export const chargeTruth = (minutes: number) => 100 - 95 * Math.exp(-minutes / 30);
export const CHARGE_NOISE_SD = 3;

export interface ChargePoint {
	/** Minutes on the charger, whole numbers. */
	minutes: number;
	/** Battery charge in %, one decimal. */
	charge: number;
	set: 'train' | 'test';
}

/**
 * A phone's battery charge against minutes on the charger: it starts at 5 %, charges fast and then
 * slows down towards 100 % (true curve 100 − 95 · e^(−t/30), noise sd 3). A saturating curve that no
 * low-degree polynomial follows well: a parabola has to turn around. Half the points are the test set.
 */
export function phoneCharging(seed = 21, n = 30): ChargePoint[] {
	const rng = createRng(seed);
	const pts = Array.from({ length: n }, () => {
		const minutes = Math.round(CHARGE_TIME_DOMAIN[1] * rng.next());
		return { minutes, charge: round(chargeTruth(minutes) + rng.normal(0, CHARGE_NOISE_SD), 1) };
	});
	const order = Array.from({ length: n }, (_, i) => i);
	for (let i = n - 1; i > 0; i--) {
		const j = Math.floor(rng.next() * (i + 1));
		[order[i], order[j]] = [order[j], order[i]];
	}
	const isTest = new Set(order.filter((_, k) => k % 2 === 1));
	return pts.map((p, i) => ({ ...p, set: isTest.has(i) ? 'test' : 'train' }));
}

/**
 * The true charge curve (%) of a fast charger: constant current up to 80 % after 40 minutes
 * (a straight line from 5 %), then constant voltage, which closes the last 20 % ever more slowly.
 * The corner at 40 minutes is something no polynomial can follow exactly.
 */
export const fastChargeTruth = (minutes: number) =>
	minutes <= 40 ? 5 + 1.875 * minutes : 100 - 20 * Math.exp(-(minutes - 40) / 20);
export const FAST_CHARGE_NOISE_SD = 2;

/** A fresh sample of n charge readings from `fastChargeTruth` (one seed per resample). */
export function fastChargeSample(seed: number, n = 15): { minutes: number; charge: number }[] {
	const rng = createRng(seed);
	return Array.from({ length: n }, () => {
		const minutes = Math.round(CHARGE_TIME_DOMAIN[1] * rng.next());
		return {
			minutes,
			charge: round(fastChargeTruth(minutes) + rng.normal(0, FAST_CHARGE_NOISE_SD), 1)
		};
	});
}

export const HOUR_DOMAIN: [number, number] = [0, 24];
export const TEMP_DOMAIN: [number, number] = [0, 24];
/** The true temperature (°C) behind `dayTemperatures`: coldest at 3 am, warmest at 3 pm. */
export const tempTruth = (hour: number) => 12 + 7 * Math.sin((2 * Math.PI * (hour - 9)) / 24);
export const TEMP_NOISE_SD = 1.2;

export interface TempPoint {
	/** Time of day in hours, one decimal. */
	hour: number;
	/** Temperature in °C, one decimal. */
	temp: number;
}

/**
 * Temperature readings over one day (true curve 12 + 7 · sin(2π(h − 9)/24), noise sd 1.2), one at a
 * random time in each of `n` equal slots of the day, so the readings cover it without gaps. A smooth
 * 1-D curve for regression trees: every stump adds one step to the fit.
 */
export function dayTemperatures(seed = 61, n = 30): TempPoint[] {
	const rng = createRng(seed);
	const slot = HOUR_DOMAIN[1] / n;
	return Array.from({ length: n }, (_, i) => {
		const hour = round(slot * (i + 0.1 + 0.8 * rng.next()), 1);
		return { hour, temp: round(tempTruth(hour) + rng.normal(0, TEMP_NOISE_SD), 1) };
	});
}
export const tempsTrain = dayTemperatures(61, 30);
export const tempsTest = dayTemperatures(161, 40);

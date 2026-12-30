import { createRng } from '#lib/ml/rng.ts';

/** One delivery: distance in km and delivery time in minutes. */
export interface Delivery {
	distance: number;
	time: number;
}

export const DELIVERY_DISTANCE_DOMAIN: [number, number] = [0, 8.5];
export const DELIVERY_TIME_DOMAIN: [number, number] = [0, 110];
/** The first rows are the training rows, the rest the test rows. */
export const DELIVERY_TRAIN = 30;

/**
 * Seeded synthetic delivery times with a right-skewed target: time = 14 + 2.5 · distance + a
 * delay that is exponential with mean 12 min, so most deliveries take 15–45 min and a few get
 * stuck (75 and 102 min, both training rows). The long ones pull the training mean (36.8 min)
 * well above the median (31 min), and the test rows happen to have none, so the training mean
 * scores R² ≈ −0.50 on them. Distance to 0.1 km, time in whole minutes.
 */
export function deliveries(seed = 66, n = 40): Delivery[] {
	const rng = createRng(seed);
	return Array.from({ length: n }, () => {
		const distance = Number((0.5 + rng.next() * 7.5).toFixed(1));
		const time = Math.round(Math.min(120, 14 + 2.5 * distance + rng.exponential(1 / 12)));
		return { distance, time };
	});
}

import { createRng } from '#lib/ml/rng.ts';

/** One apartment: living area in m² and monthly rent in €. */
export interface Apartment {
	size: number;
	rent: number;
}

export const SIZE_DOMAIN: [number, number] = [20, 130];
export const RENT_DOMAIN: [number, number] = [0, 2000];

/**
 * Seeded synthetic rents: rent = 250 + 11 · size + noise (sd 140), rounded to whole m² and €.
 * Values are rounded so the Python snippet can list them exactly.
 */
export function apartments(seed = 7, n = 30): Apartment[] {
	const rng = createRng(seed);
	return Array.from({ length: n }, () => {
		const size = Math.round(25 + rng.next() * 100);
		const rent = Math.round(250 + 11 * size + rng.normal(0, 140));
		return { size, rent: Math.min(RENT_DOMAIN[1], Math.max(RENT_DOMAIN[0], rent)) };
	});
}

/**
 * The same apartments plus one far-off case at the edge of the size range: 128 m² for 600 €
 * (an old contract that was never raised). It sits at the largest size, so it has high leverage
 * and pulls the least-squares slope from about 12.5 down to about 10.1 €/m².
 */
export const OUTLIER: Apartment = { size: 128, rent: 600 };

export function apartmentsWithOutlier(seed = 7, n = 30): Apartment[] {
	return [...apartments(seed, n), OUTLIER];
}

/** An apartment with a second feature: distance to the city centre in km. */
export interface ApartmentWithDistance extends Apartment {
	distance: number;
}

export const DISTANCE_DOMAIN: [number, number] = [0, 16];

/**
 * Seeded synthetic rents with two features: rent = 450 + 11 · size − 40 · distance + noise (sd 120).
 * Bigger apartments tend to lie further out (distance grows with size), so a model with size alone
 * underestimates what an extra m² is worth: the distance effect hides in its slope.
 * Size in whole m², distance to 0.1 km, rent in whole €.
 */
export function apartmentsWithDistance(seed = 11, n = 40): ApartmentWithDistance[] {
	const rng = createRng(seed);
	const clamp = (v: number, [lo, hi]: [number, number]) => Math.min(hi, Math.max(lo, v));
	return Array.from({ length: n }, () => {
		const size = Math.round(25 + rng.next() * 100);
		const distance = Number(
			clamp(1 + 0.08 * (size - 25) + rng.normal(0, 2.5), [0.5, 15.5]).toFixed(1)
		);
		const rent = Math.round(450 + 11 * size - 40 * distance + rng.normal(0, 120));
		return { size, distance, rent: clamp(rent, RENT_DOMAIN) };
	});
}

/** An apartment with a third feature: the age of the building in years. */
export interface ApartmentWithAge extends ApartmentWithDistance {
	age: number;
}

export const AGE_DOMAIN: [number, number] = [0, 120];

/**
 * Seeded synthetic rents with three features: rent = 520 + 11 · size − 40 · distance − 3 · age
 * + noise (sd 110). Older buildings stand nearer the centre (age ≈ 90 − 6 · distance), so a model
 * without age blames distance less: the age penalty hides in a weaker distance weight.
 * Size in whole m², distance to 0.1 km, age in whole years, rent in whole €.
 */
export function apartmentsWithAge(seed = 13, n = 40): ApartmentWithAge[] {
	const rng = createRng(seed);
	const clamp = (v: number, [lo, hi]: [number, number]) => Math.min(hi, Math.max(lo, v));
	return Array.from({ length: n }, () => {
		const size = Math.round(25 + rng.next() * 100);
		const distance = Number(
			clamp(0.5 + rng.next() * 14 + rng.normal(0, 0.5), [0.5, 15.5]).toFixed(1)
		);
		const age = Math.round(clamp(90 - 6 * distance + rng.normal(0, 18), [1, 115]));
		const rent = Math.round(520 + 11 * size - 40 * distance - 3 * age + rng.normal(0, 110));
		return { size, distance, age, rent: clamp(rent, RENT_DOMAIN) };
	});
}

/** An apartment with five features, one of them irrelevant: rooms, floor and the house number. */
export interface ApartmentWithExtras extends ApartmentWithDistance {
	rooms: number;
	floor: number;
	house: number;
}

/**
 * Seeded synthetic rents with five features: rent = 400 + 10 · size − 40 · distance + 25 · rooms
 * + 15 · floor + noise (sd 110). Rooms follow size closely and distance grows with size, so the
 * weights overlap; the house number (1–120) has no effect at all. On standardised features the
 * lasso drops house number, floor, distance and rooms one after another as its budget shrinks.
 * Size in whole m², distance to 0.1 km, rooms 1–5, floor 0–6, rent in whole €.
 */
export function apartmentsWithExtras(seed = 17, n = 40): ApartmentWithExtras[] {
	const rng = createRng(seed);
	const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v));
	return Array.from({ length: n }, () => {
		const size = Math.round(25 + rng.next() * 100);
		const distance = Number(
			clamp(1 + 0.08 * (size - 25) + rng.normal(0, 2.5), 0.5, 15.5).toFixed(1)
		);
		const rooms = Math.round(clamp(0.6 + size / 28 + rng.normal(0, 0.5), 1, 5));
		const floor = Math.floor(rng.next() * 7);
		const house = 1 + Math.floor(rng.next() * 120);
		const rent = Math.round(
			400 + 10 * size - 40 * distance + 25 * rooms + 15 * floor + rng.normal(0, 110)
		);
		return { size, distance, rooms, floor, house, rent: clamp(rent, ...RENT_DOMAIN) };
	});
}

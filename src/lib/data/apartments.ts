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

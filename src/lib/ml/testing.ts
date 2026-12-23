import { expect } from 'vitest';
import fixtures from './__fixtures__/sklearn.json';

/** Fixture values with "Infinity"/"-Infinity" strings turned back into numbers. */
export const fx = JSON.parse(JSON.stringify(fixtures), (_, v) =>
	v === 'Infinity' ? Infinity : v === '-Infinity' ? -Infinity : v
) as typeof fixtures;

/** Relative tolerance with an absolute floor for values near zero. */
export function expectClose(actual: number, expected: number, rel = 1e-9, abs = 1e-14) {
	if (!Number.isFinite(expected)) {
		expect(actual).toBe(expected);
		return;
	}
	const tol = Math.max(abs, rel * Math.abs(expected));
	expect(
		Math.abs(actual - expected),
		`expected ${actual} ≈ ${expected} (tol ${tol})`
	).toBeLessThanOrEqual(tol);
}

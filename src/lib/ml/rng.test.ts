import { describe, expect, it } from 'vitest';
import { createRng } from './rng.ts';

describe('createRng', () => {
	it('is reproducible for the same seed', () => {
		const a = createRng(42);
		const b = createRng(42);
		const xs = Array.from({ length: 5 }, () => a.next());
		expect(xs).toEqual(Array.from({ length: 5 }, () => b.next()));
	});

	it('differs between seeds', () => {
		expect(createRng(1).next()).not.toBe(createRng(2).next());
	});

	it('produces uniform values with mean ≈ 0.5', () => {
		const rng = createRng(7);
		const n = 100_000;
		let sum = 0;
		for (let i = 0; i < n; i++) {
			const x = rng.next();
			expect(x >= 0 && x < 1).toBe(true);
			sum += x;
		}
		expect(sum / n).toBeCloseTo(0.5, 2);
	});

	it.each([
		[20, 0.3],
		[5000, 0.04],
		[300, 0.9]
	])('draws binomial(%i, %f) with the right mean and variance', (n, p) => {
		const rng = createRng(5);
		const runs = 40_000;
		const xs = Array.from({ length: runs }, () => rng.binomial(n, p));
		expect(xs.every((x) => Number.isInteger(x) && x >= 0 && x <= n)).toBe(true);
		const mean = xs.reduce((s, x) => s + x, 0) / runs;
		const variance = xs.reduce((s, x) => s + (x - mean) ** 2, 0) / (runs - 1);
		const sdOfMean = Math.sqrt((n * p * (1 - p)) / runs);
		expect(Math.abs(mean - n * p)).toBeLessThan(4 * sdOfMean);
		expect(variance / (n * p * (1 - p))).toBeGreaterThan(0.96);
		expect(variance / (n * p * (1 - p))).toBeLessThan(1.04);
	});

	it.each([0.7, 4, 45])('draws poisson(%f) with mean ≈ variance ≈ λ', (lambda) => {
		const rng = createRng(9);
		const runs = 40_000;
		const xs = Array.from({ length: runs }, () => rng.poisson(lambda));
		const mean = xs.reduce((s, x) => s + x, 0) / runs;
		const variance = xs.reduce((s, x) => s + (x - mean) ** 2, 0) / (runs - 1);
		expect(Math.abs(mean - lambda)).toBeLessThan(4 * Math.sqrt(lambda / runs));
		expect(variance / lambda).toBeGreaterThan(0.96);
		expect(variance / lambda).toBeLessThan(1.04);
	});

	it('draws exponential waiting times with mean 1 / rate', () => {
		const rng = createRng(4);
		const runs = 40_000;
		const xs = Array.from({ length: runs }, () => rng.exponential(2));
		expect(xs.every((x) => x >= 0)).toBe(true);
		expect(xs.reduce((s, x) => s + x, 0) / runs).toBeCloseTo(0.5, 2);
	});

	it('produces normal values with the requested mean and sd', () => {
		const rng = createRng(3);
		const n = 100_000;
		const xs = Array.from({ length: n }, () => rng.normal(10, 2));
		const mean = xs.reduce((s, x) => s + x, 0) / n;
		const sd = Math.sqrt(xs.reduce((s, x) => s + (x - mean) ** 2, 0) / (n - 1));
		expect(mean).toBeCloseTo(10, 1);
		expect(sd).toBeCloseTo(2, 1);
	});
});

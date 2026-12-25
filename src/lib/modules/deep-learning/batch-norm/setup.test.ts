import { describe, expect, it } from 'vitest';
import { EPOCHS, createRun, layerStats, startNet, unitStats } from './setup.ts';

function fullRun(lr: number, bn: boolean) {
	const run = createRun(lr, bn);
	while (run.epoch < EPOCHS) run.step();
	return run.points;
}

describe('batch-norm setup', () => {
	it('at the start the gradient vanishes towards the first layers, unless batch norm is on', () => {
		const plain = layerStats(startNet(false), false);
		const bn = layerStats(startNet(true), true);
		expect(plain.gradient[0]).toBeLessThan(1e-6);
		expect(plain.gradient[6]).toBeGreaterThan(5e-3);
		expect(bn.gradient[0]).toBeGreaterThan(0.3);
		// the rows blur together layer by layer, and batch norm spreads them out again
		expect(plain.spread[0]).toBeCloseTo(0.148, 2);
		expect(plain.spread[3]).toBeLessThan(0.001);
		expect(bn.spread[5]).toBeGreaterThan(0.1);
	});

	it('standardising a unit by hand gives mean 0 and spread 0.891 (ε matters)', () => {
		const u = unitStats(startNet(false), false, 3, 0);
		expect(u.z).toHaveLength(20);
		expect(u.std).toBeCloseTo(0.00697, 4);
		const m = u.xhat.reduce((s, v) => s + v, 0) / 20;
		const sd = Math.sqrt(u.xhat.reduce((s, v) => s + (v - m) ** 2, 0) / 20);
		expect(m).toBeCloseTo(0, 9);
		expect(sd).toBeCloseTo(0.891, 3); // below 1: ε = 1e-5 is not negligible next to σ² = 3.9e-5
	});

	it('the plain network does not learn, the batch-norm network does', () => {
		const plain = fullRun(0.3, false);
		const bn = fullRun(0.3, true);
		expect(plain[60].train).toBeCloseTo(0.691, 2);
		expect(bn[10].train).toBeCloseTo(0.627, 2);
		expect(bn[30].train).toBeCloseTo(0.396, 2);
		expect(bn[EPOCHS].val).toBeCloseTo(0.45, 2);
		expect(plain[EPOCHS].val).toBeCloseTo(0.704, 2);
	});
});

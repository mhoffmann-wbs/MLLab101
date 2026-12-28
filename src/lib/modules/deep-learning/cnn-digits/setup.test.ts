import { describe, expect, it } from 'vitest';
import { loadDigits } from '#lib/data/digits.ts';
import { EDGE_KERNELS, EPOCHS, createRun, epochPoint, prepareData } from './setup.ts';

async function run(kernels: number[][] | null, epochs = EPOCHS) {
	const data = prepareData(await loadDigits());
	const r = createRun(data, kernels);
	for (let e = 0; e < epochs; e++) r.step();
	return { r, p: epochPoint(data, r, r.points[epochs]) };
}

describe('cnn-digits setup', () => {
	it('learned (nothing frozen): scores after 20 epochs', async () => {
		const { p } = await run(null);
		expect(p.testAcc).toBeCloseTo(0.908, 3);
		expect(p.testLoss).toBeCloseTo(0.394, 3);
		expect(p.trainLoss).toBeCloseTo(0.077, 3);
	});

	it('edge kernels frozen: layer 0 stays as given, scores after 20 epochs', async () => {
		const { p, r } = await run(EDGE_KERNELS);
		const first = r.net.layers[0] as { K: number[]; b: number[] };
		expect(first.K).toEqual(EDGE_KERNELS.flat());
		expect(first.b.every((b) => b === 0)).toBe(true);
		expect(p.testAcc).toBeCloseTo(0.892, 3);
		expect(p.testLoss).toBeCloseTo(0.296, 3);
	});

	it('all-zero kernels: every map is 0, nothing is learned', async () => {
		const { p } = await run(
			Array.from({ length: 4 }, () => Array(9).fill(0)),
			3
		);
		expect(p.testAcc).toBeLessThan(0.2);
		expect(p.testLoss).toBeGreaterThan(2.2);
	});
});

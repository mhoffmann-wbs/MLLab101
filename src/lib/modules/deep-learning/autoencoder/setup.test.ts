import { describe, expect, it } from 'vitest';
import { loadDigits } from '#lib/data/digits.ts';
import {
	EPOCHS,
	bestCodePath,
	createRun,
	encode,
	errorAt,
	mseRow,
	perClass,
	prepareData,
	reconstruct,
	reference
} from './setup.ts';

describe('autoencoder setup', async () => {
	const data = prepareData(await loadDigits());
	const run = createRun(data);
	for (let e = 0; e < EPOCHS; e++) run.step();
	const ref = reference(data);

	it('reference scores: 2-D PCA and the mean digit', () => {
		expect(ref.pcaTest).toBeCloseTo(0.0418, 4);
		expect(ref.meanTest).toBeCloseTo(0.0524, 4);
	});

	it('test MSE after 150 epochs, and the curve on the way', () => {
		expect(run.points[150].val).toBeCloseTo(0.0397, 4);
		expect(run.points[150].train).toBeCloseTo(0.0334, 4);
		expect(run.points[10].val).toBeCloseTo(0.0416, 4);
		expect(run.points[150].val).toBeLessThan(ref.pcaTest);
	});

	it('the code is two numbers and the error matches the trainer', () => {
		const codes = encode(run.net, data.test);
		expect(codes[0]).toHaveLength(2);
		const R = reconstruct(run.net, data.test);
		const m = data.test.reduce((s, x, i) => s + mseRow(x, R[i]), 0) / data.test.length;
		expect(m).toBeCloseTo(run.points[150].val, 10);
	});

	it('best code for test digit 0 (an 8) beats the encoder', () => {
		const x = data.test[0];
		const z0 = encode(run.net, [x])[0];
		const path = bestCodePath(run.net, x, z0);
		expect(path).toHaveLength(201);
		expect(data.testLabels[0]).toBe(8);
		expect(errorAt(run.net, x, z0)).toBeCloseTo(0.0546, 4);
		expect(errorAt(run.net, x, path[200])).toBeCloseTo(0.0407, 4);
	});

	it('numbers quoted in the text', () => {
		const codes = encode(run.net, data.test);
		const before = data.test.map((x, i) => errorAt(run.net, x, codes[i]));
		const after = data.test.map((x, i) => {
			const p = bestCodePath(run.net, x, codes[i]);
			return errorAt(run.net, x, p[200]);
		});
		const avg = (v: number[]) => v.reduce((s, a) => s + a, 0) / v.length;
		const ae = perClass(data, reconstruct(run.net, data.test));
		// every digit improves
		expect(after.every((a, i) => a < before[i])).toBe(true);
		// per class: the autoencoder against 2-D PCA (class 1: half the error of PCA; 8: PCA is better; 0: a tie)
		expect(ae[1]).toBeCloseTo(0.0103, 4);
		expect(ref.pcaPerClass[1]).toBeCloseTo(0.0208, 4);
		expect(ae[8]).toBeCloseTo(0.0404, 4);
		expect(ref.pcaPerClass[8]).toBeCloseTo(0.0377, 4);
		expect(ae[0]).toBeCloseTo(0.0447, 4);
		expect(ref.pcaPerClass[0]).toBeCloseTo(0.0435, 4);
		expect(ae[2]).toBeCloseTo(0.0535, 4);
		expect(avg(before)).toBeCloseTo(0.0397, 4);
		expect(avg(after)).toBeCloseTo(0.0337, 4);
	});
});

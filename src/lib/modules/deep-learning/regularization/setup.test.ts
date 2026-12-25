import { describe, expect, it } from 'vitest';
import { bestEpoch } from '#lib/ml/training.ts';
import { deepAccuracy, weightPenalty } from '#lib/ml/deep.ts';
import { EPOCHS, createRun, valLabels, valSplit } from './setup.ts';

function fullRun(wd: number, p: number) {
	const run = createRun(wd, p);
	while (run.epoch < EPOCHS) run.step();
	return run.points;
}

describe('regularization setup', () => {
	it('no regularisation: the validation loss bottoms out early, then climbs', () => {
		const pts = fullRun(0, 0);
		const val = pts.map((p) => p.val);
		expect(pts).toHaveLength(EPOCHS + 1);
		expect(bestEpoch(val)).toBe(17);
		expect(val[17]).toBeCloseTo(0.449, 2);
		expect(pts[EPOCHS].train).toBeCloseTo(0.2, 2);
		expect(val[EPOCHS]).toBeCloseTo(1.024, 2);
	});

	it('weight decay and dropout together give the lowest final validation loss', () => {
		const pts = fullRun(0.03, 0.2);
		expect(pts[EPOCHS].val).toBeCloseTo(0.439, 2);
		expect(pts[EPOCHS].val).toBeLessThan(fullRun(0, 0).at(-1)!.val);
		// the penalty keeps the weights small
		const plain = fullRun(0, 0)[EPOCHS].net;
		expect(weightPenalty(pts[EPOCHS].net, 1)).toBeLessThan(weightPenalty(plain, 1));
		expect(deepAccuracy(pts[EPOCHS].net, valSplit.X, valLabels)).toBeGreaterThan(0.75);
	});
});

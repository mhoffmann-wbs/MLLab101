import { describe, expect, it } from 'vitest';
import { bestEpoch, earlyStopping } from '#lib/ml/training.ts';
import { EPOCHS, createRun } from './setup.ts';

function fullRun(lr: number, bs: number) {
	const run = createRun(lr, bs);
	while (run.epoch < EPOCHS) run.step();
	return run.points;
}

describe('training-curves setup', () => {
	it('default run: validation minimum at epoch 60, early stopping keeps it', () => {
		const pts = fullRun(0.001, 20);
		const val = pts.map((p) => p.val);
		expect(pts).toHaveLength(EPOCHS + 1);
		expect(bestEpoch(val)).toBe(60);
		expect(val[60]).toBeCloseTo(0.4447, 3);
		const es = earlyStopping(val, { patience: 20 });
		expect(es).toMatchObject({ best: 60, stop: 80 });
		// the net keeps memorising: training loss falls, validation loss rises again
		expect(pts[EPOCHS].train).toBeLessThan(pts[60].train);
		expect(val[EPOCHS]).toBeGreaterThan(val[60] + 0.1);
	});

	it('a tiny learning rate with all rows has not reached its minimum after 300 epochs', () => {
		const val = fullRun(0.0003, 60).map((p) => p.val);
		expect(bestEpoch(val)).toBe(EPOCHS);
		expect(earlyStopping(val, { patience: 20 }).stop).toBeNull();
	});
});

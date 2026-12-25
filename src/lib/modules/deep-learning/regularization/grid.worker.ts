/// <reference lib="webworker" />
// Trains all 20 (weight decay, dropout) runs one after the other, off the main thread, and posts
// each finished run's curves. Nets are not posted: the page trains the one run it wants to draw.
import { deepAccuracy, weightPenalty } from '#lib/ml/deep.ts';
import { allRuns, createRun, EPOCHS, valLabels, valSplit } from './setup.ts';

export interface GridResult {
	weightDecay: number;
	dropout: number;
	/** Evaluation-mode loss after each epoch, epoch 0 (the start) included: EPOCHS + 1 numbers each. */
	train: number[];
	val: number[];
	/** Validation accuracy of the final net. */
	accuracy: number;
	/** Sum of the squared dense kernels of the final net. */
	weightSq: number;
}
export type GridMessage = { type: 'run'; result: GridResult } | { type: 'done' };

self.onmessage = () => {
	for (const { weightDecay, dropout } of allRuns) {
		const run = createRun(weightDecay, dropout);
		while (run.epoch < EPOCHS) run.step();
		const last = run.points[EPOCHS].net;
		const result: GridResult = {
			weightDecay,
			dropout,
			train: run.points.map((p) => p.train),
			val: run.points.map((p) => p.val),
			accuracy: deepAccuracy(last, valSplit.X, valLabels),
			weightSq: 2 * weightPenalty(last, 1)
		};
		self.postMessage({ type: 'run', result } satisfies GridMessage);
	}
	self.postMessage({ type: 'done' } satisfies GridMessage);
};

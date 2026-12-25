import { tidalTrain, tidalVal } from '#lib/data/deep.ts';
import { createDeepTrainer, denseNet, type DeepTrainer } from '#lib/ml/deep.ts';
import { targetRows } from '#lib/ml/nn.ts';
import { createRng } from '#lib/ml/rng.ts';

/** The module's fixed setup: a 2-32-32-1 ReLU network, Adam (0.003), batches of 20, 300 epochs. */
export const EPOCHS = 300;
export const LEARNING_RATE = 0.003;
export const BATCH_SIZE = 20;
export const WEIGHT_DECAYS = [0, 0.003, 0.01, 0.03, 0.1] as const;
export const DROPOUTS = [0, 0.2, 0.4, 0.6] as const;
export const HIDDEN = 32;
export const DEFAULTS = { weightDecay: 0, dropout: 0 };
/** Loss values above this are cut off in the chart, so a diverging curve does not flatten the rest. */
export const LOSS_TOP = 1.5;

const split = (points: typeof tidalTrain) => ({
	X: points.map((p) => [p.x1, p.x2]),
	Y: targetRows(
		'logistic',
		points.map((p) => p.label),
		2
	)
});
export const trainSplit = split(tidalTrain);
export const valSplit = split(tidalVal);
export const valLabels = tidalVal.map((p) => p.label);

export const runKey = (weightDecay: number, dropout: number) => `${weightDecay}|${dropout}`;
/** All 20 settings, row by row (weight decay), the order of the grid. */
export const allRuns = WEIGHT_DECAYS.flatMap((weightDecay) =>
	DROPOUTS.map((dropout) => ({ weightDecay, dropout }))
);

/** One run, advanced epoch by epoch (`step()`), from the shared start; dropout masks come from seed 5. */
export function createRun(weightDecay: number, dropout: number): DeepTrainer {
	return createDeepTrainer(
		denseNet([2, HIDDEN, HIDDEN, 1], { dropout, loss: 'bce' }, createRng(3)),
		trainSplit,
		valSplit,
		{
			optimizer: { kind: 'adam', learningRate: LEARNING_RATE },
			batchSize: BATCH_SIZE,
			weightDecay,
			rng: createRng(5)
		}
	);
}

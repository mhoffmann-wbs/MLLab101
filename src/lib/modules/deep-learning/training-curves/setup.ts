import { tidalTrain, tidalVal } from '#lib/data/deep.ts';
import { initMlp, targetRows } from '#lib/ml/nn.ts';
import { createRng } from '#lib/ml/rng.ts';
import { createCurveTrainer, type CurveTrainer, type Split } from '#lib/ml/training.ts';

/** The module's fixed setup: a 2-24-24-1 ReLU network, Adam, 300 epochs; only lr and batch size vary. */
export const EPOCHS = 300;
export const LRS = [0.0003, 0.001, 0.003, 0.01] as const;
export const BATCHES = [60, 20, 5] as const;
export const DEFAULTS = { learningRate: 0.001, batchSize: 20, patience: 20 };
/** Loss values above this are cut off in the charts, so a diverging run does not flatten the rest. */
export const LOSS_TOP = 1.5;

const split = (points: typeof tidalTrain): Split => ({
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

export const startNet = () => initMlp([2, 24, 24, 1], 'relu', 'logistic', createRng(3));

export const runKey = (learningRate: number, batchSize: number) => `${learningRate}|${batchSize}`;
export const allKeys = LRS.flatMap((lr) => BATCHES.map((bs) => runKey(lr, bs)));

/** One run, advanced epoch by epoch (`step()`), from the shared start. */
export function createRun(learningRate: number, batchSize: number): CurveTrainer {
	return createCurveTrainer(startNet(), trainSplit, valSplit, {
		optimizer: { kind: 'adam', learningRate },
		batchSize
	});
}

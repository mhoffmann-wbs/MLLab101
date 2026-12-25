import { createTrainer, mlpLoss, type Mlp, type TrainOptions } from './nn.ts';

/**
 * Training curves with a validation set, and early stopping as Keras' `EarlyStopping` callback
 * does it. Training itself is `createTrainer` from `nn.ts` (sklearn's minibatch loop); this file
 * only adds what deep-learning practice watches on top: the loss on held-out rows after every
 * epoch, and the rule that decides when to stop.
 */

export interface Split {
	X: ArrayLike<number>[];
	Y: readonly (readonly number[])[];
}

export interface CurvePoint {
	net: Mlp;
	/** Loss on all training rows after the epoch (not the mean of the batch losses during it). */
	train: number;
	/** Loss on the validation rows after the epoch. */
	val: number;
}

/** Training run that can be advanced one epoch at a time, recording both curves. */
export interface CurveTrainer {
	readonly epoch: number;
	readonly points: readonly CurvePoint[];
	step(): CurvePoint;
}

export function createCurveTrainer(
	start: Mlp,
	train: Split,
	val: Split,
	opts: Omit<TrainOptions, 'epochs'>
): CurveTrainer {
	const alpha = opts.alpha ?? 0;
	const trainer = createTrainer(start, train.X, train.Y, opts);
	const point = (net: Mlp): CurvePoint => ({
		net,
		train: mlpLoss(net, train.X, train.Y, alpha),
		// the penalty belongs to the training objective, not to how well the net predicts
		val: mlpLoss(net, val.X, val.Y)
	});
	const points: CurvePoint[] = [point(trainer.net)];
	return {
		get epoch() {
			return trainer.epoch;
		},
		get points() {
			return points;
		},
		step() {
			const p = point(trainer.step());
			points.push(p);
			return p;
		}
	};
}

/** Point 0 is the start, point e the network after epoch e. */
export function trainCurves(
	start: Mlp,
	train: Split,
	val: Split,
	opts: TrainOptions
): CurvePoint[] {
	const t = createCurveTrainer(start, train, val, opts);
	while (t.epoch < opts.epochs) t.step();
	return [...t.points];
}

export interface EarlyStoppingOptions {
	/** Epochs without improvement before stopping (Keras' `patience`). */
	patience: number;
	/** An epoch counts as an improvement only if it beats the best by more than this. */
	minDelta?: number;
}

export interface EarlyStop {
	/** Epoch whose weights are kept (`restore_best_weights=True`, also when the curve ends first). */
	best: number;
	/** Epoch after which training stops, or null if the curve ends first. */
	stop: number | null;
	/** Epochs since the last improvement, after each epoch (index 0, the start, is 0). */
	wait: number[];
}

/**
 * Keras' `EarlyStopping(monitor='val_loss', patience, min_delta, restore_best_weights=True)`
 * run over a recorded validation curve. `val[0]` is the untrained start, which Keras never sees:
 * monitoring begins after epoch 1. After each epoch, a loss below best − minDelta becomes the new
 * best and resets the counter; otherwise the counter grows, and training stops once it reaches
 * `patience`.
 */
export function earlyStopping(
	val: readonly number[],
	{ patience, minDelta = 0 }: EarlyStoppingOptions
): EarlyStop {
	let best = 0;
	let bestLoss = Infinity;
	let count = 0;
	const wait = [0];
	for (let e = 1; e < val.length; e++) {
		if (val[e] < bestLoss - minDelta) {
			bestLoss = val[e];
			best = e;
			count = 0;
			wait.push(count);
			continue;
		}
		wait.push(++count);
		if (count >= patience) return { best, stop: e, wait };
	}
	return { best, stop: null, wait };
}

/** Epoch with the lowest validation loss (hindsight: what early stopping tries to find). */
export function bestEpoch(val: readonly number[]): number {
	let best = 0;
	for (let e = 1; e < val.length; e++) if (val[e] < val[best]) best = e;
	return best;
}

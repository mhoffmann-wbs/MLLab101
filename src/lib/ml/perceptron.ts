import { dot, type Matrix } from './linalg.ts';
import type { LinearModel } from './linear.ts';
import type { ModelSpec, XYMatrix } from './types.ts';

/**
 * Rosenblatt's perceptron, as scikit-learn's `Perceptron(shuffle=False, penalty=None)` trains it.
 * The neuron outputs 1 if z = b + w·x > 0, else 0. Labels are 0/1; internally s = 2y − 1 = ±1.
 *
 * Learning rule, one sample at a time in data order: if s·z ≤ 0 (wrong side, or on the line),
 *   w ← w + η·s·x,   b ← b + η·s.
 * This is stochastic gradient descent on the perceptron loss max(0, −s·z).
 */
export const perceptronZ = (m: LinearModel, row: ArrayLike<number>) =>
	m.intercept + dot(m.weights, row);

export const perceptronPredict = (m: LinearModel, row: ArrayLike<number>) =>
	perceptronZ(m, row) > 0 ? 1 : 0;

export function perceptronErrors(m: LinearModel, X: Matrix, y: ArrayLike<number>): number {
	let e = 0;
	for (let i = 0; i < X.length; i++) if (perceptronPredict(m, X[i]) !== y[i]) e++;
	return e;
}

/** Mean perceptron loss max(0, −s·z): 0 when every point is on its side, else how far off. */
export function perceptronLoss(m: LinearModel, X: Matrix, y: ArrayLike<number>): number {
	let s = 0;
	for (let i = 0; i < X.length; i++) s += Math.max(0, -(2 * y[i] - 1) * perceptronZ(m, X[i]));
	return X.length ? s / X.length : 0;
}

/** One visit of one sample: the model after it, and whether the sample caused an update. */
export interface PerceptronStep {
	model: LinearModel;
	/** Sample index visited (−1 for the start). */
	index: number;
	epoch: number;
	updated: boolean;
}

/**
 * Every sample visit, from `start`, for up to `maxEpochs` passes over the data. Stops after the
 * first epoch without an update (all points on the right side).
 */
export function perceptronPath(
	X: Matrix,
	y: ArrayLike<number>,
	start: LinearModel,
	{ eta = 1, maxEpochs = 20 }: { eta?: number; maxEpochs?: number } = {}
): PerceptronStep[] {
	let model: LinearModel = { weights: start.weights.slice(), intercept: start.intercept };
	const path: PerceptronStep[] = [{ model, index: -1, epoch: 0, updated: false }];
	for (let epoch = 1; epoch <= maxEpochs; epoch++) {
		let any = false;
		for (let i = 0; i < X.length; i++) {
			const s = 2 * y[i] - 1;
			const updated = s * perceptronZ(model, X[i]) <= 0;
			if (updated) {
				any = true;
				model = {
					weights: model.weights.map((w, j) => w + eta * s * X[i][j]),
					intercept: model.intercept + eta * s
				};
			}
			path.push({ model, index: i, epoch, updated });
		}
		if (!any) break;
	}
	return path;
}

export const perceptron: ModelSpec<LinearModel, XYMatrix, { eta?: number; maxEpochs?: number }> = {
	loss: (m, d) => perceptronLoss(m, d.X, d.y),
	fit: (d) =>
		perceptronPath(d.X, d.y, { weights: new Array(d.X[0]?.length ?? 0).fill(0), intercept: 0 }).at(
			-1
		)!.model,
	path: (d, start, o) => perceptronPath(d.X, d.y, start, o).map((s) => s.model)
};

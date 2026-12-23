/**
 * The shape every model in lib/ml follows, so modules can put a manual fit and the
 * algorithm's fit side by side.
 *
 * - `loss` scores *any* parameters, yours or fitted, with the same function.
 * - `fit` returns the best parameters (closed form, or an iterative fit run to convergence).
 * - `path` (optional) returns the intermediate states of an iterative fit, starting at `start`,
 *   for step-by-step animation with a `Stepper`.
 *
 * P = parameters (e.g. slope/intercept, centroids, weights), D = the data the model is trained on.
 */
export interface ModelSpec<P, D, PathOptions = object> {
	loss(params: P, data: D): number;
	fit(data: D): P;
	path?(data: D, start: P, options?: PathOptions): P[];
}

/** One feature, one target. */
export interface XY {
	x: number[];
	y: number[];
}

/** A point in a 2-D feature space with a class label 0…K−1. */
export interface LabeledPoint {
	x1: number;
	x2: number;
	label: number;
}

/** Several features (rows of X), one target. */
export interface XYMatrix {
	X: number[][];
	y: number[];
}

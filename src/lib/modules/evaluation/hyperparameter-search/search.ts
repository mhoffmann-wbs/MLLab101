/**
 * Shared by both examples of the hyperparameter-search module: the moons, the 5 stratified
 * folds, and cached cross-validation / refit results of an RBF support vector machine.
 */
import { fitSvm, svmDecision, type SvmModel } from '#lib/ml/svm.ts';
import { meanOf, stdOf, stratifiedKFold } from '#lib/ml/evaluation.ts';
import { accuracy } from '#lib/ml/metrics.ts';
import { crescentsTest, crescentsTrain } from '#lib/data/crescents.ts';

export interface Cell {
	C: number;
	gamma: number;
}

/** Row labels run from the largest C at the top to the smallest at the bottom. */
export const CS = [0.1, 1, 10, 100];
export const GAMMAS = [0.1, 0.3, 1, 3, 10];
/** GridSearchCV order: C in the outer loop, gamma in the inner loop. */
export const CELLS: Cell[] = CS.flatMap((C) => GAMMAS.map((gamma) => ({ C, gamma })));
/** The box the random search draws from: the same ranges as the grid, log-uniform. */
export const RANGES: Record<keyof Cell, [number, number]> = { C: [0.1, 100], gamma: [0.1, 10] };

export const Xtr = crescentsTrain.map((p) => [p.x1, p.x2]);
export const ytr = crescentsTrain.map((p) => p.label);
const Xte = crescentsTest.map((p) => [p.x1, p.x2]);
const yte = crescentsTest.map((p) => p.label);

const splits = stratifiedKFold(ytr, 5);
export const predict = (m: SvmModel, X: number[][]) =>
	X.map((r) => (svmDecision(m, r) > 0 ? 1 : 0));
const rbf = (c: Cell) => ({ C: c.C, kernel: { type: 'rbf' as const, gamma: c.gamma } });
const key = (c: Cell) => `${c.C}|${c.gamma}`;

export interface CvResult {
	scores: number[];
	mean: number;
	std: number;
}
const cvCache = new Map<string, CvResult>();

/** Accuracy on each of the 5 folds (GridSearchCV with StratifiedKFold(5)), cached. */
export function cv(c: Cell): CvResult {
	const k = key(c);
	let r = cvCache.get(k);
	if (!r) {
		const scores = splits.map((s) => {
			const m = fitSvm(
				s.train.map((i) => Xtr[i]),
				s.train.map((i) => ytr[i]),
				rbf(c)
			);
			return accuracy(
				s.test.map((i) => ytr[i]),
				predict(
					m,
					s.test.map((i) => Xtr[i])
				)
			);
		});
		r = { scores, mean: meanOf(scores), std: stdOf(scores) };
		cvCache.set(k, r);
	}
	return r;
}

export interface Refit {
	model: SvmModel;
	train: number;
	test: number;
}
const refitCache = new Map<string, Refit>();

/** The cell's machine fitted on all 80 training points, with its train and test accuracy. */
export function refit(c: Cell): Refit {
	const k = key(c);
	let r = refitCache.get(k);
	if (!r) {
		const model = fitSvm(Xtr, ytr, rbf(c));
		r = {
			model,
			train: accuracy(ytr, predict(model, Xtr)),
			test: accuracy(yte, predict(model, Xte))
		};
		refitCache.set(k, r);
	}
	return r;
}

/** Index of the highest mean CV accuracy; the first one on ties, like GridSearchCV. */
export function bestIndex(cells: Cell[]): number | null {
	let b: number | null = null;
	cells.forEach((c, i) => {
		if (b === null || cv(c).mean > cv(cells[b]).mean) b = i;
	});
	return b;
}

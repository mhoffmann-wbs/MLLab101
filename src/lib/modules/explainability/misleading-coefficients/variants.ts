/**
 * The logistic regressions of this module: the loan applications' training rows, features
 * income, debt ratio, years in job, application number and optionally age. Only the units
 * and the extra column differ, so every variant is (nearly) the same model.
 */
import { APPLICATION_FEATURES, type ApplicationFeature } from '#lib/data/applications.ts';
import { permutationImportance } from '#lib/ml/explain.ts';
import { column, std, type Matrix } from '#lib/ml/linalg.ts';
import {
	fitLogistic,
	logLossLogistic,
	predictLabel,
	predictProba,
	type LogisticModel
} from '#lib/ml/logistic.ts';
import { accuracy, logLoss } from '#lib/ml/metrics.ts';
import { loanModel } from '../model.ts';

export type CoefFeature = Exclude<ApplicationFeature, 'district'>;
export type Units = 'k' | 'eur';
export type Twin = 'off' | 'on';

export interface Variant {
	features: CoefFeature[];
	model: LogisticModel;
	/** Standard deviation of every column in the training rows (in the variant's units). */
	sd: number[];
	/** Coefficients per standard deviation, w_j · sd_j. */
	std: number[];
	Xtrain: Matrix;
	ytrain: number[];
	testAccuracy: number;
	testLogLoss: number;
	trainLogLoss: number;
	/** Permutation importance on the test rows: rise of the log loss when the column is shuffled. */
	permutation: { mean: number[]; std: number[] };
}

export const featuresOf = (twin: Twin): CoefFeature[] =>
	twin === 'on'
		? ['income', 'debtRatio', 'yearsInJob', 'age', 'code']
		: ['income', 'debtRatio', 'yearsInJob', 'code'];

const cache = new Map<string, Variant>();

export function variant(units: Units, twin: Twin): Variant {
	const key = `${units}-${twin}`;
	const hit = cache.get(key);
	if (hit) return hit;
	const lm = loanModel();
	const features = featuresOf(twin);
	const idx = features.map((f) => APPLICATION_FEATURES.indexOf(f));
	const pick = (X: Matrix): Matrix =>
		X.map((row) =>
			idx.map((j, k) => (units === 'eur' && features[k] === 'income' ? row[j] * 1000 : row[j]))
		);
	const Xtrain = pick(lm.Xtrain);
	const Xtest = pick(lm.Xtest);
	const model = fitLogistic(Xtrain, lm.ytrain);
	const sd = features.map((_, j) => std(column(Xtrain, j)));
	const proba = (X: Matrix) => X.map((r) => predictProba(model, r));
	const perm = permutationImportance(proba, Xtest, lm.ytest, (y, p) => -logLoss(y, p));
	const v: Variant = {
		features,
		model,
		sd,
		std: model.weights.map((w, j) => w * sd[j]),
		Xtrain,
		ytrain: lm.ytrain,
		testAccuracy: accuracy(
			lm.ytest,
			Xtest.map((r) => predictLabel(model, r))
		),
		testLogLoss: logLossLogistic(model, Xtest, lm.ytest),
		trainLogLoss: logLossLogistic(model, Xtrain, lm.ytrain),
		permutation: { mean: perm.mean, std: perm.std }
	};
	cache.set(key, v);
	return v;
}

/** Ranks (1 = largest) of |values|. */
export function ranks(values: number[]): number[] {
	const order = values.map((v, i) => [Math.abs(v), i]).sort((a, b) => b[0] - a[0]);
	const r = new Array<number>(values.length);
	order.forEach(([, i], k) => (r[i] = k + 1));
	return r;
}

/** Ranks by signed value (a negative importance is the lowest). */
export function ranksSigned(values: number[]): number[] {
	const order = values.map((v, i) => [v, i]).sort((a, b) => b[0] - a[0]);
	const r = new Array<number>(values.length);
	order.forEach(([, i], k) => (r[i] = k + 1));
	return r;
}

import {
	buildDirectFeatures,
	buildFeatures,
	directForecast,
	featureNames,
	featureRow,
	recursiveForecast,
	type FeatureSpec
} from '#lib/ml/lagFeatures.ts';
import { fitLinear, predictRow } from '#lib/ml/linear.ts';
import { mean } from '#lib/ml/linalg.ts';
import { growTree, type TreeNode, treePredict } from '#lib/ml/tree.ts';
import { baselineForecast, mae } from '#lib/ml/timeseries.ts';

/** Glue between the feature builder, the two models and the forecast windows (no model maths). */

export type ModelKind = 'linear' | 'tree';

/** Candidate features, named as in `featureNames`. The last one is the leakage trap. */
export const FEATURE_IDS = [
	'lag1',
	'lag7',
	'lag14',
	'roll7',
	'roll28',
	'dayOfWeek',
	'weekend',
	'month',
	'roll2Leaky'
] as const;
export type FeatureId = (typeof FEATURE_IDS)[number];
export const LEAKY: FeatureId = 'roll2Leaky';
export const HONEST = FEATURE_IDS.filter((id) => id !== LEAKY);

export const TREE_OPTIONS = {
	criterion: 'squared_error',
	maxDepth: 6,
	minSamplesLeaf: 5
} as const;

export const HORIZON = 28;

export function specOf(ids: Iterable<FeatureId>): FeatureSpec {
	const set = new Set(ids);
	return {
		lags: [1, 7, 14].filter((k) => set.has(`lag${k}` as FeatureId)),
		rolling: [7, 28].filter((w) => set.has(`roll${w}` as FeatureId)),
		leakyRolling: set.has(LEAKY) ? [2] : [],
		dayOfWeek: set.has('dayOfWeek'),
		weekend: set.has('weekend'),
		month: set.has('month')
	};
}

export interface Fitted {
	predict: (row: number[]) => number;
	names: string[];
	/** Linear model: one weight per name. */
	coef?: number[];
	intercept?: number;
	/** Tree: number of splits on each name. */
	splits?: number[];
}

function countSplits(node: TreeNode, counts: number[]) {
	if (node.left && node.right && node.feature !== undefined) {
		counts[node.feature]++;
		countSplits(node.left, counts);
		countSplits(node.right, counts);
	}
}

/** Fit on days 0 … trainEnd − 1. Without features the model is the training mean. */
export function fitModel(
	kind: ModelKind,
	spec: FeatureSpec,
	y: ArrayLike<number>,
	start: string,
	trainEnd: number
): Fitted {
	const names = featureNames(spec);
	const { X, y: target } = buildFeatures(y, start, spec, 0, trainEnd);
	if (!names.length) {
		const m = mean(target);
		return { predict: () => m, names, intercept: m };
	}
	if (kind === 'linear') {
		const model = fitLinear(X, target);
		return {
			predict: (row) => predictRow(model, row),
			names,
			coef: model.weights,
			intercept: model.intercept
		};
	}
	const tree = growTree(X, target, TREE_OPTIONS);
	const splits = names.map(() => 0);
	countSplits(tree, splits);
	return { predict: (row) => treePredict(tree, row, true), names, splits };
}

/** Recursive forecast of `steps` days after day `trainEnd − 1`; null for leaky specs. */
export function forecast(
	fitted: Fitted,
	spec: FeatureSpec,
	y: ArrayLike<number>,
	start: string,
	trainEnd: number,
	steps: number
): number[] | null {
	if (spec.leakyRolling?.length) return null;
	return recursiveForecast(Array.from(y).slice(0, trainEnd), start, steps, spec, fitted.predict);
}

/** Predictions for days from … to − 1 that read the TRUE previous values (the careless backtest). */
export function oneStep(
	fitted: Fitted,
	spec: FeatureSpec,
	y: ArrayLike<number>,
	start: string,
	from: number,
	to: number
): number[] {
	const out: number[] = [];
	for (let t = from; t < to; t++) {
		const row = featureRow(y, t, start, spec);
		out.push(row ? fitted.predict(row) : NaN);
	}
	return out;
}

export function seasonalNaiveMae(y: ArrayLike<number>, from: number, to: number): number {
	const f = baselineForecast(Array.from(y).slice(0, from), to - from, 'seasonalNaive', 7);
	return mae(Array.from(y).slice(from, to), f);
}

/** MAE of the recursive forecast over [from, to) after fitting on days before `from`. */
export function windowMae(
	kind: ModelKind,
	ids: FeatureId[],
	y: ArrayLike<number>,
	start: string,
	from: number,
	to: number
): number {
	const spec = specOf(ids);
	const fitted = fitModel(kind, spec, y, start, from);
	const f = forecast(fitted, spec, y, start, from, to - from)!;
	return mae(Array.from(y).slice(from, to), f);
}

export interface SearchState {
	features: FeatureId[];
	/** The feature added in this step (null at the start and at the final "stop" state). */
	added: FeatureId | null;
	validationMae: number;
	testMae: number;
	/** Validation MAE of every candidate that was tried to reach this state, best first. */
	tried: { id: FeatureId; mae: number }[];
	stopped: boolean;
}

/**
 * Greedy forward selection: start empty, add the honest feature that lowers the validation MAE
 * (train → validation, recursive) the most, stop when nothing improves. Every state also
 * carries the test MAE after refitting on train + validation.
 */
export function greedySearch(
	kind: ModelKind,
	y: ArrayLike<number>,
	start: string,
	valFrom: number,
	valTo: number,
	testTo: number
): SearchState[] {
	const state = (
		features: FeatureId[],
		added: FeatureId | null,
		validationMae: number,
		tried: SearchState['tried'],
		stopped = false
	): SearchState => ({
		features,
		added,
		validationMae,
		testMae: windowMae(kind, features, y, start, valTo, testTo),
		tried,
		stopped
	});
	let chosen: FeatureId[] = [];
	let current = windowMae(kind, chosen, y, start, valFrom, valTo);
	const path = [state(chosen, null, current, [])];
	for (;;) {
		const rest = HONEST.filter((id) => !chosen.includes(id));
		if (!rest.length) break;
		const tried = rest
			.map((id) => ({ id, mae: windowMae(kind, [...chosen, id], y, start, valFrom, valTo) }))
			.sort((a, b) => a.mae - b.mae);
		if (tried[0].mae >= current - 1e-9) {
			path.push(state(chosen, null, current, tried, true));
			break;
		}
		chosen = [...chosen, tried[0].id];
		current = tried[0].mae;
		path.push(state(chosen, tried[0].id, current, tried));
	}
	return path;
}

/* ---------- Second example: direct multi-step forecasting (linear models only) ---------- */

/** Linear model for horizon h, fitted on target days before `trainEnd`. */
function fitDirectModel(
	spec: FeatureSpec,
	y: ArrayLike<number>,
	start: string,
	h: number,
	trainEnd: number
): Fitted {
	const names = featureNames(spec);
	const { X, y: target } = buildDirectFeatures(y, start, spec, h, 0, trainEnd);
	if (!names.length) {
		const m = mean(target);
		return { predict: () => m, names, intercept: m };
	}
	const model = fitLinear(X, target);
	return {
		predict: (row) => predictRow(model, row),
		names,
		coef: model.weights,
		intercept: model.intercept
	};
}

/** One linear model per horizon 1 … steps, each fitted on target days before `trainEnd`. */
export function fitDirect(
	spec: FeatureSpec,
	y: ArrayLike<number>,
	start: string,
	trainEnd: number,
	steps: number
): Fitted[] {
	return Array.from({ length: steps }, (_, i) => fitDirectModel(spec, y, start, i + 1, trainEnd));
}

/** The direct forecast of the days `origin` … origin + models.length − 1. */
export function forecastDirect(
	models: Fitted[],
	spec: FeatureSpec,
	y: ArrayLike<number>,
	start: string,
	origin: number
): number[] {
	return directForecast(
		Array.from(y).slice(0, origin),
		start,
		spec,
		models.map((m) => m.predict)
	);
}

/**
 * Backtest by horizon: fit both strategies once on the days before `fitEnd`, forecast `steps`
 * days from every origin fitEnd, fitEnd + every, … (as long as the window fits), and average
 * the absolute error separately for each horizon h.
 */
export function horizonErrors(
	spec: FeatureSpec,
	y: ArrayLike<number>,
	start: string,
	fitEnd: number,
	steps: number,
	every = 7
): { recursive: number[]; direct: number[]; origins: number } {
	const rec = fitModel('linear', spec, y, start, fitEnd);
	const dir = fitDirect(spec, y, start, fitEnd, steps);
	const recursive = new Array<number>(steps).fill(0);
	const direct = new Array<number>(steps).fill(0);
	let origins = 0;
	for (let o = fitEnd; o + steps <= y.length; o += every) {
		origins++;
		const r = recursiveForecast(Array.from(y).slice(0, o), start, steps, spec, rec.predict);
		const d = forecastDirect(dir, spec, y, start, o);
		for (let h = 0; h < steps; h++) {
			recursive[h] += Math.abs(r[h] - y[o + h]);
			direct[h] += Math.abs(d[h] - y[o + h]);
		}
	}
	return {
		recursive: recursive.map((v) => v / origins),
		direct: direct.map((v) => v / origins),
		origins
	};
}

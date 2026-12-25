import { INGREDIENTS, recipeBaskets } from '#lib/data/deep.ts';
import {
	mapLoss,
	mapPath,
	nearest,
	neighbourProbabilities,
	pairsFromBaskets,
	randomMap,
	type Pair,
	type Point2
} from '#lib/ml/embedding.ts';
import { createRng } from '#lib/ml/rng.ts';

/** The module's fixed setup: 12 ingredients, 114 dishes, a 2-D map, Adam with learning rate 0.05, 200 steps. */
export const N = INGREDIENTS.length;
export const STEPS = 200;
export const LEARNING_RATE = 0.05;
export const START_SEED = 4;
/** The map shows −MAP … MAP on both axes. */
export const MAP = 2.5;
export const NEIGHBOURS = 3;

export const NAMES = {
	en: [
		'Flour',
		'Sugar',
		'Butter',
		'Egg',
		'Milk',
		'Oats',
		'Honey',
		'Lettuce',
		'Tomato',
		'Cucumber',
		'Olive oil',
		'Cheese'
	],
	de: [
		'Mehl',
		'Zucker',
		'Butter',
		'Ei',
		'Milch',
		'Haferflocken',
		'Honig',
		'Salat',
		'Tomate',
		'Gurke',
		'Olivenöl',
		'Käse'
	]
} as const;

export const baskets = recipeBaskets;
export const pairs: Pair[] = pairsFromBaskets(baskets);

/** counts[a][b]: in how many ordered pairs b is the partner of a. */
export const counts: number[][] = Array.from({ length: N }, () => new Array<number>(N).fill(0));
for (const [a, b] of pairs) counts[a][b]++;
/** How often each ingredient is a first member of a pair (= partners seen for it). */
export const totals = counts.map((r) => r.reduce((s, v) => s + v, 0));

/** The observed share of each partner of `a` among all partners seen for `a`. */
export const observedShare = (a: number): number[] => counts[a].map((c) => c / totals[a]);

/**
 * The start of your map: a circle of radius 1.5, ingredients in an order that mixes the kinds
 * (baking, breakfast and salad alternate), so the start is not already solved.
 */
export const CIRCLE_ORDER = [0, 7, 5, 8, 1, 9, 6, 10, 2, 11, 4, 3];
export const circleStart = (): Point2[] => {
	const map: Point2[] = new Array<Point2>(N);
	CIRCLE_ORDER.forEach((ingredient, k) => {
		const t = (2 * Math.PI * k) / N;
		map[ingredient] = [
			Number((1.5 * Math.cos(t)).toFixed(3)),
			Number((1.5 * Math.sin(t)).toFixed(3))
		];
	});
	return map;
};

/** The random start of the algorithm: the embedding layer's initial weights (normal, sd 0.1). */
export const algorithmStart: Point2[] = randomMap(N, createRng(START_SEED));

let cached: Point2[][] | undefined;
/** Every map from the random start to step 200 (computed once, on first use). */
export function learnedPath(): Point2[][] {
	cached ??= mapPath(algorithmStart, pairs, { kind: 'adam', learningRate: LEARNING_RATE }, STEPS);
	return cached;
}
let cachedLoss: number[] | undefined;
export const pathLoss = (): number[] =>
	(cachedLoss ??= learnedPath().map((m) => mapLoss(m, pairs)));

export const loss = (map: readonly Point2[]) => mapLoss(map, pairs);
/** Guessing the partner uniformly among the other 11 ingredients. */
export const UNIFORM_LOSS = Math.log(N - 1);

export const nearestOf = (map: readonly Point2[], a: number, k = NEIGHBOURS) =>
	nearest(map, a).slice(0, k);
export const predicted = (map: readonly Point2[], a: number) => neighbourProbabilities(map, a);

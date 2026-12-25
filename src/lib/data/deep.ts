import { createRng } from '#lib/ml/rng.ts';
import type { LabeledPoint } from '#lib/ml/types.ts';

/**
 * Datasets for the deep-learning chapter.
 *
 * Tidal flat: spots on a mudflat, x1 = along the shore and x2 = inland, both in hundreds of metres
 * (two decimals). Label 1 = flooded at high tide, 0 = stays dry. The high-water line wiggles,
 * x2 = 0.5 + 0.35·sin(2.2·x1), and is not sharp: P(dry) = σ(4 · (x2 − line)), so spots near the
 * line go either way. Sixty spots are too few for a 2-24-24-1 network, which learns the noise
 * after a few dozen epochs: the chapter's overfitting example.
 */
export const tideLine = (x1: number) => 0.5 + 0.35 * Math.sin(2.2 * x1);
export const TIDE_SHARPNESS = 4;

export function tidalFlat(seed: number, n: number): LabeledPoint[] {
	const rng = createRng(seed);
	return Array.from({ length: n }, () => {
		const x1 = Number((rng.next() * 3 - 1.5).toFixed(2));
		const x2 = Number((rng.next() * 2 - 0.5).toFixed(2));
		const pDry = 1 / (1 + Math.exp(-TIDE_SHARPNESS * (x2 - tideLine(x1))));
		return { x1, x2, label: rng.next() < pDry ? 0 : 1 };
	});
}

/** 60 spots to train on and 200 to validate on. */
export const tidalTrain = tidalFlat(11, 60);
export const tidalVal = tidalFlat(111, 200);

export const TIDAL_BOUNDS: [[number, number], [number, number]] = [
	[-1.5, 1.5],
	[-0.5, 1.5]
];

/**
 * Recipes: which of 12 ingredients appear together. Three kinds of dish (baking 40 %, breakfast
 * 30 %, salad 30 %), each with its own ingredients; every ingredient of the kind goes in with
 * probability 0.6. Egg, milk and sugar belong to two kinds and bridge them. Dishes with fewer than
 * two ingredients are dropped. Names are ids; the module translates them.
 */
export const INGREDIENTS = [
	'flour',
	'sugar',
	'butter',
	'egg',
	'milk',
	'oats',
	'honey',
	'lettuce',
	'tomato',
	'cucumber',
	'olive-oil',
	'cheese'
] as const;
export type Ingredient = (typeof INGREDIENTS)[number];

export const DISH_KINDS: {
	kind: 'baking' | 'breakfast' | 'salad';
	share: number;
	items: Ingredient[];
}[] = [
	{ kind: 'baking', share: 0.4, items: ['flour', 'sugar', 'butter', 'egg', 'milk'] },
	{ kind: 'breakfast', share: 0.3, items: ['oats', 'milk', 'honey', 'egg', 'sugar'] },
	{
		kind: 'salad',
		share: 0.3,
		items: ['lettuce', 'tomato', 'cucumber', 'olive-oil', 'cheese', 'egg']
	}
];

export function recipes(seed = 21, n = 120): number[][] {
	const rng = createRng(seed);
	const out: number[][] = [];
	for (let r = 0; r < n; r++) {
		let u = rng.next();
		let dish = DISH_KINDS[DISH_KINDS.length - 1];
		for (const d of DISH_KINDS) {
			if (u < d.share) {
				dish = d;
				break;
			}
			u -= d.share;
		}
		const chosen = dish.items.filter(() => rng.next() < 0.6);
		if (chosen.length >= 2) out.push(chosen.map((i) => INGREDIENTS.indexOf(i)));
	}
	return out;
}

/** 114 of the 120 drawn dishes have at least two ingredients (1070 ordered pairs). */
export const recipeBaskets = recipes();

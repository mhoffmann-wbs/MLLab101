import { createRng } from '#lib/ml/rng.ts';

/**
 * Parts from a production line, each with a defect score (0–1) that a quality model gave it,
 * and whether the part really was defective (label 1). 80 good parts, 20 defective ones:
 * the classes overlap and are imbalanced, so accuracy alone is misleading.
 */
export interface Inspection {
	score: number;
	label: number;
}

export function inspections(seed = 12): Inspection[] {
	const rng = createRng(seed);
	const round = (v: number) => Math.min(0.99, Math.max(0.01, Number(v.toFixed(2))));
	const good = Array.from({ length: 80 }, () => ({ score: round(rng.beta(2, 5)), label: 0 }));
	const bad = Array.from({ length: 20 }, () => ({ score: round(rng.beta(5, 2.2)), label: 1 }));
	// Interleave deterministically so the list does not read class by class
	const all = [...good, ...bad];
	for (let i = all.length - 1; i > 0; i--) {
		const j = Math.floor(rng.next() * (i + 1));
		[all[i], all[j]] = [all[j], all[i]];
	}
	return all;
}

/** Shifted 14×14 digits: the test set of the "shifted" example and the augmented training set. */
import { DIGIT_SIDE } from '#lib/data/digits.ts';

export type Direction = 'right' | 'left' | 'down' | 'up';
/** Test digit i moves towards `DIRECTIONS[i % 4]`; the augmented set appends the four in this order. */
export const DIRECTIONS: readonly Direction[] = ['right', 'left', 'down', 'up'];
/** How many pixels a shifted digit moves. */
export const SHIFT = 1;
const STEP: Record<Direction, [number, number]> = {
	right: [0, 1],
	left: [0, -1],
	down: [1, 0],
	up: [-1, 0]
};

/**
 * Moves a square picture (row by row) `by` pixels; the pixels pushed over the edge are lost, the new ones are 0.
 */
export function shiftDigit(
	pixels: readonly number[],
	dir: Direction,
	by = SHIFT,
	side = DIGIT_SIDE
): number[] {
	const [dr, dc] = STEP[dir].map((s) => s * by);
	const out = Array<number>(side * side).fill(0);
	for (let r = 0; r < side; r++) {
		for (let c = 0; c < side; c++) {
			const sr = r - dr;
			const sc = c - dc;
			if (sr >= 0 && sr < side && sc >= 0 && sc < side) out[r * side + c] = pixels[sr * side + sc];
		}
	}
	return out;
}

/** The test digits of the shifted example: digit i moves towards `DIRECTIONS[i % 4]`. */
export const shiftTestSet = (images: readonly (readonly number[])[], by = SHIFT) =>
	images.map((p, i) => shiftDigit(p, DIRECTIONS[i % 4], by));

/** The training digits followed by four shifted copies, one block per direction (480 → 2400 rows). */
export const augment = (images: readonly (readonly number[])[], by = SHIFT) => [
	...images.map((p) => [...p]),
	...DIRECTIONS.flatMap((d) => images.map((p) => shiftDigit(p, d, by)))
];

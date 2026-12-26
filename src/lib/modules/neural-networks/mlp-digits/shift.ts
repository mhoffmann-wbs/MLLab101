/** One-pixel shifts of 8×8 digits: the test set of the "shifted" example and the augmented training set. */

export type Direction = 'right' | 'left' | 'down' | 'up';
/** Test digit i moves one pixel towards `DIRECTIONS[i % 4]`; the augmented set appends the four in this order. */
export const DIRECTIONS: readonly Direction[] = ['right', 'left', 'down', 'up'];
const STEP: Record<Direction, [number, number]> = {
	right: [0, 1],
	left: [0, -1],
	down: [1, 0],
	up: [-1, 0]
};

/** Moves the 64 pixels (row by row) one pixel; the pixels pushed over the edge are lost, the new ones are 0. */
export function shiftDigit(pixels: readonly number[], dir: Direction): number[] {
	const [dr, dc] = STEP[dir];
	const out = Array<number>(64).fill(0);
	for (let r = 0; r < 8; r++) {
		for (let c = 0; c < 8; c++) {
			const sr = r - dr;
			const sc = c - dc;
			if (sr >= 0 && sr < 8 && sc >= 0 && sc < 8) out[r * 8 + c] = pixels[sr * 8 + sc];
		}
	}
	return out;
}

/** The test digits of the shifted example: digit i moves towards `DIRECTIONS[i % 4]`. */
export const shiftTestSet = (images: readonly (readonly number[])[]) =>
	images.map((p, i) => shiftDigit(p, DIRECTIONS[i % 4]));

/** The training digits followed by four shifted copies, one block per direction (480 → 2400 rows). */
export const augment = (images: readonly (readonly number[])[]) => [
	...images.map((p) => [...p]),
	...DIRECTIONS.flatMap((d) => images.map((p) => shiftDigit(p, d)))
];

/** Side length of a digit image in pixels. */
export const DIGIT_SIDE = 14;
/** Pixels per digit image (14 × 14 = 196). */
export const DIGIT_PIXELS = DIGIT_SIDE * DIGIT_SIDE;

/** 14×14 greyscale digit (196 values 0–16, row by row) with its label 0–9. */
export interface Digit {
	pixels: number[];
	label: number;
}

/**
 * A balanced subset (60 per digit) of MNIST, shrunk from 28×28 to 14×14 and rounded to 0–16, made by
 * `scripts/gen_digits.py`. Loaded lazily so only the digit modules download it.
 */
export async function loadDigits(): Promise<Digit[]> {
	const { default: d } = await import('./digits.json');
	return d.images.map((pixels, i) => ({ pixels, label: d.labels[i] }));
}

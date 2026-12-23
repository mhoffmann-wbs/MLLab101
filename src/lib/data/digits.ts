/** 8×8 greyscale digit (64 values 0–16, row by row) with its label 0–9. */
export interface Digit {
	pixels: number[];
	label: number;
}

/**
 * A balanced subset (60 per digit) of scikit-learn's digits dataset, made by
 * `scripts/gen_digits.py`. Loaded lazily so only the neural-network modules download it.
 */
export async function loadDigits(): Promise<Digit[]> {
	const { default: d } = await import('./digits.json');
	return d.images.map((pixels, i) => ({ pixels, label: d.labels[i] }));
}

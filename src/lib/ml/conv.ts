/**
 * The building blocks of a convolutional layer on a single-channel image (rows of numbers).
 * Like every CNN library, "convolution" here is cross-correlation: the kernel slides over the
 * image unflipped, and each output is Σ kernel[u][v] · image[r + u][c + v]. Matches
 * `scipy.signal.correlate2d` with mode 'valid' (no padding) or 'same' (zero padding).
 */
export type Grid = number[][];
export type Padding = 'valid' | 'same';

/** 64 values row by row → 8×8 grid (any square length). */
export function toGrid(pixels: readonly number[], width = Math.round(Math.sqrt(pixels.length))) {
	return Array.from({ length: pixels.length / width }, (_, r) =>
		pixels.slice(r * width, (r + 1) * width)
	);
}

export function correlate2d(image: Grid, kernel: Grid, padding: Padding = 'valid'): Grid {
	const [H, W] = [image.length, image[0]?.length ?? 0];
	const [kh, kw] = [kernel.length, kernel[0]?.length ?? 0];
	// scipy's 'same' centres the kernel: offset ⌊(k − 1) / 2⌋ before the first pixel
	const [pr, pc] =
		padding === 'same' ? [Math.floor((kh - 1) / 2), Math.floor((kw - 1) / 2)] : [0, 0];
	const [oh, ow] = padding === 'same' ? [H, W] : [H - kh + 1, W - kw + 1];
	const out: Grid = [];
	for (let r = 0; r < oh; r++) {
		const row: number[] = [];
		for (let c = 0; c < ow; c++) {
			let s = 0;
			for (let u = 0; u < kh; u++) {
				const ir = r + u - pr;
				if (ir < 0 || ir >= H) continue;
				for (let v = 0; v < kw; v++) {
					const ic = c + v - pc;
					if (ic >= 0 && ic < W) s += kernel[u][v] * image[ir][ic];
				}
			}
			row.push(s);
		}
		out.push(row);
	}
	return out;
}

export const reluGrid = (g: Grid): Grid => g.map((row) => row.map((v) => (v > 0 ? v : 0)));

/** Non-overlapping size×size max pooling; a leftover border row/column is dropped. */
export function maxPool(g: Grid, size = 2): Grid {
	const oh = Math.floor(g.length / size);
	const ow = Math.floor((g[0]?.length ?? 0) / size);
	return Array.from({ length: oh }, (_, r) =>
		Array.from({ length: ow }, (_, c) => {
			let m = -Infinity;
			for (let u = 0; u < size; u++)
				for (let v = 0; v < size; v++) m = Math.max(m, g[r * size + u][c * size + v]);
			return m;
		})
	);
}

import { lstsq } from './linalg.ts';
import { optimizePath, type OptimizerConfig } from './optimizers.ts';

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

/** Every k×k window of a 'valid' correlation, flattened row by row (one row per output pixel). */
export function patches(image: Grid, k = 3): number[][] {
	const out: number[][] = [];
	for (let r = 0; r + k <= image.length; r++)
		for (let c = 0; c + k <= image[0].length; c++) {
			const p: number[] = [];
			for (let u = 0; u < k; u++) for (let v = 0; v < k; v++) p.push(image[r + u][c + v]);
			out.push(p);
		}
	return out;
}

const flatKernel = (kernel: Grid) => kernel.flat();
const toKernel = (v: readonly number[], k: number) =>
	Array.from({ length: k }, (_, r) => v.slice(r * k, (r + 1) * k));

/**
 * Mean squared error between correlate2d(image, kernel, 'valid') and the target maps, over all
 * images and output pixels: how well a kernel reproduces a feature map.
 */
export function kernelMse(images: Grid[], targets: Grid[], kernel: Grid): number {
	let s = 0;
	let n = 0;
	images.forEach((img, i) => {
		const map = correlate2d(img, kernel, 'valid');
		map.forEach((row, r) =>
			row.forEach((v, c) => {
				s += (v - targets[i][r][c]) ** 2;
				n++;
			})
		);
	});
	return n ? s / n : 0;
}

/** Gradient of `kernelMse` with respect to the kernel weights (same shape as the kernel). */
export function kernelMseGradient(images: Grid[], targets: Grid[], kernel: Grid): Grid {
	const k = kernel.length;
	const w = flatKernel(kernel);
	const g = new Array<number>(w.length).fill(0);
	let n = 0;
	images.forEach((img, i) => {
		const t = targets[i].flat();
		patches(img, k).forEach((p, j) => {
			let pred = 0;
			for (let q = 0; q < p.length; q++) pred += w[q] * p[q];
			const e = pred - t[j];
			for (let q = 0; q < p.length; q++) g[q] += 2 * e * p[q];
			n++;
		});
	});
	return toKernel(
		g.map((v) => v / n),
		k
	);
}

/**
 * The kernel that reproduces the targets best in the least-squares sense: linear regression of
 * the target pixels on the image windows. A target made by some kernel gives that kernel back.
 */
export function fitKernel(images: Grid[], targets: Grid[], k = 3): Grid {
	const A = images.flatMap((img) => patches(img, k));
	const b = targets.flatMap((t) => t.flat());
	return toKernel(lstsq(A, b), k);
}

/** Gradient-descent steps on `kernelMse` from `start` with the given optimiser. */
export function kernelPath(
	images: Grid[],
	targets: Grid[],
	start: Grid,
	optimizer: OptimizerConfig,
	steps: number
): Grid[] {
	const k = start.length;
	return optimizePath(
		optimizer,
		(v) => kernelMseGradient(images, targets, toKernel(v, k)).flat(),
		flatKernel(start),
		steps
	).map((v) => toKernel(v, k));
}

/**
 * Two layers in miniature: several kernels, each followed by ReLU, and a second layer that adds
 * the rectified maps with weight 1 ('valid' padding): out = Σ_k ReLU(correlate2d(image, K_k)).
 * One kernel with ReLU sees only one sign of a pattern; two kernels of opposite sign give |K ⋆ x|.
 */
export function sumOfRelus(image: Grid, kernels: Grid[]): Grid {
	const maps = kernels.map((k) => reluGrid(correlate2d(image, k, 'valid')));
	return maps[0].map((row, r) => row.map((_, c) => maps.reduce((s, m) => s + m[r][c], 0)));
}

/** Mean squared error of `sumOfRelus` to the target maps, over all images and output pixels. */
export function sumOfRelusMse(images: Grid[], targets: Grid[], kernels: Grid[]): number {
	let s = 0;
	let n = 0;
	images.forEach((img, i) =>
		sumOfRelus(img, kernels).forEach((row, r) =>
			row.forEach((v, c) => {
				s += (v - targets[i][r][c]) ** 2;
				n++;
			})
		)
	);
	return n ? s / n : 0;
}

/**
 * Gradient of `sumOfRelusMse` with respect to every kernel weight. ReLU passes the gradient where
 * its input is positive and blocks it elsewhere (derivative 0 at 0, as in PyTorch).
 */
export function sumOfRelusGradient(images: Grid[], targets: Grid[], kernels: Grid[]): Grid[] {
	const k = kernels[0].length;
	const ws = kernels.map(flatKernel);
	const gs = ws.map((w) => new Array<number>(w.length).fill(0));
	let n = 0;
	images.forEach((img, i) => {
		const t = targets[i].flat();
		patches(img, k).forEach((p, j) => {
			const z = ws.map((w) => w.reduce((s, wq, q) => s + wq * p[q], 0));
			const e = z.reduce((s, zk) => s + (zk > 0 ? zk : 0), 0) - t[j];
			z.forEach((zk, m) => {
				if (zk > 0) for (let q = 0; q < p.length; q++) gs[m][q] += 2 * e * p[q];
			});
			n++;
		});
	});
	return gs.map((g) =>
		toKernel(
			g.map((v) => v / n),
			k
		)
	);
}

/** Optimiser steps on `sumOfRelusMse` for all kernels at once, from `start`. */
export function sumOfRelusPath(
	images: Grid[],
	targets: Grid[],
	start: Grid[],
	optimizer: OptimizerConfig,
	steps: number
): Grid[][] {
	const k = start[0].length;
	const size = k * k;
	const split = (v: readonly number[]) =>
		start.map((_, m) => toKernel(v.slice(m * size, (m + 1) * size), k));
	return optimizePath(
		optimizer,
		(v) => sumOfRelusGradient(images, targets, split(v)).flatMap((g) => g.flat()),
		start.flatMap(flatKernel),
		steps
	).map(split);
}

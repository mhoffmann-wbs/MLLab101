import { createRng, type Rng } from '#lib/ml/rng.ts';

/**
 * Point clouds of easy-to-recognise shapes for the clustering playground, all inside the square
 * 0…10 × 0…10. Each point knows which part of the shape it belongs to (`truth`), so a clustering
 * can be scored against it; added noise points have truth −1. Coordinates are rounded to two
 * decimals so that the Python snippet can list them exactly.
 */
export type ShapeId =
	'blobs' | 'smiley' | 'moons' | 'rings' | 'circles' | 'bars' | 'stretched' | 'uniform' | 'custom';

export const SHAPE_IDS: ShapeId[] = [
	'blobs',
	'smiley',
	'moons',
	'rings',
	'circles',
	'bars',
	'stretched',
	'uniform',
	'custom'
];

export const SHAPE_MIN = 0;
export const SHAPE_MAX = 10;
/** Blob spreads (standard deviation) for the 1…5 spread setting. */
export const BLOB_SPREADS = [0.25, 0.45, 0.7, 1.0, 1.4];
export const BLOB_MAX = 6;
export const NOISE_MAX = 50;

export interface ShapeData {
	X: number[][];
	/** Part of the shape per point; −1 = added noise. `null` when the shape has no parts. */
	truth: number[] | null;
	/** Number of parts (noise not counted); 0 when there is no truth. */
	parts: number;
}

export interface ShapeOptions {
	/** Blobs: how many (1…6). */
	blobCount?: number;
	/** Blobs: spread setting 1…5 (see `BLOB_SPREADS`). */
	blobSpread?: number;
	/** Extra uniform noise, in percent of the shape's own points (0…50). */
	noise?: number;
	/** Custom: the points you drew. */
	custom?: number[][];
}

const round = (v: number) => Number(Math.min(9.9, Math.max(0.1, v)).toFixed(2));

type Part = [number, number][];

function gaussian(rng: Rng, n: number, cx: number, cy: number, sd: number): Part {
	return Array.from({ length: n }, () => [rng.normal(cx, sd), rng.normal(cy, sd)]);
}

/** Points along a circular arc (angles in radians, evenly spread with jitter) with radial jitter. */
function arc(
	rng: Rng,
	n: number,
	cx: number,
	cy: number,
	r: number,
	from: number,
	to: number,
	jitter: number
): Part {
	return Array.from({ length: n }, (_, i) => {
		const t = from + ((i + rng.next()) / n) * (to - from);
		const rr = r + rng.normal(0, jitter);
		return [cx + rr * Math.cos(t), cy + rr * Math.sin(t)];
	});
}

/** Uniform points in a disc. */
function disc(rng: Rng, n: number, cx: number, cy: number, r: number): Part {
	return Array.from({ length: n }, () => {
		const t = rng.next() * 2 * Math.PI;
		const rr = r * Math.sqrt(rng.next());
		return [cx + rr * Math.cos(t), cy + rr * Math.sin(t)];
	});
}

function rect(rng: Rng, n: number, x0: number, x1: number, y0: number, y1: number): Part {
	return Array.from({ length: n }, () => [
		x0 + rng.next() * (x1 - x0),
		y0 + rng.next() * (y1 - y0)
	]);
}

/** Centres of `count` blobs: one in the middle, or evenly on a circle starting at the top. */
export function blobCenters(count: number): [number, number][] {
	if (count <= 1) return [[5, 5]];
	return Array.from({ length: count }, (_, i) => {
		const t = Math.PI / 2 + (2 * Math.PI * i) / count;
		return [5 + 3 * Math.cos(t), 5 + 3 * Math.sin(t)];
	});
}

function parts(id: ShapeId, o: ShapeOptions): Part[] {
	switch (id) {
		case 'blobs': {
			const rng = createRng(101);
			const sd = BLOB_SPREADS[(o.blobSpread ?? 2) - 1];
			return blobCenters(o.blobCount ?? 3).map(([cx, cy]) => gaussian(rng, 50, cx, cy, sd));
		}
		case 'smiley': {
			const rng = createRng(102);
			return [
				arc(rng, 150, 5, 5, 4.2, 0, 2 * Math.PI, 0.12),
				gaussian(rng, 25, 3.5, 6.6, 0.3),
				gaussian(rng, 25, 6.5, 6.6, 0.3),
				arc(rng, 60, 5, 5.3, 2.3, (200 * Math.PI) / 180, (340 * Math.PI) / 180, 0.12)
			];
		}
		case 'moons': {
			// sklearn's make_moons, stretched by 2.33 to fill the square
			const rng = createRng(103);
			const s = 2.33;
			const moon = (inner: boolean): Part =>
				Array.from({ length: 100 }, () => {
					const t = rng.next() * Math.PI;
					const x = inner ? 1 - Math.cos(t) : Math.cos(t);
					const y = inner ? 0.5 - Math.sin(t) : Math.sin(t);
					return [
						1.5 + (x + 1) * s + rng.normal(0, 0.15),
						3.25 + (y + 0.5) * s + rng.normal(0, 0.15)
					];
				});
			return [moon(false), moon(true)];
		}
		case 'rings': {
			const rng = createRng(104);
			return [
				arc(rng, 150, 5, 5, 4, 0, 2 * Math.PI, 0.15),
				arc(rng, 80, 5, 5, 1.6, 0, 2 * Math.PI, 0.15)
			];
		}
		case 'circles': {
			// Seven touching discs: one in the middle, six around it
			const rng = createRng(105);
			const centers: [number, number][] = [[5, 5]];
			for (let i = 0; i < 6; i++) {
				const t = (Math.PI / 3) * i + Math.PI / 6;
				centers.push([5 + 2.9 * Math.cos(t), 5 + 2.9 * Math.sin(t)]);
			}
			return centers.map(([cx, cy]) => disc(rng, 40, cx, cy, 1.4));
		}
		case 'bars': {
			// Three bars side by side: sparse, dense, sparse
			const rng = createRng(106);
			return [
				rect(rng, 40, 0.8, 3.6, 3, 7),
				rect(rng, 160, 3.8, 6.2, 3, 7),
				rect(rng, 40, 6.4, 9.2, 3, 7)
			];
		}
		case 'stretched': {
			// Three long, thin, parallel clouds (sheared blobs)
			const rng = createRng(107);
			const a = Math.PI / 6;
			const [ux, uy] = [Math.cos(a), Math.sin(a)];
			const [vx, vy] = [-uy, ux];
			return [-1.7, 0, 1.7].map((off, i) =>
				Array.from({ length: 70 }, (): [number, number] => {
					const s = rng.normal(0, 1.3) + (i - 1) * 0.6;
					const w = rng.normal(0, 0.25);
					return [5 + s * ux + (off + w) * vx, 5 + s * uy + (off + w) * vy];
				})
			);
		}
		case 'uniform': {
			const rng = createRng(108);
			return [rect(rng, 250, 0.3, 9.7, 0.3, 9.7)];
		}
		case 'custom':
			return [(o.custom ?? []).map(([x, y]) => [x, y] as [number, number])];
	}
}

/** Shapes whose points have no parts to recover (scored by silhouette instead). */
export const hasTruth = (id: ShapeId) => id !== 'uniform' && id !== 'custom';

export function makeShape(id: ShapeId, options: ShapeOptions = {}): ShapeData {
	const ps = parts(id, options);
	const X: number[][] = [];
	const truth: number[] = [];
	ps.forEach((part, g) =>
		part.forEach(([x, y]) => {
			X.push([round(x), round(y)]);
			truth.push(g);
		})
	);
	const nNoise = Math.round((X.length * Math.min(NOISE_MAX, options.noise ?? 0)) / 100);
	const rng = createRng(999);
	for (let i = 0; i < nNoise; i++) {
		X.push([round(0.2 + rng.next() * 9.6), round(0.2 + rng.next() * 9.6)]);
		truth.push(-1);
	}
	const withTruth = hasTruth(id);
	return {
		X,
		truth: withTruth ? truth : null,
		parts: withTruth ? ps.length : 0
	};
}

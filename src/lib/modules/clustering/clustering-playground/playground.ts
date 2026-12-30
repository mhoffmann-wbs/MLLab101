import { BLOB_MAX, NOISE_MAX, SHAPE_IDS, type ShapeId } from '#lib/data/shapes.ts';
import { birch } from '#lib/ml/birch.ts';
import { dbscan, type PointKind } from '#lib/ml/dbscan.ts';
import { covEllipse, fitGmm, predictComponent, type Mixture } from '#lib/ml/gmm.ts';
import { cutTree, linkage, type Linkage, type Merge } from '#lib/ml/hierarchical.ts';
import { adjustedRandIndex, fitKMeans, silhouette } from '#lib/ml/kmeans.ts';
import type { Matrix } from '#lib/ml/linalg.ts';
import { meanShift, type SeedClimb } from '#lib/ml/meanShift.ts';
import {
	embeddingRows,
	knnAffinity,
	spectralEmbedding,
	type SpectralEmbedding
} from '#lib/ml/spectral.ts';

/** The seven clustering models of the playground, in display order. */
export type ModelId =
	'kmeans' | 'dbscan' | 'hierarchical' | 'gmm' | 'meanshift' | 'spectral' | 'birch';
export const MODEL_IDS: ModelId[] = [
	'kmeans',
	'dbscan',
	'hierarchical',
	'gmm',
	'meanshift',
	'spectral',
	'birch'
];
export type View = 'compare' | ModelId;

export const MODEL_NAMES: Record<ModelId, { en: string; de: string }> = {
	kmeans: { en: 'K-Means', de: 'K-Means' },
	dbscan: { en: 'DBSCAN', de: 'DBSCAN' },
	hierarchical: { en: 'Hierarchical', de: 'Hierarchisch' },
	gmm: { en: 'Gaussian mixture', de: 'Gaußsche Mischung' },
	meanshift: { en: 'Mean shift', de: 'Mean Shift' },
	spectral: { en: 'Spectral', de: 'Spektral' },
	birch: { en: 'BIRCH', de: 'BIRCH' }
};

/** The shared settings: every model reads the ones it needs. */
export interface Settings {
	/** Number of clusters: K-Means, hierarchical, Gaussian mixture, spectral. */
	k: number;
	/** DBSCAN radius and core threshold. */
	eps: number;
	minSamples: number;
	/** Mean shift window radius. */
	bandwidth: number;
	linkage: Linkage;
	/** Spectral: neighbours per point in the similarity graph. */
	nNeighbors: number;
	/** BIRCH: largest radius of a summary (subcluster). */
	threshold: number;
}

/** BIRCH's branching factor: sklearn's default, fixed in the playground. */
export const BIRCH_BRANCHING = 50;

export const K_MAX = 8;
export const LINKAGES: Linkage[] = ['single', 'complete', 'average', 'ward'];

/** Starting settings per shape: reasonable, not tuned to make every model win. */
export const PRESETS: Record<ShapeId, Settings> = {
	blobs: {
		k: 3,
		eps: 0.6,
		minSamples: 5,
		bandwidth: 1.2,
		linkage: 'ward',
		nNeighbors: 10,
		threshold: 0.5
	},
	smiley: {
		k: 4,
		eps: 0.6,
		minSamples: 5,
		bandwidth: 1.2,
		linkage: 'single',
		nNeighbors: 10,
		threshold: 0.5
	},
	moons: {
		k: 2,
		eps: 0.6,
		minSamples: 5,
		bandwidth: 1.2,
		linkage: 'single',
		nNeighbors: 10,
		threshold: 0.5
	},
	rings: {
		k: 2,
		eps: 0.6,
		minSamples: 5,
		bandwidth: 1.5,
		linkage: 'single',
		nNeighbors: 10,
		threshold: 0.5
	},
	circles: {
		k: 7,
		eps: 0.5,
		minSamples: 4,
		bandwidth: 1.5,
		linkage: 'ward',
		nNeighbors: 8,
		threshold: 0.5
	},
	bars: {
		k: 3,
		eps: 0.5,
		minSamples: 5,
		bandwidth: 1.5,
		linkage: 'ward',
		nNeighbors: 10,
		threshold: 0.5
	},
	stretched: {
		k: 3,
		eps: 0.7,
		minSamples: 5,
		bandwidth: 1.2,
		linkage: 'ward',
		nNeighbors: 10,
		threshold: 0.5
	},
	uniform: {
		k: 3,
		eps: 0.6,
		minSamples: 5,
		bandwidth: 1.5,
		linkage: 'ward',
		nNeighbors: 10,
		threshold: 0.5
	},
	custom: {
		k: 3,
		eps: 0.6,
		minSamples: 4,
		bandwidth: 1.2,
		linkage: 'ward',
		nNeighbors: 8,
		threshold: 0.5
	}
};

/** What each model returns; `labels` is −1 for DBSCAN noise. */
export type ModelResult =
	| { model: 'kmeans'; labels: number[]; centroids: Matrix; inertia: number }
	| { model: 'dbscan'; labels: number[]; kinds: PointKind[] }
	| { model: 'hierarchical'; labels: number[]; merges: Merge[] }
	| { model: 'gmm'; labels: number[]; mixture: Mixture; ellipses: Ellipse[] }
	| { model: 'meanshift'; labels: number[]; centers: Matrix; climbs: SeedClimb[] }
	| { model: 'spectral'; labels: number[]; rows: Matrix; values: number[]; affinity: Matrix }
	| {
			model: 'birch';
			labels: number[];
			/** Leaf entries (summaries) in sklearn's order, with their group after the global step. */
			summaries: { centre: number[]; radius: number; n: number }[];
			centreLabels: number[];
			/** Levels of the CF tree. */
			height: number;
	  };

export interface Ellipse {
	cx: number;
	cy: number;
	rx: number;
	ry: number;
	angle: number;
}

export const ellipseOf = (g: Mixture[number]): Ellipse => ({
	cx: g.mean[0],
	cy: g.mean[1],
	...covEllipse(g.cov)
});

/**
 * Results are cached per dataset (the X array itself) and per relevant setting, so moving one
 * slider only refits the models that use it.
 */
const caches = new WeakMap<Matrix, Map<string, unknown>>();
export function cached<T>(X: Matrix, key: string, compute: () => T): T {
	let m = caches.get(X);
	if (!m) caches.set(X, (m = new Map()));
	if (!m.has(key)) m.set(key, compute());
	return m.get(key) as T;
}

export const SPECTRAL_COMPONENTS = K_MAX;

/** The spectral embedding with up to `K_MAX` components; slice it for a given k. */
export function spectralFor(X: Matrix, nNeighbors: number) {
	return cached(X, `spec-emb:${nNeighbors}`, () => {
		const affinity = knnAffinity(X, nNeighbors);
		return { affinity, ...spectralEmbedding(affinity, Math.min(SPECTRAL_COMPONENTS, X.length)) };
	});
}

export function spectralRows(emb: SpectralEmbedding, k: number): Matrix {
	return embeddingRows({ values: emb.values.slice(0, k), embedding: emb.embedding.slice(0, k) });
}

export const linkageFor = (X: Matrix, method: Linkage) =>
	cached(X, `link:${method}`, () => linkage(X, method));

export type ResultOf<M extends ModelId> = Extract<ModelResult, { model: M }>;

/** The algorithm's own fit of one model with the shared settings. */
export function runModel<M extends ModelId>(model: M, X: Matrix, s: Settings): ResultOf<M> {
	return fitModel(model, X, s) as ResultOf<M>;
}

function fitModel(model: ModelId, X: Matrix, s: Settings): ModelResult {
	const k = Math.max(1, Math.min(s.k, X.length));
	switch (model) {
		case 'kmeans':
			return cached(X, `km:${k}`, () => {
				const fit = fitKMeans(X, k, { seed: 0, nInit: 10 });
				return { model, labels: fit.labels, centroids: fit.centroids, inertia: fit.inertia };
			});
		case 'dbscan':
			return cached(X, `db:${s.eps}:${s.minSamples}`, () => ({
				model,
				...dbscan(X, s.eps, s.minSamples)
			}));
		case 'hierarchical':
			return cached(X, `hc:${s.linkage}:${k}`, () => {
				const merges = linkageFor(X, s.linkage);
				return { model, labels: cutTree(merges, X.length, k), merges };
			});
		case 'gmm':
			return cached(X, `gmm:${k}`, () => {
				const mixture = fitGmm(X, k, 0);
				return {
					model,
					labels: predictComponent(X, mixture),
					mixture,
					ellipses: mixture.map(ellipseOf)
				};
			});
		case 'meanshift':
			return cached(X, `ms:${s.bandwidth}`, () => {
				const r = meanShift(X, s.bandwidth);
				return { model, labels: r.labels, centers: r.centers, climbs: r.climbs };
			});
		case 'spectral':
			return cached(X, `sp:${s.nNeighbors}:${k}`, () => {
				const emb = spectralFor(X, s.nNeighbors);
				const rows = spectralRows(emb, k);
				const { labels } = fitKMeans(rows, k, { seed: 0, nInit: 10 });
				return { model, labels, rows, values: emb.values, affinity: emb.affinity };
			});
		case 'birch':
			return cached(X, `birch:${s.threshold}:${k}`, () => {
				const r = birch(X, { threshold: s.threshold, branchingFactor: BIRCH_BRANCHING, k });
				return {
					model,
					labels: r.labels,
					summaries: r.summaries.map(({ centre, radius, n }) => ({ centre, radius, n })),
					centreLabels: r.centreLabels,
					height: r.tree.height()
				};
			});
	}
}

export interface Score {
	kind: 'ari' | 'silhouette';
	value: number;
}

/**
 * How well a clustering recovers the shape: the adjusted Rand index against the true parts,
 * with the added noise as one more part. Shapes without parts (uniform, your own drawing) get
 * the silhouette instead (DBSCAN noise left out).
 */
export function scoreLabels(X: Matrix, truth: number[] | null, labels: number[]): Score {
	if (truth) {
		const noiseId = Math.max(...truth) + 1;
		return {
			kind: 'ari',
			value: adjustedRandIndex(
				truth.map((t) => (t < 0 ? noiseId : t)),
				labels
			)
		};
	}
	const keep = labels.map((l, i) => (l >= 0 ? i : -1)).filter((i) => i >= 0);
	return {
		kind: 'silhouette',
		value: silhouette(
			keep.map((i) => X[i]),
			keep.map((i) => labels[i])
		)
	};
}

export const clusterColor = (c: number) =>
	c < 0 ? 'var(--ink-2)' : `var(--series-${(c % 8) + 1})`;

export type FitMode = 'manual' | 'model';

/** Everything the URL hash remembers. */
export interface PlaygroundState {
	shape: ShapeId;
	blobCount: number;
	blobSpread: number;
	noise: number;
	view: View;
	/** You or Algorithm, shared by all model views. */
	mode: FitMode;
	settings: Settings;
}

export function defaultState(): PlaygroundState {
	return {
		shape: 'blobs',
		blobCount: 3,
		blobSpread: 2,
		noise: 0,
		view: 'compare',
		mode: 'manual',
		settings: { ...PRESETS.blobs }
	};
}

export function encodeState(s: PlaygroundState): string {
	const p = new URLSearchParams({
		shape: s.shape,
		view: s.view,
		mode: s.mode,
		noise: String(s.noise),
		k: String(s.settings.k),
		eps: String(s.settings.eps),
		min: String(s.settings.minSamples),
		bw: String(s.settings.bandwidth),
		link: s.settings.linkage,
		nn: String(s.settings.nNeighbors)
	});
	if (s.shape === 'blobs') {
		p.set('blobs', String(s.blobCount));
		p.set('spread', String(s.blobSpread));
	}
	return p.toString();
}

const num = (v: string | null, lo: number, hi: number, fallback: number) => {
	const x = Number(v);
	return v !== null && Number.isFinite(x) ? Math.min(hi, Math.max(lo, x)) : fallback;
};

/** Read a hash back; anything missing or invalid falls back to the defaults. */
export function decodeState(hash: string): PlaygroundState {
	const p = new URLSearchParams(hash.replace(/^#/, ''));
	const d = defaultState();
	const shape = SHAPE_IDS.includes(p.get('shape') as ShapeId)
		? (p.get('shape') as ShapeId)
		: d.shape;
	const view = (['compare', ...MODEL_IDS] as View[]).includes(p.get('view') as View)
		? (p.get('view') as View)
		: d.view;
	const base = PRESETS[shape];
	const blobCount = Math.round(num(p.get('blobs'), 1, BLOB_MAX, d.blobCount));
	const link = p.get('link') as Linkage;
	return {
		shape,
		view,
		mode: p.get('mode') === 'model' ? 'model' : 'manual',
		blobCount,
		blobSpread: Math.round(num(p.get('spread'), 1, 5, d.blobSpread)),
		noise: Math.round(num(p.get('noise'), 0, NOISE_MAX, 0)),
		settings: {
			k: Math.round(num(p.get('k'), 1, K_MAX, shape === 'blobs' ? blobCount : base.k)),
			eps: num(p.get('eps'), 0.1, 2, base.eps),
			minSamples: Math.round(num(p.get('min'), 2, 20, base.minSamples)),
			bandwidth: num(p.get('bw'), 0.3, 4, base.bandwidth),
			linkage: LINKAGES.includes(link) ? link : base.linkage,
			nNeighbors: Math.round(num(p.get('nn'), 3, 30, base.nNeighbors)),
			threshold: num(p.get('t'), 0.1, 2, base.threshold)
		}
	};
}

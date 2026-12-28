import { eigSym } from './eigen.ts';
import { fitKMeans, sqDistance } from './kmeans.ts';
import type { Matrix } from './linalg.ts';

/**
 * Spectral clustering on a k-nearest-neighbour graph (sklearn
 * `SpectralClustering(affinity='nearest_neighbors', assign_labels='kmeans')`):
 * 1. connect every point with its `nNeighbors` nearest points (itself included) and symmetrise;
 * 2. embed the points with the eigenvectors of the normalised graph Laplacian that belong to the
 *    smallest eigenvalues; points of a well-connected group land on (almost) the same spot;
 * 3. run K-Means on that embedding.
 */

/** Indices of the `k` nearest points of each point, itself first (sklearn `kneighbors`). */
export function nearestNeighbors(X: Matrix, k: number): number[][] {
	return X.map((x, i) =>
		X.map((z, j) => ({ j, d: sqDistance(x, z) }))
			.sort((a, b) => a.d - b.d || (a.j === i ? -1 : b.j === i ? 1 : a.j - b.j))
			.slice(0, k)
			.map((e) => e.j)
	);
}

/**
 * sklearn's affinity: ½(C + Cᵀ) for the connectivity matrix C of the k-nearest-neighbour graph
 * (`kneighbors_graph(include_self=True)`), so a pair counts 1 if both list each other, ½ if only
 * one does.
 */
export function knnAffinity(X: Matrix, nNeighbors: number): Matrix {
	const n = X.length;
	const A = Array.from({ length: n }, () => new Array<number>(n).fill(0));
	nearestNeighbors(X, Math.min(nNeighbors, n)).forEach((hood, i) => {
		for (const j of hood) {
			A[i][j] += 0.5;
			A[j][i] += 0.5;
		}
	});
	return A;
}

/** Edges of the affinity graph (i < j) with their weight, for drawing. */
export function graphEdges(A: Matrix): { i: number; j: number; w: number }[] {
	const out: { i: number; j: number; w: number }[] = [];
	A.forEach((row, i) => {
		for (let j = i + 1; j < row.length; j++) if (row[j] > 0) out.push({ i, j, w: row[j] });
	});
	return out;
}

/** Number of connected components of the affinity graph. */
export function components(A: Matrix): number {
	const n = A.length;
	const seen = new Array<boolean>(n).fill(false);
	let count = 0;
	for (let s = 0; s < n; s++) {
		if (seen[s]) continue;
		count++;
		const stack = [s];
		seen[s] = true;
		while (stack.length) {
			const i = stack.pop()!;
			A[i].forEach((w, j) => {
				if (w > 0 && !seen[j]) {
					seen[j] = true;
					stack.push(j);
				}
			});
		}
	}
	return count;
}

export interface SpectralEmbedding {
	/** The `nComponents` smallest eigenvalues of the normalised Laplacian, ascending. */
	values: number[];
	/** `embedding[c][i]`: coordinate c of point i (u = D^−½·v, signs as in sklearn). */
	embedding: Matrix;
}

/**
 * sklearn's `spectral_embedding(A, drop_first=False)`: eigenvectors v of the normalised
 * Laplacian L = I − D^−½·A·D^−½ (degrees and A without the diagonal) for the smallest
 * eigenvalues, scaled back to u = D^−½·v, and each flipped so that its largest |entry| is positive.
 */
export function spectralEmbedding(A: Matrix, nComponents: number): SpectralEmbedding {
	const n = A.length;
	const deg = A.map((row, i) => row.reduce((s, w, j) => (j === i ? s : s + w), 0));
	const dd = deg.map((d) => Math.sqrt(d));
	const L = A.map((row, i) =>
		row.map((w, j) => (i === j ? 1 : dd[i] && dd[j] ? -w / (dd[i] * dd[j]) : 0))
	);
	const { values, vectors } = eigSym(L);
	const m = Math.min(nComponents, n);
	const embedding = vectors.slice(0, m).map((v) => {
		const u = v.map((x, i) => (dd[i] ? x / dd[i] : 0));
		let big = 0;
		u.forEach((x, i) => {
			if (Math.abs(x) > Math.abs(u[big])) big = i;
		});
		const sign = u[big] < 0 ? -1 : 1;
		return u.map((x) => x * sign);
	});
	return { values: values.slice(0, m), embedding };
}

/** The embedding as one row per point (n × nComponents), the input of the final K-Means. */
export function embeddingRows(e: SpectralEmbedding): Matrix {
	const n = e.embedding[0]?.length ?? 0;
	return Array.from({ length: n }, (_, i) => e.embedding.map((c) => c[i]));
}

export function spectralClustering(
	X: Matrix,
	k: number,
	{
		nNeighbors = 10,
		seed = 0,
		nInit = 10
	}: { nNeighbors?: number; seed?: number; nInit?: number } = {}
) {
	const A = knnAffinity(X, nNeighbors);
	const emb = spectralEmbedding(A, k);
	const rows = embeddingRows(emb);
	const { labels, centroids } = fitKMeans(rows, k, { seed, nInit });
	return { labels, centroids, rows, affinity: A, ...emb };
}

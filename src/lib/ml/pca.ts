import type { Matrix } from './linalg.ts';

/**
 * Principal component analysis (sklearn `PCA`): the directions of largest variance are the
 * eigenvectors of the covariance matrix, sorted by eigenvalue (the explained variance).
 */
export interface PcaModel {
	mean: number[];
	/** Unit-length components, one per row, largest variance first. */
	components: Matrix;
	/** Variance along each component (divides by n − 1, like sklearn). */
	explainedVariance: number[];
	explainedVarianceRatio: number[];
}

/**
 * Eigen-decomposition of a symmetric matrix by cyclic Jacobi rotations. Returns eigenvalues in
 * descending order and the matching unit eigenvectors as rows.
 */
export function symmetricEigen(A: Matrix): { values: number[]; vectors: Matrix } {
	const p = A.length;
	const M = A.map((r) => r.slice());
	const V = Array.from({ length: p }, (_, i) => Array.from({ length: p }, (_, j) => +(i === j)));
	for (let sweep = 0; sweep < 100; sweep++) {
		let off = 0;
		for (let i = 0; i < p; i++) for (let j = i + 1; j < p; j++) off += M[i][j] ** 2;
		if (off < 1e-30) break;
		for (let i = 0; i < p; i++)
			for (let j = i + 1; j < p; j++) {
				if (Math.abs(M[i][j]) < 1e-300) continue;
				const theta = (M[j][j] - M[i][i]) / (2 * M[i][j]);
				const t = Math.sign(theta || 1) / (Math.abs(theta) + Math.sqrt(theta * theta + 1));
				const c = 1 / Math.sqrt(t * t + 1);
				const s = t * c;
				for (let k = 0; k < p; k++) {
					const mki = M[k][i];
					const mkj = M[k][j];
					M[k][i] = c * mki - s * mkj;
					M[k][j] = s * mki + c * mkj;
				}
				for (let k = 0; k < p; k++) {
					const mik = M[i][k];
					const mjk = M[j][k];
					M[i][k] = c * mik - s * mjk;
					M[j][k] = s * mik + c * mjk;
				}
				for (let k = 0; k < p; k++) {
					const vki = V[k][i];
					const vkj = V[k][j];
					V[k][i] = c * vki - s * vkj;
					V[k][j] = s * vki + c * vkj;
				}
			}
	}
	const order = M.map((_, i) => i).sort((a, b) => M[b][b] - M[a][a]);
	return { values: order.map((i) => M[i][i]), vectors: order.map((i) => V.map((row) => row[i])) };
}

export function fitPca(X: Matrix): PcaModel {
	const n = X.length;
	const p = X[0].length;
	const mean = Array.from({ length: p }, (_, j) => X.reduce((s, r) => s + r[j], 0) / n);
	const C = Array.from({ length: p }, () => new Array<number>(p).fill(0));
	for (const r of X)
		for (let a = 0; a < p; a++)
			for (let b = a; b < p; b++) C[a][b] += ((r[a] - mean[a]) * (r[b] - mean[b])) / (n - 1);
	for (let a = 0; a < p; a++) for (let b = 0; b < a; b++) C[a][b] = C[b][a];
	const { values, vectors } = symmetricEigen(C);
	const explainedVariance = values.map((v) => Math.max(0, v));
	const total = explainedVariance.reduce((s, v) => s + v, 0);
	// sklearn's sign convention: the entry with the largest magnitude in each component is positive.
	const components = vectors.map((v) => {
		const big = v.reduce((m, x) => (Math.abs(x) > Math.abs(m) ? x : m), 0);
		return big < 0 ? v.map((x) => -x) : v;
	});
	return {
		mean,
		components,
		explainedVariance,
		explainedVarianceRatio: explainedVariance.map((v) => v / total)
	};
}

/** Coordinates of each row on the first k components (sklearn `transform`). */
export function pcaTransform(m: PcaModel, X: Matrix, k = m.components.length): Matrix {
	return X.map((r) =>
		m.components.slice(0, k).map((c) => c.reduce((s, cj, j) => s + cj * (r[j] - m.mean[j]), 0))
	);
}

/** Rows rebuilt from their first k coordinates (sklearn `inverse_transform`). */
export function pcaReconstruct(m: PcaModel, X: Matrix, k: number): Matrix {
	const Z = pcaTransform(m, X, k);
	return Z.map((z) =>
		m.mean.map((mu, j) => mu + z.reduce((s, zc, c) => s + zc * m.components[c][j], 0))
	);
}

/** Mean squared reconstruction error over all entries, with k components. */
export function reconstructionMse(m: PcaModel, X: Matrix, k: number): number {
	const R = pcaReconstruct(m, X, k);
	let s = 0;
	X.forEach((r, i) => r.forEach((v, j) => (s += (v - R[i][j]) ** 2)));
	return s / (X.length * X[0].length);
}

/**
 * Variance (n − 1) of 2-D points projected onto the unit direction at `angle` (radians): what
 * you maximise when you rotate the axis by hand.
 */
export function projectedVariance(X: Matrix, angle: number): number {
	const c = Math.cos(angle);
	const s = Math.sin(angle);
	const proj = X.map((r) => r[0] * c + r[1] * s);
	const mu = proj.reduce((a, v) => a + v, 0) / proj.length;
	return proj.reduce((a, v) => a + (v - mu) ** 2, 0) / (proj.length - 1);
}

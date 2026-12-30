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
 * Eigen-decomposition of a symmetric matrix: Householder reduction to tridiagonal form, then the
 * implicit QL method (tred2 and tql2 from EISPACK, as in JAMA). Returns eigenvalues in descending
 * order and the matching unit eigenvectors as rows.
 */
export function symmetricEigen(A: Matrix): { values: number[]; vectors: Matrix } {
	const n = A.length;
	const V = A.map((r) => r.slice());
	const d = new Array<number>(n).fill(0);
	const e = new Array<number>(n).fill(0);

	// tred2: V becomes the orthogonal transformation, d and e the diagonal and off-diagonal.
	for (let j = 0; j < n; j++) d[j] = V[n - 1][j];
	for (let i = n - 1; i > 0; i--) {
		let scale = 0;
		let h = 0;
		for (let k = 0; k < i; k++) scale += Math.abs(d[k]);
		if (scale === 0) {
			e[i] = d[i - 1];
			for (let j = 0; j < i; j++) {
				d[j] = V[i - 1][j];
				V[i][j] = 0;
				V[j][i] = 0;
			}
		} else {
			for (let k = 0; k < i; k++) {
				d[k] /= scale;
				h += d[k] * d[k];
			}
			let f = d[i - 1];
			let g = Math.sqrt(h);
			if (f > 0) g = -g;
			e[i] = scale * g;
			h -= f * g;
			d[i - 1] = f - g;
			for (let j = 0; j < i; j++) e[j] = 0;
			for (let j = 0; j < i; j++) {
				f = d[j];
				V[j][i] = f;
				g = e[j] + V[j][j] * f;
				for (let k = j + 1; k <= i - 1; k++) {
					g += V[k][j] * d[k];
					e[k] += V[k][j] * f;
				}
				e[j] = g;
			}
			f = 0;
			for (let j = 0; j < i; j++) {
				e[j] /= h;
				f += e[j] * d[j];
			}
			const hh = f / (h + h);
			for (let j = 0; j < i; j++) e[j] -= hh * d[j];
			for (let j = 0; j < i; j++) {
				f = d[j];
				g = e[j];
				for (let k = j; k <= i - 1; k++) V[k][j] -= f * e[k] + g * d[k];
				d[j] = V[i - 1][j];
				V[i][j] = 0;
			}
		}
		d[i] = h;
	}
	for (let i = 0; i < n - 1; i++) {
		V[n - 1][i] = V[i][i];
		V[i][i] = 1;
		const h = d[i + 1];
		if (h !== 0) {
			for (let k = 0; k <= i; k++) d[k] = V[k][i + 1] / h;
			for (let j = 0; j <= i; j++) {
				let g = 0;
				for (let k = 0; k <= i; k++) g += V[k][i + 1] * V[k][j];
				for (let k = 0; k <= i; k++) V[k][j] -= g * d[k];
			}
		}
		for (let k = 0; k <= i; k++) V[k][i + 1] = 0;
	}
	for (let j = 0; j < n; j++) {
		d[j] = V[n - 1][j];
		V[n - 1][j] = 0;
	}
	V[n - 1][n - 1] = 1;
	e[0] = 0;

	// tql2: QL iterations with implicit shifts on the tridiagonal matrix, accumulated into V.
	for (let i = 1; i < n; i++) e[i - 1] = e[i];
	e[n - 1] = 0;
	let f = 0;
	let tst1 = 0;
	const eps = 2 ** -52;
	for (let l = 0; l < n; l++) {
		tst1 = Math.max(tst1, Math.abs(d[l]) + Math.abs(e[l]));
		let m = l;
		while (m < n - 1 && Math.abs(e[m]) > eps * tst1) m++;
		if (m > l) {
			do {
				let g = d[l];
				let p = (d[l + 1] - g) / (2 * e[l]);
				let r = Math.hypot(p, 1);
				if (p < 0) r = -r;
				d[l] = e[l] / (p + r);
				d[l + 1] = e[l] * (p + r);
				const dl1 = d[l + 1];
				let h = g - d[l];
				for (let i = l + 2; i < n; i++) d[i] -= h;
				f += h;
				p = d[m];
				let c = 1;
				let c2 = c;
				let c3 = c;
				const el1 = e[l + 1];
				let s = 0;
				let s2 = 0;
				for (let i = m - 1; i >= l; i--) {
					c3 = c2;
					c2 = c;
					s2 = s;
					g = c * e[i];
					h = c * p;
					r = Math.hypot(p, e[i]);
					e[i + 1] = s * r;
					s = e[i] / r;
					c = p / r;
					p = c * d[i] - s * g;
					d[i + 1] = h + s * (c * g + s * d[i]);
					for (let k = 0; k < n; k++) {
						const vk = V[k];
						h = vk[i + 1];
						vk[i + 1] = s * vk[i] + c * h;
						vk[i] = c * vk[i] - s * h;
					}
				}
				p = (-s * s2 * c3 * el1 * e[l]) / dl1;
				e[l] = s * p;
				d[l] = c * p;
			} while (Math.abs(e[l]) > eps * tst1);
		}
		d[l] += f;
		e[l] = 0;
	}
	const order = d.map((_, i) => i).sort((a, b) => d[b] - d[a]);
	return { values: order.map((i) => d[i]), vectors: order.map((i) => V.map((row) => row[i])) };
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

/** Variance (n − 1) of the points projected onto the unit vector `w`, in any dimension. */
export function varianceAlong(X: Matrix, w: readonly number[]): number {
	const proj = X.map((r) => r.reduce((s, v, j) => s + v * w[j], 0));
	const mu = proj.reduce((a, v) => a + v, 0) / proj.length;
	return proj.reduce((a, v) => a + (v - mu) ** 2, 0) / (proj.length - 1);
}

/**
 * Unit vector in 3-D from two angles (radians): `azimuth` turns it around the x₃ axis, starting at x₁; `elevation`
 * tilts it up towards x₃ (−π/2 … π/2).
 */
export function direction(azimuth: number, elevation: number): number[] {
	const ce = Math.cos(elevation);
	return [ce * Math.cos(azimuth), ce * Math.sin(azimuth), Math.sin(elevation)];
}

/**
 * The unit vector at `angle` (radians) within the plane at right angles to `direction(azimuth, elevation)`. Angle 0
 * is level (no x₃ part), π/2 points uphill. The basis turns smoothly with the first direction, so the second axis
 * never jumps while you aim the first, and it stays defined straight up or down.
 */
export function perpendicular(azimuth: number, elevation: number, angle: number): number[] {
	const level = [-Math.sin(azimuth), Math.cos(azimuth), 0];
	const se = Math.sin(elevation);
	const uphill = [-se * Math.cos(azimuth), -se * Math.sin(azimuth), Math.cos(elevation)];
	const c = Math.cos(angle);
	const s = Math.sin(angle);
	return [0, 1, 2].map((j) => c * level[j] + s * uphill[j]);
}

/** Variance kept by the plane spanned by two orthonormal vectors: the sum of the variances along them. */
export function planeVariance(X: Matrix, w1: readonly number[], w2: readonly number[]): number {
	return varianceAlong(X, w1) + varianceAlong(X, w2);
}

/** Cross product of two 3-D vectors. */
export function cross(a: readonly number[], b: readonly number[]): number[] {
	return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
}

/** Azimuth and elevation (radians) of a unit 3-D vector, the inverse of `direction`. */
export function anglesOf(w: readonly number[]): { azimuth: number; elevation: number } {
	return {
		azimuth: Math.atan2(w[1], w[0]),
		elevation: Math.asin(Math.max(-1, Math.min(1, w[2])))
	};
}

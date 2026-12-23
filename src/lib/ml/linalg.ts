/** Small dense linear algebra for the models in lib/ml. Matrices are arrays of rows. */

export type Matrix = number[][];

export function mean(v: ArrayLike<number>): number {
	let s = 0;
	for (let i = 0; i < v.length; i++) s += v[i];
	return s / v.length;
}

/** Population standard deviation (divides by n, like sklearn's StandardScaler). */
export function std(v: ArrayLike<number>): number {
	const m = mean(v);
	let s = 0;
	for (let i = 0; i < v.length; i++) s += (v[i] - m) ** 2;
	return Math.sqrt(s / v.length);
}

/** Column j of X. */
export function column(X: Matrix, j: number): number[] {
	return X.map((row) => row[j]);
}

export function dot(a: ArrayLike<number>, b: ArrayLike<number>): number {
	let s = 0;
	for (let i = 0; i < a.length; i++) s += a[i] * b[i];
	return s;
}

/**
 * Least squares min ‖A·w − b‖² by Householder QR (more stable than the normal equations, which
 * matters for high-degree polynomial features). A must have full column rank; throws otherwise.
 */
export function lstsq(A: Matrix, b: ArrayLike<number>): number[] {
	const n = A.length;
	const p = A[0]?.length ?? 0;
	if (p === 0) return [];
	if (n < p) throw new Error(`lstsq: ${n} rows cannot determine ${p} unknowns`);
	const R = A.map((row) => row.slice());
	const y = Array.from(b);
	let scale = 0;
	for (const row of R) for (const v of row) scale = Math.max(scale, Math.abs(v));
	for (let k = 0; k < p; k++) {
		let norm = 0;
		for (let i = k; i < n; i++) norm += R[i][k] ** 2;
		norm = Math.sqrt(norm);
		if (norm <= 1e-12 * Math.max(1, scale))
			throw new Error('lstsq: columns are linearly dependent');
		const alpha = R[k][k] > 0 ? -norm : norm;
		const v = new Array<number>(n).fill(0);
		v[k] = R[k][k] - alpha;
		for (let i = k + 1; i < n; i++) v[i] = R[i][k];
		let vv = 0;
		for (let i = k; i < n; i++) vv += v[i] ** 2;
		if (vv === 0) continue;
		for (let j = k; j < p; j++) {
			let s = 0;
			for (let i = k; i < n; i++) s += v[i] * R[i][j];
			const f = (2 * s) / vv;
			for (let i = k; i < n; i++) R[i][j] -= f * v[i];
		}
		let s = 0;
		for (let i = k; i < n; i++) s += v[i] * y[i];
		const f = (2 * s) / vv;
		for (let i = k; i < n; i++) y[i] -= f * v[i];
	}
	const w = new Array<number>(p).fill(0);
	for (let k = p - 1; k >= 0; k--) {
		let s = y[k];
		for (let j = k + 1; j < p; j++) s -= R[k][j] * w[j];
		w[k] = s / R[k][k];
	}
	return w;
}

/**
 * Minimum-norm least squares, the solution scipy's `lstsq` (and so sklearn's `LinearRegression`)
 * returns when columns of A are linearly dependent (e.g. one-hot columns of every category next
 * to an intercept). Columns that are combinations of earlier ones are found greedily; the
 * solution on the independent columns is then projected onto the row space of A, which leaves
 * the predictions unchanged and makes ‖w‖ as small as possible.
 */
export function lstsqMinNorm(A: Matrix, b: ArrayLike<number>, rtol = 1e-10): number[] {
	const p = A[0]?.length ?? 0;
	const keep: number[] = [];
	const nulls: number[][] = [];
	for (let j = 0; j < p; j++) {
		const col = column(A, j);
		const norm = Math.sqrt(dot(col, col));
		if (norm === 0) {
			nulls.push(Array.from({ length: p }, (_, k) => (k === j ? 1 : 0)));
			continue;
		}
		if (keep.length === 0) {
			keep.push(j);
			continue;
		}
		const c = lstsq(
			A.map((row) => keep.map((k) => row[k])),
			col
		);
		let res = 0;
		for (let i = 0; i < A.length; i++) {
			let fit = 0;
			for (let m = 0; m < keep.length; m++) fit += c[m] * A[i][keep[m]];
			res += (col[i] - fit) ** 2;
		}
		if (Math.sqrt(res) <= rtol * norm) {
			// x_j = Σ c_m x_keep[m]  ⇒  e_j − Σ c_m e_keep[m] lies in the null space of A
			const v = new Array<number>(p).fill(0);
			v[j] = 1;
			keep.forEach((k, m) => (v[k] = -c[m]));
			nulls.push(v);
		} else keep.push(j);
	}
	const wKeep = lstsq(
		A.map((row) => keep.map((k) => row[k])),
		b
	);
	const w = new Array<number>(p).fill(0);
	keep.forEach((k, m) => (w[k] = wKeep[m]));
	if (nulls.length === 0) return w;
	// w − N (NᵀN)⁻¹ Nᵀ w: remove the null-space part
	const NtN = nulls.map((u) => nulls.map((v) => dot(u, v)));
	const coef = solve(
		NtN,
		nulls.map((u) => dot(u, w))
	);
	return w.map((v, k) => v - nulls.reduce((s, u, m) => s + coef[m] * u[k], 0));
}

/** Solve the square system A·x = b by Gaussian elimination with partial pivoting. */
export function solve(A: Matrix, b: ArrayLike<number>): number[] {
	const n = A.length;
	const M = A.map((row, i) => [...row, b[i]]);
	for (let k = 0; k < n; k++) {
		let piv = k;
		for (let i = k + 1; i < n; i++) if (Math.abs(M[i][k]) > Math.abs(M[piv][k])) piv = i;
		if (Math.abs(M[piv][k]) < 1e-14) throw new Error('solve: matrix is singular');
		[M[k], M[piv]] = [M[piv], M[k]];
		for (let i = k + 1; i < n; i++) {
			const f = M[i][k] / M[k][k];
			for (let j = k; j <= n; j++) M[i][j] -= f * M[k][j];
		}
	}
	const x = new Array<number>(n).fill(0);
	for (let k = n - 1; k >= 0; k--) {
		let s = M[k][n];
		for (let j = k + 1; j < n; j++) s -= M[k][j] * x[j];
		x[k] = s / M[k][k];
	}
	return x;
}

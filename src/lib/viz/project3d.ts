/**
 * Orthographic view of 3-D points for `Scatter3D`. The `up` coordinate points up on the screen
 * when the view is level. `yaw` turns the data around that axis, `pitch` tilts the view: 0 looks
 * from the side, π/2 straight down from above.
 */
export interface View3D {
	yaw: number;
	pitch: number;
	/** Index of the coordinate that points up (0, 1 or 2). */
	up: 0 | 1 | 2;
}

/** Screen position (x to the right, y up, centred on the data) and depth (larger = farther away). */
export interface Projected {
	x: number;
	y: number;
	depth: number;
}

/** The middle of the bounding box and the largest distance of a point from it. */
export function frame3d(points: readonly (readonly number[])[]): {
	centre: number[];
	radius: number;
} {
	const centre = [0, 1, 2].map((d) => {
		const vs = points.map((p) => p[d]);
		return (Math.min(...vs) + Math.max(...vs)) / 2;
	});
	const radius = Math.max(
		1e-9,
		...points.map((p) => Math.hypot(p[0] - centre[0], p[1] - centre[1], p[2] - centre[2]))
	);
	return { centre, radius };
}

/** Projects one point, relative to `centre`, for the given view. */
export function project3d(
	p: readonly number[],
	centre: readonly number[],
	view: View3D
): Projected {
	const u = view.up;
	// the two horizontal coordinates in a right-handed order, then the vertical one
	const [a, b] = u === 0 ? [1, 2] : u === 1 ? [2, 0] : [0, 1];
	const X = p[a] - centre[a];
	const Y = p[b] - centre[b];
	const Z = p[u] - centre[u];
	const cy = Math.cos(view.yaw);
	const sy = Math.sin(view.yaw);
	const x1 = X * cy - Y * sy;
	const y1 = X * sy + Y * cy;
	const cp = Math.cos(view.pitch);
	const sp = Math.sin(view.pitch);
	return { x: x1, y: Z * cp + y1 * sp, depth: y1 * cp - Z * sp };
}

/**
 * The view that looks straight along `d` (any length), so that `d` points at the viewer and the plane at right
 * angles to it lies flat on the screen. Looks from above (pitch ≥ 0) when `d` has an up part, since d and −d give
 * the same picture mirrored.
 */
export function viewAlong(d: readonly number[], up: 0 | 1 | 2 = 2): View3D {
	const [a, b] = up === 0 ? [1, 2] : up === 1 ? [2, 0] : [0, 1];
	const n = Math.hypot(d[0], d[1], d[2]) || 1;
	let [X, Y, Z] = [d[a] / n, d[b] / n, d[up] / n];
	if (Z < 0) [X, Y, Z] = [-X, -Y, -Z];
	const h = Math.hypot(X, Y);
	return { yaw: h < 1e-12 ? 0 : Math.atan2(-X, -Y), pitch: Math.asin(Math.min(1, Z)), up };
}

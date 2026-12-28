/**
 * A soft round pen for the digit drawing pads. Positions are in pixel units (0…side), so a pen between two pixels
 * inks both. Ink 0–16 like the data: full ink within `CORE` pixels of the pen, fading to 0 at `RADIUS`. That gives
 * strokes about two pixels wide with grey edges, like the 14×14 MNIST digits.
 */
export const RADIUS = 1.6;
const CORE = 0.6;

/** Inks (or erases) every pixel near the pen at (x, y); returns a new array. */
export function stamp(
	pixels: readonly number[],
	side: number,
	x: number,
	y: number,
	erase = false
): number[] {
	const next = pixels.slice();
	const r0 = Math.max(0, Math.floor(y - RADIUS));
	const r1 = Math.min(side - 1, Math.floor(y + RADIUS));
	const c0 = Math.max(0, Math.floor(x - RADIUS));
	const c1 = Math.min(side - 1, Math.floor(x + RADIUS));
	for (let r = r0; r <= r1; r++) {
		for (let c = c0; c <= c1; c++) {
			const d = Math.hypot(c + 0.5 - x, r + 0.5 - y);
			const ink = Math.round(16 * Math.min(1, Math.max(0, (RADIUS - d) / (RADIUS - CORE))));
			if (ink === 0) continue;
			const i = r * side + c;
			next[i] = erase ? Math.max(0, next[i] - ink) : Math.max(next[i], ink);
		}
	}
	return next;
}

/** Stamps along the segment from `from` to `to` (or only at `to`), in steps of at most a third of a pixel. */
export function stroke(
	pixels: readonly number[],
	side: number,
	from: readonly [number, number] | null,
	to: readonly [number, number],
	erase = false
): number[] {
	if (!from) return stamp(pixels, side, to[0], to[1], erase);
	const steps = Math.max(1, Math.ceil(3 * Math.hypot(to[0] - from[0], to[1] - from[1])));
	let next = pixels as number[];
	for (let s = 1; s <= steps; s++) {
		const t = s / steps;
		next = stamp(
			next,
			side,
			from[0] + t * (to[0] - from[0]),
			from[1] + t * (to[1] - from[1]),
			erase
		);
	}
	return next;
}

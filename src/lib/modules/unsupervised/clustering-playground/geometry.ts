import type { Ellipse } from './playground.ts';

type Scale = (v: number) => number;

/** Closed outline of a Gaussian at `sigmas` standard deviations, mapped through the scales. */
export function ellipsePath(e: Ellipse, x: Scale, y: Scale, sigmas = 2): string {
	const c = Math.cos(e.angle);
	const s = Math.sin(e.angle);
	let d = '';
	for (let i = 0; i < 72; i++) {
		const t = (i / 72) * 2 * Math.PI;
		const u = sigmas * e.rx * Math.cos(t);
		const v = sigmas * e.ry * Math.sin(t);
		d += `${i ? 'L' : 'M'}${x(e.cx + u * c - v * s).toFixed(1)},${y(e.cy + u * s + v * c).toFixed(1)}`;
	}
	return d + 'Z';
}

/** A circle of radius `r` in data units (the plot is square, so one scale suffices). */
export const dataRadius = (r: number, x: Scale) => Math.abs(x(r) - x(0));

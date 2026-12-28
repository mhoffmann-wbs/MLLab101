import { describe, expect, it } from 'vitest';
import { stamp, stroke } from './brush.ts';

const blank = (side: number) => Array<number>(side * side).fill(0);

describe('brush', () => {
	it('inks the pixel under the pen fully and fades towards the edge', () => {
		const p = stamp(blank(14), 14, 7.5, 7.5);
		expect(p[7 * 14 + 7]).toBe(16);
		expect(p[7 * 14 + 8]).toBeGreaterThan(0);
		expect(p[7 * 14 + 8]).toBeLessThan(16);
		expect(p[7 * 14 + 9]).toBe(0);
		expect(p.every((v) => v >= 0 && v <= 16)).toBe(true);
	});

	it('clips at the border', () => {
		const p = stamp(blank(14), 14, 0.2, 13.8);
		expect(p[13 * 14]).toBe(16);
		expect(p).toHaveLength(196);
	});

	it('a fast stroke leaves no gap, erasing removes ink', () => {
		const p = stroke(blank(14), 14, [2.5, 7.5], [11.5, 7.5]);
		for (let c = 2; c <= 11; c++) expect(p[7 * 14 + c]).toBe(16);
		const e = stroke(p, 14, null, [6.5, 7.5], true);
		expect(e[7 * 14 + 6]).toBe(0);
	});
});

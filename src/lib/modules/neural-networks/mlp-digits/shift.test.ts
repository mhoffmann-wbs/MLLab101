import { describe, expect, it } from 'vitest';
import { augment, shiftDigit, shiftTestSet } from './shift.ts';

const img = Array.from({ length: 64 }, (_, i) => i);
const at = (p: number[], dir: Parameters<typeof shiftDigit>[1], by = 1) =>
	shiftDigit(p, dir, by, 8);

describe('shiftDigit', () => {
	it('moves the picture and fills the gap with 0', () => {
		expect(at(img, 'right').slice(0, 8)).toEqual([0, 0, 1, 2, 3, 4, 5, 6]);
		expect(at(img, 'left').slice(0, 8)).toEqual([1, 2, 3, 4, 5, 6, 7, 0]);
		expect(at(img, 'down').slice(0, 16)).toEqual([...Array(8).fill(0), 0, 1, 2, 3, 4, 5, 6, 7]);
		const up = at(img, 'up');
		expect(up.slice(56)).toEqual(Array(8).fill(0));
		expect(up.slice(0, 8)).toEqual([8, 9, 10, 11, 12, 13, 14, 15]);
		expect(at(img, 'right', 2).slice(0, 8)).toEqual([0, 0, 0, 1, 2, 3, 4, 5]);
	});
	it('works on 14×14 digits by default', () => {
		const d = Array.from({ length: 196 }, (_, i) => i);
		expect(shiftDigit(d, 'right', 1).slice(0, 3)).toEqual([0, 0, 1]);
		expect(shiftDigit(d, 'down', 1).slice(14, 16)).toEqual([0, 1]);
	});
	it('cycles the four directions over the test set and appends four blocks for augmentation', () => {
		const d = Array.from({ length: 196 }, (_, i) => i);
		const set = [d, d, d, d, d];
		expect(shiftTestSet(set)[2]).toEqual(shiftDigit(d, 'down'));
		expect(shiftTestSet(set)[4]).toEqual(shiftDigit(d, 'right'));
		const aug = augment([d, d]);
		expect(aug).toHaveLength(10);
		expect(aug[1]).toEqual(d);
		expect(aug[2]).toEqual(shiftDigit(d, 'right'));
		expect(aug[9]).toEqual(shiftDigit(d, 'up'));
	});
});

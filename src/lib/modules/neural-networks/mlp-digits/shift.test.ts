import { describe, expect, it } from 'vitest';
import { augment, shiftDigit, shiftTestSet } from './shift.ts';

const img = Array.from({ length: 64 }, (_, i) => i);

describe('shiftDigit', () => {
	it('moves the picture one pixel and fills the gap with 0', () => {
		const right = shiftDigit(img, 'right');
		expect(right.slice(0, 8)).toEqual([0, 0, 1, 2, 3, 4, 5, 6]);
		const left = shiftDigit(img, 'left');
		expect(left.slice(0, 8)).toEqual([1, 2, 3, 4, 5, 6, 7, 0]);
		const down = shiftDigit(img, 'down');
		expect(down.slice(0, 16)).toEqual([...Array(8).fill(0), 0, 1, 2, 3, 4, 5, 6, 7]);
		const up = shiftDigit(img, 'up');
		expect(up.slice(56)).toEqual(Array(8).fill(0));
		expect(up.slice(0, 8)).toEqual([8, 9, 10, 11, 12, 13, 14, 15]);
	});
	it('cycles the four directions over the test set and appends four blocks for augmentation', () => {
		const set = [img, img, img, img, img];
		expect(shiftTestSet(set)[2]).toEqual(shiftDigit(img, 'down'));
		expect(shiftTestSet(set)[4]).toEqual(shiftDigit(img, 'right'));
		const aug = augment([img, img]);
		expect(aug).toHaveLength(10);
		expect(aug[1]).toEqual(img);
		expect(aug[2]).toEqual(shiftDigit(img, 'right'));
		expect(aug[9]).toEqual(shiftDigit(img, 'up'));
	});
});

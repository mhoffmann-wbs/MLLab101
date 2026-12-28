import { describe, expect, it } from 'vitest';
import { DIGIT_PIXELS, loadDigits } from './digits.ts';

describe('digits subset', () => {
	it('has 60 images of 196 pixels per digit', async () => {
		const digits = await loadDigits();
		expect(digits).toHaveLength(600);
		for (let d = 0; d < 10; d++) expect(digits.filter((x) => x.label === d)).toHaveLength(60);
		expect(
			digits.every(
				(x) => x.pixels.length === DIGIT_PIXELS && x.pixels.every((p) => p >= 0 && p <= 16)
			)
		).toBe(true);
	});
});

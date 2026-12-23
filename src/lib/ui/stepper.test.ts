import { describe, expect, it, vi } from 'vitest';
import { Stepper } from './stepper.svelte.ts';

describe('Stepper', () => {
	it('plays to the end and stops', () => {
		vi.useFakeTimers();
		const s = new Stepper({ interval: 10 });
		s.load(5);
		expect(s.playing).toBe(true);
		vi.advanceTimersByTime(100);
		expect(s.index).toBe(4);
		expect(s.playing).toBe(false);
		vi.useRealTimers();
	});

	it('steps and seeks within bounds', () => {
		const s = new Stepper();
		s.load(3, { play: false });
		s.step(-1);
		expect(s.index).toBe(0);
		s.step(5);
		expect(s.index).toBe(2);
		s.seek(1.4);
		expect(s.index).toBe(1);
	});

	it('restarts from the beginning when played at the end', () => {
		const s = new Stepper();
		s.load(3, { play: false });
		s.seek(2);
		s.play();
		expect(s.index).toBe(0);
		s.pause();
	});
});

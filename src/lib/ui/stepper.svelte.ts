/**
 * Playback state for step-by-step fits (gradient descent, K-Means, tree growth, …).
 * A module loads the number of states of its fit path and renders `path[stepper.index]`;
 * `<PlayControls {stepper} />` provides the buttons. Timers only start from event handlers,
 * so this is safe in prerendered components. Call `pause()` when the component is destroyed
 * (`$effect(() => () => stepper.pause())`).
 */
export class Stepper {
	index = $state(0);
	length = $state(0);
	playing = $state(false);
	/** Milliseconds per step while playing. */
	interval = $state(70);
	#timer: ReturnType<typeof setInterval> | undefined;

	constructor({ interval = 70 } = {}) {
		this.interval = interval;
	}

	get last(): number {
		return Math.max(0, this.length - 1);
	}
	get atEnd(): boolean {
		return this.index >= this.last;
	}

	/** Replace the path length, go to the first state and (by default) start playing. */
	load(length: number, { play = true } = {}) {
		this.pause();
		this.length = length;
		this.index = 0;
		if (play) this.play();
	}

	play() {
		if (this.length < 2) return;
		if (this.atEnd) this.index = 0;
		// With reduced motion, skip the animation and show the end state.
		if (
			typeof matchMedia === 'function' &&
			matchMedia('(prefers-reduced-motion: reduce)').matches
		) {
			this.index = this.last;
			return;
		}
		this.pause();
		this.playing = true;
		this.#timer = setInterval(() => {
			if (this.atEnd) this.pause();
			else this.index++;
		}, this.interval);
	}

	pause() {
		clearInterval(this.#timer);
		this.#timer = undefined;
		this.playing = false;
	}

	toggle() {
		if (this.playing) this.pause();
		else this.play();
	}

	/** Move by `delta` states (stops playback). */
	step(delta = 1) {
		this.pause();
		this.index = Math.min(this.last, Math.max(0, this.index + delta));
	}

	seek(i: number) {
		this.pause();
		this.index = Math.min(this.last, Math.max(0, Math.round(i)));
	}
}

/**
 * Seeded pseudo-random numbers (mulberry32). Simulations use this instead of Math.random
 * so a run can be replayed and the Python snippet can show the same seed.
 */
export interface Rng {
	/** Uniform on [0, 1). */
	next(): number;
	/** true with probability p. */
	bernoulli(p: number): boolean;
	/** Standard normal via Box–Muller, scaled to mean / sd. */
	normal(mean?: number, sd?: number): number;
	/** Number of successes in n trials with probability p (exact; cost grows with n·min(p, 1−p)). */
	binomial(n: number, p: number): number;
	/** Waiting time with the given rate (mean 1 / rate). */
	exponential(rate: number): number;
	/** Number of events in one time unit with rate lambda (counts exponential gaps; cost grows with lambda). */
	poisson(lambda: number): number;
	/** Gamma with the given shape and scale 1 (Marsaglia–Tsang). */
	gamma(shape: number): number;
	/** Beta(a, b), as X / (X + Y) with X ~ Gamma(a), Y ~ Gamma(b). */
	beta(a: number, b: number): number;
}

export function createRng(seed: number): Rng {
	let a = seed >>> 0;
	const next = () => {
		a = (a + 0x6d2b79f5) >>> 0;
		let t = a;
		t = Math.imul(t ^ (t >>> 15), t | 1);
		t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
		return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
	};
	// Counts successes by jumping from one to the next with geometric waiting times.
	const binomial = (n: number, p: number): number => {
		if (p <= 0 || n <= 0) return 0;
		if (p >= 1) return n;
		if (p > 0.5) return n - binomial(n, 1 - p);
		const logQ = Math.log1p(-p);
		let successes = 0;
		let position = 0;
		for (;;) {
			position += Math.floor(Math.log(1 - next()) / logQ) + 1;
			if (position > n) return successes;
			successes++;
		}
	};
	const exponential = (rate: number) => -Math.log(1 - next()) / rate;
	const poisson = (lambda: number): number => {
		let count = 0;
		let time = exponential(lambda);
		while (time <= 1) {
			count++;
			time += exponential(lambda);
		}
		return count;
	};
	const normal = (mean = 0, sd = 1) => {
		const u = 1 - next(); // (0, 1], avoids log(0)
		const v = next();
		return mean + sd * Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
	};
	const gamma = (shape: number): number => {
		// Shapes below 1 use the boost Gamma(a) = Gamma(a + 1) · U^(1/a).
		if (shape < 1) return gamma(shape + 1) * Math.pow(1 - next(), 1 / shape);
		const d = shape - 1 / 3;
		const c = 1 / Math.sqrt(9 * d);
		for (;;) {
			let x: number;
			let v: number;
			do {
				x = normal();
				v = 1 + c * x;
			} while (v <= 0);
			v = v * v * v;
			const u = 1 - next();
			if (Math.log(u) < 0.5 * x * x + d - d * v + d * Math.log(v)) return d * v;
		}
	};
	return {
		next,
		bernoulli: (p) => next() < p,
		binomial,
		exponential,
		poisson,
		normal,
		gamma,
		beta: (a, b) => {
			const x = gamma(a);
			return x / (x + gamma(b));
		}
	};
}

/** A fresh seed for "new random run" buttons; small so it reads well in Python snippets. */
export function randomSeed(): number {
	return Math.floor(Math.random() * 10000);
}

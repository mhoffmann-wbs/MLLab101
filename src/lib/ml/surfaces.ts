/**
 * Two-parameter loss surfaces for comparing optimisers. Each has an analytic gradient, a
 * minimum, a plot range and a default start.
 */
export interface Surface {
	f: (p: readonly number[]) => number;
	grad: (p: readonly number[]) => number[];
	min: [number, number];
	bounds: [[number, number], [number, number]];
	start: [number, number];
}

/**
 * A long, narrow valley: ½(u² + 25 v²) in coordinates rotated by 30°. Plain gradient descent
 * zig-zags across it (a learning rate above 2/25 diverges); momentum runs along it. Because the
 * valley is tilted against the axes, Adam's per-coordinate step sizes help little here.
 */
export const ravine: Surface = (() => {
	const [c, s] = [Math.cos(Math.PI / 6), Math.sin(Math.PI / 6)];
	const k = 25;
	const uv = ([x, y]: readonly number[]) => [c * x + s * y, -s * x + c * y];
	return {
		f: (p) => {
			const [u, v] = uv(p);
			return 0.5 * (u * u + k * v * v);
		},
		grad: (p) => {
			const [u, v] = uv(p);
			// ∂/∂x = u·c − k·v·s, ∂/∂y = u·s + k·v·c
			return [u * c - k * v * s, u * s + k * v * c];
		},
		min: [0, 0],
		bounds: [
			[-4, 4],
			[-3, 3]
		],
		start: [-3.5, 1.5]
	};
})();

/**
 * Rosenbrock's banana, (1 − x)² + 5 (y − x²)²: a curved valley with a flat floor, minimum at
 * (1, 1). Same surface as the optimiser fixtures.
 */
export const banana: Surface = {
	f: ([x, y]) => (1 - x) ** 2 + 5 * (y - x * x) ** 2,
	grad: ([x, y]) => [-2 * (1 - x) - 20 * x * (y - x * x), 10 * (y - x * x)],
	min: [1, 1],
	bounds: [
		[-2, 2],
		[-1, 3]
	],
	start: [-1.2, 1]
};

/**
 * Two valleys with a ridge between them: (x² − 1)² + 0.3 x + y², shifted so that the deeper
 * (global) minimum near x = −1.04 has loss 0. The shallow (local) minimum near x = 0.96 has loss
 * 0.60, the ridge between them (a saddle point near x = 0.08) 1.32. From the start on the shallow
 * side, gradient descent settles in the shallow valley; whether momentum carries a path over the
 * ridge depends on η and μ in a way that is hard to predict.
 */
export const twoValleys: Surface & { localMin: [number, number]; saddle: [number, number] } =
	(() => {
		const a = 0.3;
		const g = (x: number) => (x * x - 1) ** 2 + a * x;
		const dg = (x: number) => 4 * x ** 3 - 4 * x + a;
		/** Newton's method on g′ from a nearby point. */
		const root = (x0: number) => {
			let x = x0;
			for (let i = 0; i < 50; i++) x -= dg(x) / (12 * x * x - 4);
			return x;
		};
		const deep = root(-1);
		const c = -g(deep);
		return {
			f: ([x, y]) => g(x) + y * y + c,
			grad: ([x, y]) => [dg(x), 2 * y],
			min: [deep, 0],
			localMin: [root(1), 0],
			saddle: [root(0), 0],
			bounds: [
				[-2, 2],
				[-1.5, 1.5]
			],
			start: [1.8, 1.2]
		};
	})();

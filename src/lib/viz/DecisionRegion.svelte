<!--
	Background shading of a classifier: each cell gets the colour of the predicted class
	(series-1, series-2, …), stronger where the model is more confident, plus the decision
	boundary. Rendered inside a <Chart> snippet, below the data points.
-->
<script lang="ts">
	import { contourPaths, sampleGrid } from './grid.ts';
	import type { ContinuousScale } from './types';

	let {
		probabilities,
		xScale,
		yScale,
		innerWidth,
		innerHeight,
		cells = 48,
		maxOpacity = 0.35,
		boundary = true
	}: {
		/** Class probabilities at (x, y); length = number of classes (≥ 2), summing to 1. */
		probabilities: (x: number, y: number) => number[];
		xScale: ContinuousScale;
		yScale: ContinuousScale;
		innerWidth: number;
		innerHeight: number;
		/** Cells across the width; rows follow the aspect ratio. */
		cells?: number;
		maxOpacity?: number;
		boundary?: boolean;
	} = $props();

	const LEVELS = 5;
	const uid = $props.id();
	const clipId = `region-${uid}`;

	const grid = $derived.by(() => {
		const nx = Math.max(2, cells);
		const ny = Math.max(2, Math.round((nx * innerHeight) / Math.max(1, innerWidth)));
		const xd = xScale.domain() as [number, number];
		const yd = yScale.domain() as [number, number];
		const probs = sampleGrid(probabilities, xd, yd, nx, ny);
		return { nx, ny, probs, k: probs[0]?.length ?? 2 };
	});

	const inset = $derived(Math.max(1, innerWidth / grid.nx));

	// One path per (class, confidence level) keeps the DOM small.
	const shading = $derived.by(() => {
		const { nx, ny, probs, k } = grid;
		const w = innerWidth / nx;
		const h = innerHeight / ny;
		const paths: Record<string, { cls: number; level: number; d: string }> = {};
		probs.forEach((p, idx) => {
			let cls = 0;
			for (let j = 1; j < p.length; j++) if (p[j] > p[cls]) cls = j;
			const conf = (p[cls] - 1 / k) / (1 - 1 / k); // 0 at a tie, 1 when certain
			const level = Math.min(LEVELS, Math.max(1, Math.ceil(conf * LEVELS)));
			const key = `${cls}-${level}`;
			const entry = (paths[key] ??= { cls, level, d: '' });
			const x = (idx % nx) * w;
			const y = Math.floor(idx / nx) * h;
			entry.d += `M${x.toFixed(1)},${y.toFixed(1)}h${(w + 0.5).toFixed(1)}v${(h + 0.5).toFixed(1)}h${(-w - 0.5).toFixed(1)}Z`;
		});
		return Object.values(paths);
	});

	const boundaries = $derived.by(() => {
		if (!boundary) return [];
		const { nx, ny, probs, k } = grid;
		// Binary: the 0.5 line of p(class 1). Multi-class: the edge of each class's region.
		if (k === 2)
			return contourPaths(
				probs.map((p) => p[1]),
				nx,
				ny,
				[0.5],
				innerWidth,
				innerHeight
			);
		return Array.from({ length: k }, (_, c) =>
			contourPaths(
				probs.map((p) => (p.indexOf(Math.max(...p)) === c ? 1 : 0)),
				nx,
				ny,
				[0.5],
				innerWidth,
				innerHeight
			)
		).flat();
	});
</script>

<g class="region" aria-hidden="true">
	{#each shading as s (`${s.cls}-${s.level}`)}
		<path d={s.d} fill="var(--series-{s.cls + 1})" fill-opacity={(s.level / LEVELS) * maxOpacity} />
	{/each}
	<clipPath id={clipId}>
		<!-- Inset by about one cell: hides the contour edges that d3 closes along the grid border. -->
		<rect
			x={inset}
			y={inset}
			width={Math.max(0, innerWidth - 2 * inset)}
			height={Math.max(0, innerHeight - 2 * inset)}
		/>
	</clipPath>
	<g clip-path="url(#{clipId})">
		{#each boundaries as d, i (i)}
			<path class="boundary" {d} />
		{/each}
	</g>
</g>

<style>
	.boundary {
		fill: none;
		stroke: var(--ink);
		stroke-width: 1.5;
		stroke-opacity: 0.7;
	}
</style>

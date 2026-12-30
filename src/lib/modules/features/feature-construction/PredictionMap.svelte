<!--
	A regression model's prediction over the plot area: cells shaded in bands of the predicted
	value (light = low, strong = high) and the iso-lines between the bands. With `fill={false}` only
	the lines are drawn (e.g. the true surface, dashed). Rendered inside a <Chart> snippet.
-->
<script lang="ts">
	import { contourPaths, sampleGrid } from '#lib/viz/grid.ts';
	import type { ContinuousScale } from '#lib/viz/types.ts';
	import { bandOf, bandColor } from './bands.ts';

	let {
		predict,
		thresholds,
		xScale,
		yScale,
		innerWidth,
		innerHeight,
		lineColor,
		fill = true,
		dashed = false,
		cells = 44
	}: {
		predict: (x: number, y: number) => number;
		/** Band edges, ascending. */
		thresholds: number[];
		xScale: ContinuousScale;
		yScale: ContinuousScale;
		innerWidth: number;
		innerHeight: number;
		lineColor: string;
		fill?: boolean;
		dashed?: boolean;
		cells?: number;
	} = $props();

	const uid = $props.id();
	const clipId = `pmap-${uid}`;

	const grid = $derived.by(() => {
		const nx = cells;
		const ny = Math.max(2, Math.round((nx * innerHeight) / Math.max(1, innerWidth)));
		const values = sampleGrid(
			predict,
			xScale.domain() as [number, number],
			yScale.domain() as [number, number],
			nx,
			ny
		);
		return { nx, ny, values };
	});

	const shading = $derived.by(() => {
		if (!fill) return [];
		const { nx, ny, values } = grid;
		const w = innerWidth / nx;
		const h = innerHeight / ny;
		const paths: string[] = [];
		values.forEach((v, idx) => {
			const b = bandOf(v, thresholds);
			const x = (idx % nx) * w;
			const y = Math.floor(idx / nx) * h;
			paths[b] =
				(paths[b] ?? '') +
				`M${x.toFixed(1)},${y.toFixed(1)}h${(w + 0.5).toFixed(1)}v${(h + 0.5).toFixed(1)}h${(-w - 0.5).toFixed(1)}Z`;
		});
		return paths.flatMap((d, band) => (d ? [{ band, d }] : []));
	});

	const lines = $derived(
		contourPaths(grid.values, grid.nx, grid.ny, thresholds, innerWidth, innerHeight)
	);
	const inset = $derived(Math.max(1, innerWidth / grid.nx));
</script>

<g class="pmap">
	{#each shading as s (s.band)}
		<path d={s.d} fill={bandColor(s.band, thresholds.length + 1)} />
	{/each}
	<defs>
		<clipPath id={clipId}>
			<rect x={inset} y={inset} width={innerWidth - 2 * inset} height={innerHeight - 2 * inset} />
		</clipPath>
	</defs>
	<g clip-path="url(#{clipId})">
		{#each lines as d, i (i)}
			<path
				{d}
				fill="none"
				stroke={lineColor}
				stroke-width={dashed ? 1.5 : 2}
				stroke-dasharray={dashed ? '5 4' : undefined}
			/>
		{/each}
	</g>
</g>

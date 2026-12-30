<!--
	Square scatter of the playground data (0…10 × 0…10), points coloured by cluster label
	(−1 = noise: grey ring; no labels: plain blue). Overlays (centroids, windows, ellipses, graph
	edges) go into the `under` snippet (drawn below the points) or `over` (above them), both get
	the scales. `onpick` turns clicks on the background into data coordinates.
-->
<script lang="ts" module>
	import type { ScaleLinear } from 'd3';
	export interface PlotScales {
		x: ScaleLinear<number, number>;
		y: ScaleLinear<number, number>;
		innerWidth: number;
		innerHeight: number;
	}
</script>

<script lang="ts">
	import type { Snippet } from 'svelte';
	import { scaleLinear } from 'd3';
	import Chart from '#lib/viz/Chart.svelte';
	import { SHAPE_MAX, SHAPE_MIN } from '#lib/data/shapes.ts';
	import { clusterColor } from './playground.ts';

	let {
		X,
		labels = null,
		label,
		compact = false,
		maxHeight = 520,
		radius,
		pointClass,
		under,
		over,
		onpick
	}: {
		X: number[][];
		labels?: ArrayLike<number> | null;
		/** Accessible description of the chart. */
		label: string;
		/** Small tile: no margins, smaller points. */
		compact?: boolean;
		maxHeight?: number;
		radius?: number;
		/** Extra CSS class per point (e.g. 'border', 'faded', 'hollow', 'hidden'). */
		pointClass?: (i: number) => string;
		under?: Snippet<[PlotScales]>;
		over?: Snippet<[PlotScales]>;
		onpick?: (x: number, y: number, e: MouseEvent) => void;
	} = $props();

	let width = $state(0);
	const height = $derived(Math.max(120, Math.min(width || 300, maxHeight)));
	const margin = $derived(
		compact ? { top: 4, right: 4, bottom: 4, left: 4 } : { top: 8, right: 8, bottom: 8, left: 8 }
	);
	const r = $derived(radius ?? (compact ? 2.2 : X.length > 300 ? 3.6 : 4.2));
	let area = $state<SVGRectElement>();

	function pick(e: MouseEvent, sc: PlotScales) {
		if (!onpick || !area) return;
		const box = area.getBoundingClientRect();
		const px = ((e.clientX - box.left) / box.width) * sc.innerWidth;
		const py = ((e.clientY - box.top) / box.height) * sc.innerHeight;
		onpick(sc.x.invert(px), sc.y.invert(py), e);
	}
</script>

<div class="frame" class:compact bind:clientWidth={width} style:max-width="{maxHeight}px">
	<Chart {label} {height} {margin}>
		{#snippet children({ innerWidth, innerHeight })}
			{@const size = Math.min(innerWidth, innerHeight)}
			{@const sc = {
				x: scaleLinear().domain([SHAPE_MIN, SHAPE_MAX]).range([0, size]),
				y: scaleLinear().domain([SHAPE_MIN, SHAPE_MAX]).range([size, 0]),
				innerWidth: size,
				innerHeight: size
			}}
			<rect class="bg" width={size} height={size} />
			{#if onpick}
				<rect
					bind:this={area}
					class="pick"
					width={size}
					height={size}
					role="presentation"
					onclick={(e) => pick(e, sc)}
				/>
			{/if}
			{@render under?.(sc)}
			<g class="pts">
				{#each X as p, i (i)}
					{@const c = labels ? labels[i] : 0}
					<circle
						class="pt {pointClass?.(i) ?? ''}"
						class:noise={c < 0}
						cx={sc.x(p[0])}
						cy={sc.y(p[1])}
						{r}
						style="--c: {labels ? clusterColor(c) : 'var(--series-1)'}"
					/>
				{/each}
			</g>
			{@render over?.(sc)}
		{/snippet}
	</Chart>
</div>

<style>
	.frame {
		width: 100%;
		margin: 0 auto;
	}
	.bg {
		fill: var(--surface);
		stroke: var(--border);
	}
	.pick {
		fill: transparent;
		cursor: crosshair;
	}
	.pts {
		pointer-events: none;
	}
	.pt {
		fill: var(--c);
		stroke: var(--surface);
		stroke-width: 0.8;
		transition:
			fill 0.25s,
			opacity 0.25s;
	}
	.compact .pt {
		stroke-width: 0.4;
	}
	.pt.noise {
		fill: var(--surface);
		stroke: var(--ink-2);
		stroke-width: 1;
	}
	.pt.border {
		opacity: 0.55;
	}
	.pt.hollow {
		fill: var(--surface);
		stroke: var(--c);
		stroke-width: 2;
	}
	.pt.hidden {
		opacity: 0;
	}
	.pt.faded {
		opacity: 0.25;
	}
	.pt.unassigned {
		fill: var(--surface);
		stroke: var(--ink-2);
	}
</style>

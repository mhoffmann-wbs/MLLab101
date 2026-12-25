<script lang="ts" module>
	import type { Point2 } from '#lib/ml/embedding.ts';

	export interface MapLayer {
		map: readonly Point2[];
		color: string;
		/** Drawn weak and not reachable: the reference map behind the one you look at. */
		faded?: boolean;
		/** Draw the points (false when a drag layer draws them instead). Default true. */
		circles?: boolean;
		/** Selecting a point by click, Enter or Space (the topmost layer that has it). */
		selectable?: boolean;
		labels?: boolean;
	}
	export interface MapLink {
		map: readonly Point2[];
		color: string;
	}
</script>

<script lang="ts">
	import type { Snippet } from 'svelte';
	import { scaleLinear, type ScaleLinear } from 'd3';
	import Chart from '#lib/viz/Chart.svelte';
	import { nearestOf } from './setup.ts';

	// A square map of the ingredients: points, their names, and lines from the selected one to its
	// three nearest neighbours. `layer` is a snippet for a draggable layer that draws its own points.
	let {
		label,
		layers,
		links = [],
		names,
		sel,
		onselect,
		extent,
		aria,
		layer
	}: {
		label: string;
		layers: MapLayer[];
		links?: MapLink[];
		names: readonly string[];
		sel: number;
		onselect: (i: number) => void;
		extent: number;
		/** Accessible name of one point: the ingredient and where it is. */
		aria: (i: number, p: Point2) => string;
		layer?: Snippet<
			[
				{
					x: ScaleLinear<number, number>;
					y: ScaleLinear<number, number>;
					innerWidth: number;
					innerHeight: number;
				}
			]
		>;
	} = $props();

	let box = $state(0);
	const height = $derived(Math.round(Math.min(Math.max(box, 260), 460)));
	const labelled = $derived(layers.filter((l) => l.labels).at(-1));
	const margin = { top: 8, right: 8, bottom: 8, left: 8 };
</script>

<div class="wrap" bind:clientWidth={box}>
	<Chart {label} {height} {margin}>
		{#snippet children({ innerWidth, innerHeight })}
			{@const x = scaleLinear().domain([-extent, extent]).range([0, innerWidth])}
			{@const y = scaleLinear().domain([-extent, extent]).range([innerHeight, 0])}
			<rect class="frame" width={innerWidth} height={innerHeight} />
			<line class="cross" x1={x(0)} x2={x(0)} y1="0" y2={innerHeight} />
			<line class="cross" x1="0" x2={innerWidth} y1={y(0)} y2={y(0)} />
			{#each links as link, k (k)}
				{#each nearestOf(link.map, sel) as j (j)}
					<line
						class="link"
						style:stroke={link.color}
						x1={x(link.map[sel][0])}
						y1={y(link.map[sel][1])}
						x2={x(link.map[j][0])}
						y2={y(link.map[j][1])}
					/>
				{/each}
			{/each}
			{#each layers as l, k (k)}
				{#if l.circles !== false}
					{#each l.map as p, i (i)}
						{#if l.faded || !l.selectable}
							<circle
								class="dot"
								class:faded={l.faded}
								style:fill={l.color}
								cx={x(p[0])}
								cy={y(p[1])}
								r="5.5"
							/>
						{:else}
							<circle
								class="dot pick"
								style:fill={l.color}
								cx={x(p[0])}
								cy={y(p[1])}
								r="6.5"
								tabindex="0"
								role="button"
								aria-label={aria(i, p as Point2)}
								aria-pressed={i === sel}
								onclick={() => onselect(i)}
								onfocus={() => onselect(i)}
								onkeydown={(e) => {
									if (e.key === 'Enter' || e.key === ' ') {
										e.preventDefault();
										onselect(i);
									}
								}}
							/>
						{/if}
					{/each}
				{/if}
			{/each}
			{@render layer?.({ x, y, innerWidth, innerHeight })}
			{#if labelled}
				<circle class="ring" cx={x(labelled.map[sel][0])} cy={y(labelled.map[sel][1])} r="11" />
				{#each labelled.map as p, i (i)}
					{@const right = x(p[0]) > innerWidth - 84}
					<text
						class="name"
						class:on={i === sel}
						x={x(p[0]) + (right ? -13 : 13)}
						y={y(p[1]) + 4}
						text-anchor={right ? 'end' : 'start'}>{names[i]}</text
					>
				{/each}
			{/if}
		{/snippet}
	</Chart>
</div>

<style>
	.wrap {
		min-width: 0;
	}
	.frame {
		fill: none;
		stroke: var(--axis);
	}
	.cross {
		stroke: var(--grid);
	}
	.link {
		stroke-width: 2;
		stroke-opacity: 0.55;
	}
	.dot {
		stroke: var(--surface);
		stroke-width: 1.5;
	}
	.dot.faded {
		fill-opacity: 0.3;
		stroke: none;
	}
	.dot.pick {
		cursor: pointer;
	}
	.dot.pick:focus {
		outline: none;
	}
	.dot.pick:focus-visible {
		stroke: var(--ink);
	}
	.ring {
		fill: none;
		stroke: var(--ink);
		stroke-width: 1.5;
		pointer-events: none;
	}
	.name {
		font-size: 11.5px;
		fill: var(--ink);
		pointer-events: none;
		paint-order: stroke;
		stroke: var(--surface);
		stroke-width: 3px;
		stroke-linejoin: round;
	}
	.name.on {
		font-weight: 700;
	}
</style>

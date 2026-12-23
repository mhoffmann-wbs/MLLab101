<script lang="ts" module>
	export interface Margin {
		top: number;
		right: number;
		bottom: number;
		left: number;
	}
	export interface ChartSize {
		width: number;
		height: number;
		/** Plot area without margins. */
		innerWidth: number;
		innerHeight: number;
	}
</script>

<script lang="ts">
	import type { Snippet } from 'svelte';

	// Responsive SVG frame: measures its container and hands the plot-area size to the children.
	let {
		height = 320,
		margin = { top: 16, right: 16, bottom: 44, left: 52 },
		label,
		children
	}: {
		height?: number;
		margin?: Margin;
		/** Accessible description of what the chart shows. */
		label: string;
		children: Snippet<[ChartSize]>;
	} = $props();

	let width = $state(0);
	let svg = $state<SVGSVGElement>();
	// A chart with draggable points is a control group, not a picture; screen readers need to know.
	const interactive = $derived(!!svg?.querySelector('[tabindex]'));
	const size = $derived<ChartSize>({
		width,
		height,
		innerWidth: Math.max(0, width - margin.left - margin.right),
		innerHeight: Math.max(0, height - margin.top - margin.bottom)
	});
</script>

<div class="chart" bind:clientWidth={width} style:height="{height}px">
	{#if width > 0}
		<svg bind:this={svg} {width} {height} role={interactive ? 'group' : 'img'} aria-label={label}>
			<g transform="translate({margin.left},{margin.top})">
				{@render children(size)}
			</g>
		</svg>
	{/if}
</div>

<style>
	.chart {
		width: 100%;
		position: relative;
	}
	svg {
		display: block;
		overflow: visible;
		font-family: var(--font);
	}
</style>

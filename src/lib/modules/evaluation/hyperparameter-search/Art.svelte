<!-- Tile illustration: a heatmap of grid-search scores with the best cell outlined; the cells fill in one by one on hover. -->
<script lang="ts">
	const cols = 5;
	// Mean CV accuracy of each cell (row 0 = largest C), only the shape matters
	const score = [
		[0.55, 0.62, 0.7, 0.66, 0.5],
		[0.6, 0.78, 0.9, 0.8, 0.58],
		[0.55, 0.72, 0.8, 0.74, 0.5],
		[0.5, 0.52, 0.6, 0.55, 0.5]
	];
	const x0 = 40;
	const y0 = 10;
	const w = 32;
	const h = 25;
	const cells = score.flatMap((row, r) =>
		row.map((s, c) => ({ r, c, mix: Math.round(10 + 70 * ((s - 0.5) / 0.4)) }))
	);
</script>

<svg class="art" viewBox="0 0 240 120" aria-hidden="true" focusable="false">
	{#each cells as cell, i (i)}
		<rect
			class="cell"
			style="--i: {cell.r * cols +
				cell.c}; fill: color-mix(in srgb, var(--series-1) {cell.mix}%, var(--surface))"
			x={x0 + cell.c * w + 1}
			y={y0 + cell.r * h + 1}
			width={w - 2}
			height={h - 2}
			rx="3"
		/>
	{/each}
	<rect
		class="best line c2"
		x={x0 + 2 * w + 1}
		y={y0 + 1 * h + 1}
		width={w - 2}
		height={h - 2}
		rx="3"
		fill="none"
		stroke-width="3"
	/>
	<path class="axis" d="M34,8V112H204" />
</svg>

<style>
	.best {
		stroke: var(--series-2);
	}
	@media (prefers-reduced-motion: no-preference) {
		:global(.tile:is(:hover, :focus-visible)) .cell {
			animation: fill-in 0.3s ease-out calc(var(--i) * 45ms) both;
		}
		:global(.tile:is(:hover, :focus-visible)) .best {
			animation: fill-in 0.3s ease-out 1.1s both;
		}
	}
	@keyframes fill-in {
		from {
			opacity: 0;
		}
	}
</style>

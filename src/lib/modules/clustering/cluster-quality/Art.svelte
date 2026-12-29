<!-- Tile illustration: two groups of points beside their silhouette diagram; on hover the bars grow from zero. -->
<script lang="ts">
	import { ART_H, ART_W } from '#lib/ui/art.ts';

	const dots = [
		{
			c: 'c1',
			pts: [
				[34, 34],
				[52, 26],
				[44, 48],
				[60, 42],
				[30, 54]
			]
		},
		{
			c: 'c2',
			pts: [
				[80, 76],
				[96, 70],
				[88, 92],
				[104, 86],
				[74, 94]
			]
		}
	];
	/** Silhouette bars (0…1 of the bar width), sorted within each group; one is negative. */
	const bars = [
		{ c: 'c1', v: [0.86, 0.8, 0.74, 0.62, 0.41] },
		{ c: 'c2', v: [0.84, 0.77, 0.66, 0.5, -0.18] }
	];
	const X0 = 150;
	const W = 66;
</script>

<svg class="art" viewBox="0 0 {ART_W} {ART_H}" aria-hidden="true" focusable="false">
	<path class="axis" d="M16,8V108H124" />
	{#each dots as g (g.c)}
		{#each g.pts as [x, y], i (i)}
			<circle class="dot {g.c}" cx={x} cy={y} r="4" />
		{/each}
	{/each}
	{#each bars as g, j (g.c)}
		{#each g.v as v, i (i)}
			<rect
				class="bar {g.c}"
				x={v < 0 ? X0 + v * W : X0}
				y={14 + j * 48 + i * 8}
				width={Math.abs(v) * W}
				height="6"
				style="transform-origin: {X0}px 0"
			/>
		{/each}
	{/each}
	<path class="axis" d="M{X0},8V108" />
	<path class="mean" d="M{X0 + 0.6 * W},8V108" />
</svg>

<style>
	.bar {
		fill: var(--c);
	}
	.mean {
		stroke: var(--ink);
		stroke-width: 1.5;
		stroke-dasharray: 4 3;
		fill: none;
	}
	@media (prefers-reduced-motion: no-preference) {
		:global(.tile:is(:hover, :focus-visible)) .bar {
			animation: grow 0.9s cubic-bezier(0.34, 1.2, 0.64, 1) both;
		}
	}
	@keyframes grow {
		from {
			transform: scaleX(0);
		}
	}
</style>

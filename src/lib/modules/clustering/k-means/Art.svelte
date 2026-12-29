<!-- Tile illustration: stops in three groups with a depot in each; on hover the depots slide into place from off to the side. -->
<script lang="ts">
	import { ART_H, ART_W } from '#lib/ui/art.ts';

	const groups = [
		{
			c: 'c1',
			cx: 56,
			cy: 40,
			dx: 40,
			dy: 36,
			pts: [
				[40, 28],
				[70, 30],
				[50, 54],
				[72, 52],
				[58, 38]
			]
		},
		{
			c: 'c2',
			cx: 176,
			cy: 38,
			dx: -50,
			dy: 40,
			pts: [
				[160, 24],
				[192, 30],
				[170, 52],
				[196, 50],
				[178, 36]
			]
		},
		{
			c: 'c3',
			cx: 118,
			cy: 84,
			dx: 56,
			dy: -30,
			pts: [
				[100, 78],
				[132, 76],
				[112, 96],
				[136, 94],
				[120, 84]
			]
		}
	];
</script>

<svg class="art" viewBox="0 0 {ART_W} {ART_H}" aria-hidden="true" focusable="false">
	<path class="axis" d="M16,8V108H224" />
	{#each groups as g (g.c)}
		{#each g.pts as [x, y], i (i)}
			<circle class="dot {g.c}" cx={x} cy={y} r="4" />
		{/each}
		<g class="depot" style="--dx: {g.dx}px; --dy: {g.dy}px">
			<circle class="mark {g.c}" cx={g.cx} cy={g.cy} r="7" />
		</g>
	{/each}
</svg>

<style>
	.mark {
		fill: var(--c);
		stroke: var(--ink);
		stroke-width: 2;
	}
	@media (prefers-reduced-motion: no-preference) {
		:global(.tile:is(:hover, :focus-visible)) .depot {
			animation: slide 0.9s cubic-bezier(0.34, 1.2, 0.64, 1) both;
		}
	}
	@keyframes slide {
		from {
			transform: translate(var(--dx), var(--dy));
		}
	}
</style>

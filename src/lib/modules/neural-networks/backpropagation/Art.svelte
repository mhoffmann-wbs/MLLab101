<!-- Tile illustration: a 2-2-1 network; the orange backward signal runs from the output to the inputs, drawn in full at rest and sweeping right to left on hover. -->
<script lang="ts">
	import { ART_H, ART_W } from '#lib/ui/art.ts';

	const xs = [48, 120, 192];
	const ys = [[40, 80], [40, 80], [60]];
	const edges = [0, 1].flatMap((l) =>
		ys[l].flatMap((y1) => ys[l + 1].map((y2) => ({ l, x1: xs[l], y1, x2: xs[l + 1], y2 })))
	);
</script>

<svg class="art" viewBox="0 0 {ART_W} {ART_H}" aria-hidden="true" focusable="false">
	{#each edges as e, i (i)}
		<line class="line c1 base" x1={e.x1} y1={e.y1} x2={e.x2} y2={e.y2} />
	{/each}
	{#each edges as e, i (i)}
		<line
			class="line c2 back"
			class:l0={e.l === 0}
			x1={e.x2}
			y1={e.y2}
			x2={e.x1}
			y2={e.y1}
			pathLength="1"
		/>
	{/each}
	{#each xs as x, l (l)}
		{#each ys[l] as y, i (i)}
			<circle class="ink" cx={x} cy={y} r="9" />
		{/each}
	{/each}
</svg>

<style>
	.base {
		stroke-width: 1.8;
		opacity: 0.55;
	}
	.back {
		stroke-width: 2.5;
		stroke-dasharray: 1 0;
	}
	@media (prefers-reduced-motion: no-preference) {
		:global(.tile:is(:hover, :focus-visible)) .back {
			stroke-dasharray: 1;
			animation: sweep 0.7s ease-out both;
		}
		:global(.tile:is(:hover, :focus-visible)) .back.l0 {
			animation-delay: 0.6s;
		}
	}
	@keyframes sweep {
		from {
			stroke-dashoffset: 1;
		}
		to {
			stroke-dashoffset: 0;
		}
	}
</style>

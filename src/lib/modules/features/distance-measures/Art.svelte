<!-- Tile illustration: the three classic neighbourhoods of one point (diamond, circle, square) at the same radius. -->
<script lang="ts">
	import { ART_H, ART_W } from '#lib/ui/art.ts';

	const q = { x: 120, y: 60 };
	const r = 38;
	const pts = [
		[40, 28],
		[62, 92],
		[82, 50],
		[150, 30],
		[176, 84],
		[200, 46],
		[104, 100],
		[148, 66]
	];
</script>

<svg class="art" viewBox="0 0 {ART_W} {ART_H}" aria-hidden="true" focusable="false">
	<path class="axis" d="M16,8V108H224" />
	{#each pts as [x, y], i (i)}<circle class="dot c1" cx={x} cy={y} r="4" />{/each}
	<g class="pop" style="--i: 2"
		><rect class="shape c4" x={q.x - r} y={q.y - r} width={2 * r} height={2 * r} /></g
	>
	<g class="pop" style="--i: 1"><circle class="shape c2" cx={q.x} cy={q.y} {r} /></g>
	<g class="pop" style="--i: 0"
		><path
			class="shape c3"
			d="M{q.x},{q.y - r}L{q.x + r},{q.y}L{q.x},{q.y + r}L{q.x - r},{q.y}Z"
		/></g
	>
	<circle class="dot" style="--c: var(--ink)" cx={q.x} cy={q.y} r="5.5" />
</svg>

<style>
	.shape {
		fill: none;
		stroke: var(--c);
		stroke-width: 2;
		stroke-dasharray: 5 4;
	}
</style>

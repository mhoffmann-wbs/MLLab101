<!-- Tile illustration: an hourglass of units, wide, narrowing to two, widening again. The two middle units pop in on hover. -->
<script lang="ts">
	import { ART_H } from '#lib/ui/art.ts';

	const cols = [
		{ x: 36, n: 7 },
		{ x: 82, n: 4 },
		{ x: 120, n: 2 },
		{ x: 158, n: 4 },
		{ x: 204, n: 7 }
	];
	const gap = 14;
	const ys = (n: number) =>
		Array.from({ length: n }, (_, i) => ART_H / 2 + (i - (n - 1) / 2) * gap);
	const layers = cols.map((c) => ({ x: c.x, ys: ys(c.n) }));
	const links = layers
		.slice(0, -1)
		.flatMap((a, k) =>
			a.ys.flatMap((y0) => layers[k + 1].ys.map((y1) => ({ x0: a.x, y0, x1: layers[k + 1].x, y1 })))
		);
</script>

<svg class="art" viewBox="0 0 240 120" aria-hidden="true" focusable="false">
	<g class="guide">
		{#each links as l, i (i)}
			<line x1={l.x0} y1={l.y0} x2={l.x1} y2={l.y1} />
		{/each}
	</g>
	{#each layers as layer, k (k)}
		{#each layer.ys as y, j (j)}
			{#if k === 2}
				<circle class="dot c2 pop" style="--i: {j}" cx={layer.x} cy={y} r="7" />
			{:else}
				<circle class="dot c1" cx={layer.x} cy={y} r="4.5" />
			{/if}
		{/each}
	{/each}
</svg>

<style>
	.guide line {
		stroke: var(--ink-2);
		stroke-opacity: 0.35;
		stroke-width: 0.8;
		stroke-dasharray: none;
	}
</style>

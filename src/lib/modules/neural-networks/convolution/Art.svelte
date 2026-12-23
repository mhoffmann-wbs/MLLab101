<!-- Tile illustration: a 3×3 window sliding over a small picture of a stroke; on hover it moves from the left edge to the right. -->
<script lang="ts">
	import { ART_H, ART_W } from '#lib/ui/art.ts';

	const S = 15;
	const inX = 26;
	const inY = 15;
	const outX = 152;
	const outY = 30;
	const ink = new Set(['0,3', '1,3', '2,3', '3,3', '4,3', '5,3', '1,2']);
	const cells = Array.from({ length: 36 }, (_, i) => ({ r: Math.floor(i / 6), c: i % 6 }));
	const out = Array.from({ length: 16 }, (_, i) => ({ r: Math.floor(i / 4), c: i % 4 }));
	const strong = (c: number) => c === 1 || c === 2;
</script>

<svg class="art" viewBox="0 0 {ART_W} {ART_H}" aria-hidden="true" focusable="false">
	{#each cells as { r, c } (`${r},${c}`)}
		<rect
			class="cell"
			class:on={ink.has(`${r},${c}`)}
			x={inX + c * S}
			y={inY + r * S}
			width={S}
			height={S}
		/>
	{/each}
	{#each out as { r, c } (`o${r},${c}`)}
		<rect class="out" class:hi={strong(c)} x={outX + c * S} y={outY + r * S} width={S} height={S} />
	{/each}
	<path class="line" d="M122,60 h18 m-6,-5 l6,5 l-6,5" />
	<g class="move" style="--x0: 0px; --x1: 45px">
		<rect class="soft c2" x={inX} y={inY + 15} width={S * 3} height={S * 3} />
		<rect class="win" x={inX} y={inY + 15} width={S * 3} height={S * 3} />
	</g>
</svg>

<style>
	.cell {
		fill: var(--surface-2);
		stroke: var(--surface);
		stroke-width: 1;
	}
	.cell.on {
		fill: var(--ink-2);
	}
	.out {
		fill: var(--surface-2);
		stroke: var(--surface);
		stroke-width: 1;
	}
	.out.hi {
		fill: color-mix(in srgb, var(--series-2) 55%, var(--surface));
	}
	.win {
		fill: none;
		stroke: var(--series-2);
		stroke-width: 2.5;
	}
	.line {
		stroke: var(--ink-2);
		stroke-width: 2;
	}
</style>

<!-- Tile illustration: a 14×14 pixel "7", a 3×3 window that slides over it on hover, and two stacks of ever smaller feature maps. -->
<script lang="ts">
	import { ART_H, ART_W } from '#lib/ui/art.ts';

	const N = 14;
	const S = 5.5;
	const x0 = 8;
	const y0 = (ART_H - N * S) / 2;
	// A 14×14 "7": lit pixels per row.
	const range = (a: number, b: number) => Array.from({ length: b - a + 1 }, (_, i) => a + i);
	const ON = [
		[],
		range(2, 11),
		range(2, 11),
		[10, 11],
		[9, 10],
		[9, 10],
		[8, 9],
		[8, 9],
		[7, 8],
		[7, 8],
		[6, 7],
		[6, 7],
		[6, 7],
		[]
	];
	const lit = new Set(ON.flatMap((cols, r) => cols.map((c) => `${r},${c}`)));
	const cells = Array.from({ length: N * N }, (_, i) => ({ r: Math.floor(i / N), c: i % N }));
	/** Stacked maps: [x, y, size of a cell, grid size, strong cells]. */
	const stacks = [
		{
			x: 106,
			y: 38,
			cell: 5,
			n: 7,
			hi: new Set(['1,2', '1,3', '1,4', '1,5', '2,5', '3,4', '4,4', '5,3'])
		},
		{ x: 186, y: 48, cell: 9, n: 3, hi: new Set(['0,1', '0,2', '1,1']) }
	];
	const layers = [2, 1, 0];
</script>

<svg class="art" viewBox="0 0 {ART_W} {ART_H}" aria-hidden="true" focusable="false">
	{#each cells as { r, c } (`${r},${c}`)}
		<rect
			class="cell"
			class:on={lit.has(`${r},${c}`)}
			x={x0 + c * S}
			y={y0 + r * S}
			width={S}
			height={S}
		/>
	{/each}
	<g class="move" style="--x0: 0px; --x1: 44px">
		<rect class="win" x={x0} y={y0 + 2 * S} width={S * 3} height={S * 3} />
	</g>
	<path class="line" d="M88,60 h10 m-4,-4 l4,4 l-4,4" />
	<path class="line" d="M154,60 h24 m-4,-4 l4,4 l-4,4" />
	{#each stacks as s, i (i)}
		{#each layers as k (k)}
			<g transform="translate({s.x + k * 6} {s.y - k * 6})">
				{#each Array.from( { length: s.n * s.n }, (_, j) => ({ r: Math.floor(j / s.n), c: j % s.n }) ) as { r, c } (`${r},${c}`)}
					<rect
						class="cell"
						class:hi={k === 0 && s.hi.has(`${r},${c}`)}
						x={c * s.cell}
						y={r * s.cell}
						width={s.cell}
						height={s.cell}
					/>
				{/each}
			</g>
		{/each}
	{/each}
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
	.cell.hi {
		fill: color-mix(in srgb, var(--series-2) 60%, var(--surface));
	}
	.win {
		fill: none;
		stroke: var(--series-2);
		stroke-width: 2.5;
	}
	.line {
		stroke: var(--ink-2);
		stroke-width: 2;
		fill: none;
	}
</style>

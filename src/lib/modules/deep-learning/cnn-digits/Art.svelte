<!-- Tile illustration: a pixel "7", a 3×3 window that slides over it on hover, and two stacks of ever smaller feature maps. -->
<script lang="ts">
	import { ART_H, ART_W } from '#lib/ui/art.ts';

	const S = 9;
	const x0 = 10;
	const y0 = (ART_H - 8 * S) / 2;
	// An 8×8 "7": lit pixels per row.
	const ON = [[0, 1, 2, 3, 4, 5], [5], [4, 5], [4], [3, 4], [3], [2, 3], [2]];
	const lit = new Set(ON.flatMap((cols, r) => cols.map((c) => `${r},${c}`)));
	const cells = Array.from({ length: 64 }, (_, i) => ({ r: Math.floor(i / 8), c: i % 8 }));
	/** Stacked maps: [x, y, size of a cell, grid size, strong cells]. */
	const stacks = [
		{ x: 104, y: 40, cell: 9, n: 4, hi: new Set(['0,1', '0,2', '1,2', '2,3', '3,3']) },
		{ x: 188, y: 46, cell: 11, n: 2, hi: new Set(['0,1', '1,0']) }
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
	<g class="move" style="--x0: 0px; --x1: 36px">
		<rect class="win" x={x0} y={y0 + S} width={S * 3} height={S * 3} />
	</g>
	<path class="line" d="M92,60 h8 m-4,-4 l4,4 l-4,4" />
	<path class="line" d="M146,60 h34 m-4,-4 l4,4 l-4,4" />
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

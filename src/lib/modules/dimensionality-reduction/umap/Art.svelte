<!-- Tile illustration: a neighbour graph laid out as three tight groups, tied by a few weaker edges between them; on hover the edges draw themselves first, then the points appear. -->
<script lang="ts">
	import { ART_H, ART_W } from '#lib/ui/art.ts';

	const groups = [
		{ c: 'c1', x: 58, y: 44 },
		{ c: 'c4', x: 182, y: 40 },
		{ c: 'c7', x: 120, y: 88 }
	];
	const offsets: [number, number][] = [
		[-14, -8],
		[2, -15],
		[15, -3],
		[-6, 10],
		[10, 12]
	];
	// Edges inside a group (strong) and between groups (weak), as [group, point] pairs
	const inner: [number, number][] = [
		[0, 1],
		[1, 2],
		[0, 3],
		[3, 4],
		[2, 4],
		[1, 3]
	];
	const bridges: [[number, number], [number, number]][] = [
		[
			[0, 4],
			[2, 0]
		],
		[
			[2, 2],
			[1, 3]
		]
	];
	const at = (g: number, i: number) => ({
		x: groups[g].x + offsets[i][0],
		y: groups[g].y + offsets[i][1]
	});
</script>

<svg class="art" viewBox="0 0 {ART_W} {ART_H}" aria-hidden="true" focusable="false">
	{#each bridges as [p, q], k (k)}
		{@const a = at(...p)}
		{@const b = at(...q)}
		<line
			class="line draw bridge"
			style="--d: {0.5 + k * 0.1}s"
			x1={a.x}
			y1={a.y}
			x2={b.x}
			y2={b.y}
			pathLength="1"
		/>
	{/each}
	{#each groups as g, gi (g.c)}
		{#each inner as [i, j], k (k)}
			{@const a = at(gi, i)}
			{@const b = at(gi, j)}
			<line
				class="line draw edge {g.c}"
				style="--d: {gi * 0.12 + k * 0.03}s"
				x1={a.x}
				y1={a.y}
				x2={b.x}
				y2={b.y}
				pathLength="1"
			/>
		{/each}
	{/each}
	{#each groups as g, gi (g.c)}
		{#each offsets.map((_o, i) => i) as i (i)}
			{@const p = at(gi, i)}
			<circle class="dot pop {g.c}" style="--i: {12 + gi * 5 + i}" cx={p.x} cy={p.y} r="5" />
		{/each}
	{/each}
</svg>

<style>
	.edge {
		stroke-width: 2;
		stroke-opacity: 0.7;
	}
	.bridge {
		stroke: var(--muted);
		stroke-width: 1.2;
	}
</style>

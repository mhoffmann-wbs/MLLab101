<!-- Tile illustration: a tilted valley; plain gradient descent zig-zags across it, momentum runs along it. -->
<script lang="ts">
	const cx = 120;
	const cy = 60;
	const radii = [96, 74, 54, 36, 20];
	/** Zig-zag of plain gradient descent, upper left to the centre. */
	const zig: [number, number][] = [
		[46, 18],
		[66, 58],
		[78, 30],
		[94, 62],
		[102, 44],
		[112, 62],
		[116, 54],
		[120, 60]
	];
	/** Momentum: a smooth, slightly overshooting curve. */
	const smooth = 'M46,18C70,44 96,52 130,64C140,66 128,57 120,60';
	const zigD = 'M' + zig.map(([x, y]) => `${x},${y}`).join('L');
</script>

<svg class="art" viewBox="0 0 240 120" aria-hidden="true" focusable="false">
	<g transform="rotate(-25 {cx} {cy})">
		{#each radii as r, i (i)}
			<ellipse
				class="soft c1"
				stroke="var(--c)"
				stroke-width="1.2"
				{cx}
				{cy}
				rx={r}
				ry={r * 0.28}
				style="fill-opacity: {0.5 + i * 0.25}"
			/>
		{/each}
	</g>
	<path class="line c4 draw" style="--d: 0.1s; stroke-width: 1.6" pathLength="1" d={zigD} />
	<path class="line c2 draw" style="--d: 0.5s; stroke-width: 2.2" pathLength="1" d={smooth} />
	<circle class="dot c3" cx={zig[0][0]} cy={zig[0][1]} r="4.5" />
	<circle class="dot c2 fade" style="--d: 1.2s" {cx} {cy} r="4.5" />
</svg>

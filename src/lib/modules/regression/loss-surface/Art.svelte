<!-- Tile illustration: nested contour ellipses and a dotted path that descends to the centre. -->
<script lang="ts">
	const cx = 120;
	const cy = 56;
	const radii = [86, 66, 48, 32, 18];
	/** Path points from the upper left down to the valley floor, then along it. */
	const steps: [number, number][] = [
		[52, 22],
		[78, 66],
		[96, 40],
		[108, 58],
		[114, 50],
		[118, 56],
		[120, 56]
	];
	const d = 'M' + steps.map(([x, y]) => `${x},${y}`).join('L');
</script>

<svg class="art" viewBox="0 0 240 120" aria-hidden="true" focusable="false">
	<g transform="rotate(-20 {cx} {cy})">
		{#each radii as r, i (i)}
			<ellipse
				class="soft c1"
				stroke="var(--c)"
				stroke-width="1.2"
				{cx}
				{cy}
				rx={r}
				ry={r * 0.3}
				style="fill-opacity: {0.5 + i * 0.25}"
			/>
		{/each}
	</g>
	<path class="line c2 draw" style="--d: 0.1s; stroke-width: 1.8" pathLength="1" {d} />
	{#each steps as [x, y], i (i)}
		<circle class="dot c2 fade" style="--d: {0.1 + i * 0.13}s" cx={x} cy={y} r="3" />
	{/each}
	<circle class="dot c3" cx={steps[0][0]} cy={steps[0][1]} r="4.5" />
	<circle class="dot c2" {cx} {cy} r="4.5" />
</svg>

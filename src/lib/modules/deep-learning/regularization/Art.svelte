<!-- Tile illustration: three layers of units, some switched off (hollow), the connections only run between the units that are on. -->
<script lang="ts">
	const xs = [48, 120, 192];
	const ys = [18, 38, 58, 78, 98];
	/** Switched-off units per column, as row indices. */
	const off = [[2], [0, 3], [1]];
	const on = xs.map((_, c) => ys.map((_, r) => r).filter((r) => !off[c].includes(r)));
	const links = on
		.slice(0, -1)
		.flatMap((rows, c) =>
			rows.flatMap((r) =>
				on[c + 1].map((s) => ({ x1: xs[c], y1: ys[r], x2: xs[c + 1], y2: ys[s] }))
			)
		);
</script>

<svg class="art" viewBox="0 0 240 120" aria-hidden="true" focusable="false">
	{#each links as l, i (i)}
		<line
			class="fade"
			style="--d: {0.2 + (i % 5) * 0.06}s; stroke: var(--axis); stroke-width: 1.5"
			x1={l.x1}
			y1={l.y1}
			x2={l.x2}
			y2={l.y2}
		/>
	{/each}
	{#each xs as x, c (c)}
		{#each ys as y, r (r)}
			{#if off[c].includes(r)}
				<circle
					class="ink pop"
					style="--i: {c * 5 + r}"
					cx={x}
					cy={y}
					r="7"
					stroke-dasharray="3 2.5"
				/>
			{:else}
				<circle class="dot pop c3" style="--i: {c * 5 + r}" cx={x} cy={y} r="7" />
			{/if}
		{/each}
	{/each}
</svg>

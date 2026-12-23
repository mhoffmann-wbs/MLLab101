<!-- Tile illustration: a pixel "7", a small network, and ten probability bars of which the 7 is tallest; on hover the bars grow. -->
<script lang="ts">
	import { ART_H } from '#lib/ui/art.ts';

	// An 8×8 "7": rows of lit pixels.
	const ON = [[0, 1, 2, 3, 4, 5], [5], [4, 5], [4], [3, 4], [3], [2, 3], [2]];
	const cell = 8;
	const x0 = 8;
	const y0 = (ART_H - 8 * cell) / 2;
	const hidden = [24, 44, 64, 84, 104];
	const inputs = [34, 60, 86];
	const bars = [8, 5, 6, 4, 10, 7, 5, 46, 6, 9];
</script>

<svg class="art" viewBox="0 0 240 120" aria-hidden="true" focusable="false">
	<rect class="axis" x={x0} y={y0} width={8 * cell} height={8 * cell} />
	{#each ON as cols, r (r)}
		{#each cols as c (c)}
			<rect class="fill c1" x={x0 + c * cell} y={y0 + r * cell} width={cell} height={cell} />
		{/each}
	{/each}
	{#each inputs as y (y)}
		{#each hidden as h (h)}
			<line
				class="guide"
				style="stroke-dasharray: none; stroke-width: 0.6; opacity: 0.5"
				x1="80"
				y1={y}
				x2="122"
				y2={h}
			/>
		{/each}
	{/each}
	{#each hidden as h (h)}
		<circle class="ink" cx="122" cy={h} r="5" />
		<line
			class="guide"
			style="stroke-dasharray: none; stroke-width: 0.6; opacity: 0.5"
			x1="122"
			y1={h}
			x2="158"
			y2="64"
		/>
	{/each}
	{#each inputs as y (y)}
		<circle class="ink" cx="80" cy={y} r="5" />
	{/each}
	<circle class="ink" cx="158" cy="64" r="5" />
	{#each bars as b, i (i)}
		<rect
			class="fill grow {i === 7 ? 'c2' : 'c1'}"
			style="--i: {i}"
			x={176 + i * 6}
			y={104 - b}
			width="4.5"
			height={b}
		/>
	{/each}
	<line class="axis" x1="174" y1="104" x2="236" y2="104" />
</svg>

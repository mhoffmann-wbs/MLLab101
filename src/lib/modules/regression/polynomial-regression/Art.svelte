<!-- Tile illustration: dots with a smooth U curve at rest; on hover a wiggly overfitting curve threads through them. -->
<script lang="ts">
	import { curveCatmullRom, line } from 'd3';
	import { ART_H, ART_W, polyline } from '#lib/ui/art.ts';

	const smooth = (x: number) => 40 + 0.0042 * (x - 120) ** 2;
	const xs = [34, 52, 72, 92, 112, 132, 150, 170, 190, 206];
	const noise = [10, -12, 8, -9, 11, -7, 10, -11, 9, -8];
	const pts = xs.map((x, i) => ({ x, y: smooth(x) + noise[i] }));

	const curve = polyline(
		Array.from({ length: 45 }, (_, i) => [22 + i * 4.5, smooth(22 + i * 4.5)])
	);
	const wiggle = line<[number, number]>().curve(curveCatmullRom.alpha(0.5))([
		[22, 8],
		...pts.map((p): [number, number] => [p.x, p.y]),
		[218, 12]
	]);
</script>

<svg class="art" viewBox="0 0 {ART_W} {ART_H}" aria-hidden="true" focusable="false">
	<path class="axis" d="M16,8V108H224" />
	<path class="line c2 draw" pathLength="1" style="--d: 0.1s" d={curve} />
	<path class="line bad dashed reveal" style="--d: 0.3s" d={wiggle} />
	{#each pts as p, i (i)}
		{#if i % 2}
			<circle class="ink" cx={p.x} cy={p.y} r="4" />
		{:else}
			<circle class="dot c1" cx={p.x} cy={p.y} r="4" />
		{/if}
	{/each}
</svg>

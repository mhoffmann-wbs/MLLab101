<!-- Tile illustration: dots in five folds; at rest one fold's points are rings (test) with the curve fitted on the rest; on hover the test fold moves along. -->
<script lang="ts">
	import { ART_H, ART_W, polyline } from '#lib/ui/art.ts';

	const smooth = (x: number) => 78 - 0.0042 * (x - 120) ** 2;
	const xs = [32, 48, 64, 82, 100, 118, 136, 154, 172, 190, 206];
	const noise = [9, -10, 8, -9, 10, -7, 9, -10, 8, -9, 7];
	const pts = xs.map((x, i) => ({ x, y: smooth(x) + noise[i] }));
	const curve = polyline(
		Array.from({ length: 45 }, (_, i) => [22 + i * 4.5, smooth(22 + i * 4.5)])
	);
	// Test fold at rest: points 2, 5, 8; on hover it hops to points 0, 3, 6, 9 (shown through the reveal layer)
	const rest = [2, 5, 8];
	const hover = [0, 3, 6, 9];
</script>

<svg class="art" viewBox="0 0 {ART_W} {ART_H}" aria-hidden="true" focusable="false">
	<path class="axis" d="M16,8V108H224" />
	<path class="line c2 draw" pathLength="1" style="--d: 0.1s" d={curve} />
	{#each pts as p, i (i)}
		{#if rest.includes(i)}
			<circle class="ink" cx={p.x} cy={p.y} r="4.5" />
		{:else}
			<circle class="dot c1" cx={p.x} cy={p.y} r="4" />
		{/if}
	{/each}
	{#each hover as i (i)}
		<circle class="ink reveal" style="--d: 0.2s" cx={pts[i].x} cy={pts[i].y} r="5.5" />
	{/each}
</svg>

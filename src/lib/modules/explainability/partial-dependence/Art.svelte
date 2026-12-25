<!-- Tile illustration: a fan of thin ICE lines draws, then their average (orange) appears on top. -->
<script lang="ts">
	import { ART_H, ART_W, polyline } from '#lib/ui/art.ts';

	const xs = Array.from({ length: 21 }, (_, k) => 24 + k * 9.5);
	const curve = (mid: number, top: number, bottom: number) =>
		polyline(xs.map((x, k) => [x, bottom - (bottom - top) / (1 + Math.exp(-(k - mid) / 1.8))]));
	const ice = [
		curve(5, 30, 98),
		curve(7, 24, 92),
		curve(9, 36, 100),
		curve(10, 20, 86),
		curve(12, 34, 94),
		curve(14, 28, 98),
		curve(8, 44, 100),
		curve(11, 38, 90)
	];
	const avg = polyline(
		xs.map((x, k) => [x, 96 - 66 / (1 + Math.exp(-(k - 9.5) / 3.2))] as [number, number])
	);
</script>

<svg class="art" viewBox="0 0 {ART_W} {ART_H}" aria-hidden="true" focusable="false">
	<path class="axis" d="M16,8V108H224" />
	{#each ice as d, i (i)}
		<path
			class="line c1 draw"
			style="--d: {0.05 + i * 0.07}s; opacity: 0.45"
			stroke-width="1.5"
			pathLength="1"
			{d}
		/>
	{/each}
	<path class="line c2 draw" style="--d: 0.75s" stroke-width="4" pathLength="1" d={avg} />
</svg>

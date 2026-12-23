<!-- Tile illustration: a fan of wiggly fitted curves with their calm average (bold) on the truth; on hover the curves fade in one by one. -->
<script lang="ts">
	import { ART_H, ART_W, polyline } from '#lib/ui/art.ts';

	const truth = (x: number) => 40 + 0.0042 * (x - 120) ** 2;
	const xs = Array.from({ length: 45 }, (_, i) => 22 + i * 4.5);
	const curves = [
		[9, -7, 6],
		[-8, 9, -5],
		[6, 8, -9],
		[-10, -6, 7],
		[7, -9, -6]
	].map(([a, b, c]) =>
		polyline(
			xs.map((x): [number, number] => {
				const t = (x - 22) / 196;
				const w = a * Math.sin(t * 9 + b) + c * Math.cos(t * 5) + (a * (t - 0.5) ** 2 * 40) / 4;
				return [x, truth(x) + w];
			})
		)
	);
	const mean = polyline(xs.map((x): [number, number] => [x, truth(x)]));
</script>

<svg class="art" viewBox="0 0 {ART_W} {ART_H}" aria-hidden="true" focusable="false">
	<path class="axis" d="M16,8V108H224" />
	{#each curves as d, i (i)}
		<path
			class="line c2 fade"
			style="--d: {0.1 + i * 0.12}s"
			stroke-opacity="0.5"
			stroke-width="1.5"
			{d}
		/>
	{/each}
	<path class="line c3 draw" pathLength="1" style="--d: 0.1s" stroke-width="3.5" d={mean} />
</svg>

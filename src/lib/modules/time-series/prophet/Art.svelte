<!-- Tile illustration: a bent trend, a yearly wave and two holiday dips add up to the full curve; on hover the parts draw in. -->
<script lang="ts">
	import { polyline } from '#lib/ui/art.ts';

	const X0 = 18;
	const X1 = 222;
	const trend = (x: number) => (x < 112 ? 84 - 0.16 * (x - X0) : 84 - 0.16 * 94 - 0.42 * (x - 112));
	const wave = (x: number) => 7 * Math.sin(((x - X0) / (X1 - X0)) * 4 * Math.PI);
	const dip = (x: number) =>
		22 * Math.exp(-(((x - 44) / 2.4) ** 2)) + 22 * Math.exp(-(((x - 204) / 2.4) ** 2));
	const xs = Array.from({ length: 103 }, (_, i) => X0 + i * 2);
	const trendPath = polyline(xs.map((x) => [x, trend(x)]));
	const fullPath = polyline(xs.map((x) => [x, trend(x) + wave(x) + dip(x)]));
	const wavePath = polyline(xs.map((x) => [x, 104 + wave(x) * 0.5]));
</script>

<svg class="art" viewBox="0 0 240 120" aria-hidden="true" focusable="false">
	<path class="axis" d="M16,8V108H224" />
	<path class="line c3 dashed fade" style="--d: 0.2s" opacity="0.7" d={wavePath} />
	<path class="line c1 draw" pathLength="1" style="--d: 0s" d={trendPath} />
	<path class="line c2 draw" pathLength="1" style="--d: 0.7s" d={fullPath} />
</svg>

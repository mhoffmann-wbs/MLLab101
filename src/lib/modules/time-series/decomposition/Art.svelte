<!-- Tile illustration: a wavy series over a rising trend; on hover the wave separates from the trend. -->
<script lang="ts">
	import { ART_H, ART_W, polyline } from '#lib/ui/art.ts';

	const xs = Array.from({ length: 41 }, (_, i) => 22 + i * 4.9);
	const trend = (x: number) => 60 - 0.2 * (x - 22);
	const wave = (x: number) => 9 * Math.sin(((x - 22) / 49) * Math.PI * 2);
	const total = polyline(xs.map((x) => [x, trend(x) + wave(x)]));
	const trendPath = polyline(xs.map((x) => [x, trend(x)]));
	const seasonPath = polyline(xs.map((x) => [x, 94 + wave(x) * 0.7]));
</script>

<svg class="art" viewBox="0 0 {ART_W} {ART_H}" aria-hidden="true" focusable="false">
	<path class="axis" d="M16,8V108H224" />
	<path class="line c1 whole" d={total} />
	<path class="line c2 dashed trend" d={trendPath} />
	<g class="wave">
		<path class="line c3 season" d={seasonPath} />
	</g>
</svg>

<style>
	.whole {
		stroke-width: 2.5;
	}
	.trend {
		stroke-width: 2;
	}
	.season {
		stroke-width: 2;
	}
	.wave {
		transform: translateY(0);
	}
	@media (prefers-reduced-motion: no-preference) {
		:global(.tile:is(:hover, :focus-visible)) .whole {
			animation: lift 0.9s cubic-bezier(0.34, 1.2, 0.64, 1) both;
		}
		:global(.tile:is(:hover, :focus-visible)) .wave {
			animation: drop 0.9s cubic-bezier(0.34, 1.2, 0.64, 1) both;
		}
	}
	@keyframes lift {
		from {
			transform: translateY(14px);
			opacity: 0.4;
		}
	}
	@keyframes drop {
		from {
			transform: translateY(-30px);
			opacity: 0.2;
		}
	}
</style>

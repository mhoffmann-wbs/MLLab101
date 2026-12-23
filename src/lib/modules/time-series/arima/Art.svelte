<!-- Tile illustration: a wandering series with its slowly falling ACF; on hover the stems shrink after "differencing". -->
<script lang="ts">
	import { ART_H, ART_W, polyline } from '#lib/ui/art.ts';

	const walk = [0, 4, 9, 7, 13, 18, 16, 22, 21, 27, 33, 30, 36, 41, 38, 45, 50, 47, 52, 58, 55, 60];
	const pts: [number, number][] = walk.map((v, i) => [18 + i * 9.5, 52 - v * 0.62]);
	// ACF of the level (slow decay) and of its differences (fast decay)
	const before = [0.96, 0.92, 0.88, 0.83, 0.79, 0.74, 0.7];
	const after = [0.5, 0.26, 0.1, 0.04, 0.02, 0.01, 0];
	const base = 108;
</script>

<svg class="art" viewBox="0 0 {ART_W} {ART_H}" aria-hidden="true" focusable="false">
	<path class="axis" d="M16,8V58H224" />
	<path class="line c1" d={polyline(pts)} />
	<path class="axis" d="M16,{base}H224" />
	<g class="band">
		<rect x="16" y={base - 6} width="208" height="12" rx="2" />
	</g>
	{#each before as v, i (i)}
		{@const x = 34 + i * 28}
		<line
			class="line c1 stem"
			style="--i: {i}; --h: {(after[i] / v).toFixed(3)}"
			x1={x}
			x2={x}
			y1={base}
			y2={base - v * 38}
		/>
		<circle
			class="dot c1 head"
			style="--i: {i}; --dy: {((v - after[i]) * 38).toFixed(1)}px"
			cx={x}
			cy={base - v * 38}
			r="3.5"
		/>
	{/each}
</svg>

<style>
	.band rect {
		fill: color-mix(in srgb, var(--ink-2) 15%, transparent);
	}
	.stem {
		transform-box: fill-box;
		transform-origin: center bottom;
	}
	@media (prefers-reduced-motion: no-preference) {
		:global(.tile:is(:hover, :focus-visible)) .stem {
			animation: shrink 0.7s ease-in-out calc(var(--i) * 60ms) both;
		}
		:global(.tile:is(:hover, :focus-visible)) .head {
			animation: drop 0.7s ease-in-out calc(var(--i) * 60ms) both;
		}
	}
	@keyframes shrink {
		to {
			transform: scaleY(var(--h));
		}
	}
	@keyframes drop {
		to {
			transform: translateY(var(--dy));
		}
	}
</style>

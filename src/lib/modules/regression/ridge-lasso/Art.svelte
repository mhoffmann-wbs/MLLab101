<!-- Tile illustration: loss contours touch a circle (ridge) at a tangent point and a diamond (lasso) at a corner. -->
<script lang="ts">
	import { ART_H, ART_W } from '#lib/ui/art.ts';

	// Ridge: circle centred at (55, 64), r 28; the optimum lies 52 px away at (96.6, 32.8).
	const ridge = { cx: 55, cy: 64, r: 28, ox: 96.6, oy: 32.8 };
	const tangent = { x: ridge.cx + 28 * 0.8, y: ridge.cy - 28 * 0.6 };
	// Lasso: diamond centred at (160, 64); the optimum lies right of its corner at (212, 64).
	const lasso = { cx: 160, cy: 64, r: 28, ox: 212, oy: 64 };
	const diamond = `M${lasso.cx},${lasso.cy - lasso.r}L${lasso.cx + lasso.r},${lasso.cy}L${lasso.cx},${lasso.cy + lasso.r}L${lasso.cx - lasso.r},${lasso.cy}Z`;
</script>

<svg class="art" viewBox="0 0 {ART_W} {ART_H}" aria-hidden="true" focusable="false">
	<path class="axis" d="M12,{ridge.cy}H110M{ridge.cx},14V114" />
	<path class="axis" d="M117,{lasso.cy}H228M{lasso.cx},14V114" />
	<circle
		class="soft c3"
		stroke="var(--c)"
		stroke-width="2"
		cx={ridge.cx}
		cy={ridge.cy}
		r={ridge.r}
	/>
	<path class="soft c2" stroke="var(--c)" stroke-width="2" stroke-linejoin="round" d={diamond} />
	<g class="contours">
		<circle class="line c1 ring" cx={ridge.ox} cy={ridge.oy} r="24" stroke-width="1.5" />
		<circle class="line c1 ring" cx={ridge.ox} cy={ridge.oy} r="11" stroke-width="1.5" />
		<ellipse class="line c1 ring" cx={lasso.ox} cy={lasso.oy} rx="24" ry="36" stroke-width="1.5" />
		<ellipse class="line c1 ring" cx={lasso.ox} cy={lasso.oy} rx="11" ry="17" stroke-width="1.5" />
	</g>
	<circle class="dot c3" cx={tangent.x} cy={tangent.y} r="4.5" />
	<circle class="dot c2" cx={lasso.cx + lasso.r} cy={lasso.cy} r="4.5" />
</svg>

<style>
	.ring {
		transform-box: fill-box;
		transform-origin: 50% 50%;
	}
	@media (prefers-reduced-motion: no-preference) {
		:global(.tile:is(:hover, :focus-visible)) .ring {
			animation: settle 0.9s cubic-bezier(0.3, 0.9, 0.4, 1) both;
		}
	}
	@keyframes settle {
		from {
			transform: scale(1.7);
			opacity: 0.2;
		}
	}
</style>

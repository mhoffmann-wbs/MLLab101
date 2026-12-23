<!-- Tile illustration: three tilted ellipses over fish points; on hover they stretch and rotate into place. -->
<script lang="ts">
	import { ART_H, ART_W } from '#lib/ui/art.ts';

	// cx, cy, rx, ry, angle (deg), colour, start angle, start scale
	const comps = [
		{ cx: 64, cy: 66, rx: 36, ry: 14, a: -28, c: 'c1', a0: 40, s0: 0.45 },
		{ cx: 124, cy: 46, rx: 34, ry: 13, a: -22, c: 'c4', a0: 60, s0: 0.5 },
		{ cx: 180, cy: 74, rx: 30, ry: 17, a: 12, c: 'c7', a0: -50, s0: 0.5 }
	];
	// A few deterministic points scattered inside each ellipse.
	const unit = [
		[0.1, 0.0],
		[0.7, 0.3],
		[-0.6, -0.2],
		[0.3, -0.5],
		[-0.2, 0.55],
		[0.85, -0.1],
		[-0.9, 0.15]
	];
	const pts = comps.flatMap((k) =>
		unit.map(([u, v]) => {
			const r = (k.a * Math.PI) / 180;
			const px = u * k.rx * 1.1;
			const py = v * k.ry * 1.6;
			return {
				x: k.cx + px * Math.cos(r) - py * Math.sin(r),
				y: k.cy + px * Math.sin(r) + py * Math.cos(r),
				c: k.c
			};
		})
	);
</script>

<svg class="art" viewBox="0 0 {ART_W} {ART_H}" aria-hidden="true" focusable="false">
	<path class="axis" d="M16,8V108H224" />
	{#each comps as k, i (i)}
		<g transform="translate({k.cx} {k.cy})">
			<g class="turn-in" style="--a0: {k.a0}deg; --a1: {k.a}deg; --s0: {k.s0}">
				<ellipse class="soft {k.c}" stroke="var(--c)" cx="0" cy="0" rx={k.rx} ry={k.ry} />
				<ellipse class="line {k.c}" cx="0" cy="0" rx={k.rx * 1.9} ry={k.ry * 1.9} opacity="0.35" />
			</g>
		</g>
	{/each}
	{#each pts as p, i (i)}
		<circle class="dot {p.c}" cx={p.x} cy={p.y} r="2.8" />
	{/each}
</svg>

<style>
	.turn-in {
		transform: rotate(var(--a1));
	}
	@media (prefers-reduced-motion: no-preference) {
		:global(.tile:is(:hover, :focus-visible)) .turn-in {
			animation: settle 0.9s cubic-bezier(0.34, 1.3, 0.64, 1) both;
		}
	}
	@keyframes settle {
		from {
			transform: rotate(var(--a0)) scale(var(--s0));
		}
	}
</style>

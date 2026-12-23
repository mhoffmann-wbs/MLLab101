<!-- Tile illustration: a line tilts into the least-squares fit; squared residuals show up as squares. -->
<script lang="ts">
	import { ART_H, ART_W } from '#lib/ui/art.ts';

	const xs = [34, 54, 72, 96, 118, 140, 160, 182, 204];
	const noise = [14, -16, 7, -5, 18, -13, 10, -12, 8];
	const fit = (x: number) => 96 - 0.36 * (x - 20);
	const pts = xs.map((x, i) => ({ x, y: fit(x) + noise[i], r: noise[i] }));
</script>

<svg class="art" viewBox="0 0 {ART_W} {ART_H}" aria-hidden="true" focusable="false">
	<path class="axis" d="M16,8V108H224" />
	{#each pts as p, i (i)}
		<rect
			class="soft c2 fade"
			stroke="var(--c)"
			style="--d: {0.5 + i * 0.05}s"
			x={p.x}
			y={Math.min(p.y, p.y - p.r)}
			width={Math.abs(p.r)}
			height={Math.abs(p.r)}
		/>
	{/each}
	<g class="tilt">
		<line class="line c1" x1="22" x2="218" y1={fit(22)} y2={fit(218)} />
	</g>
	{#each pts as p, i (i)}
		<circle class="dot c1" cx={p.x} cy={p.y} r="4" />
	{/each}
</svg>

<style>
	.tilt {
		transform-origin: 120px 58px;
	}
	@media (prefers-reduced-motion: no-preference) {
		:global(.tile:is(:hover, :focus-visible)) .tilt {
			animation: tilt 0.9s cubic-bezier(0.34, 1.3, 0.64, 1) both;
		}
	}
	@keyframes tilt {
		from {
			transform: rotate(32deg);
		}
	}
</style>

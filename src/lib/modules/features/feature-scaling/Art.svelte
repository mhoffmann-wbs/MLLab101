<!-- Tile illustration: the same neighbourhood as a wide ellipse (raw units) that turns into a round circle once the axes are scaled. -->
<script lang="ts">
	import { ART_H, ART_W } from '#lib/ui/art.ts';

	const pts = [
		[48, 30],
		[70, 84],
		[96, 46],
		[150, 72],
		[170, 36],
		[196, 80],
		[130, 94],
		[58, 62]
	];
	const q = { x: 122, y: 60 };
</script>

<svg class="art" viewBox="0 0 {ART_W} {ART_H}" aria-hidden="true" focusable="false">
	<path class="axis" d="M16,8V108H224" />
	{#each pts as [x, y], i (i)}<circle class="dot c1" cx={x} cy={y} r="4.5" />{/each}
	<g class="ring">
		<ellipse class="guide" cx={q.x} cy={q.y} rx="40" ry="40" />
	</g>
	<circle class="dot c2" cx={q.x} cy={q.y} r="6" />
</svg>

<style>
	.ring ellipse {
		fill: color-mix(in srgb, var(--series-2) 14%, transparent);
		transform-box: fill-box;
		transform-origin: 50% 50%;
	}
	@keyframes unsquash {
		from {
			transform: scale(1, 0.19);
		}
	}
	@media (prefers-reduced-motion: no-preference) {
		:global(.tile:is(:hover, :focus-visible)) .ring ellipse {
			animation: unsquash 0.9s cubic-bezier(0.34, 1.2, 0.64, 1) both;
		}
	}
</style>

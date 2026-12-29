<!-- Tile illustration: two crescents of dots; on hover the colour spreads along them from a core point. Grey noise around. -->
<script lang="ts">
	import { ART_H, ART_W } from '#lib/ui/art.ts';

	// Two interlocking crescents: the upper one bulges up, the lower one bulges down.
	const n = 9;
	const arc = (i: number) => Math.PI * (0.08 + (0.84 * i) / (n - 1));
	const upper = Array.from({ length: n }, (_, i) => ({
		x: 92 + 58 * Math.cos(arc(i)),
		y: 66 - 44 * Math.sin(arc(i))
	}));
	const lower = Array.from({ length: n }, (_, i) => ({
		x: 148 - 58 * Math.cos(arc(i)),
		y: 54 + 44 * Math.sin(arc(i))
	}));
	const noise = [
		[26, 24],
		[214, 22],
		[30, 92],
		[212, 98],
		[120, 14]
	];
</script>

<svg class="art" viewBox="0 0 {ART_W} {ART_H}" aria-hidden="true" focusable="false">
	{#each noise as [x, y], i (i)}
		<path
			class="line"
			style="--c: var(--ink-2); stroke-width: 1.8"
			d="M{x - 3},{y - 3}L{x + 3},{y + 3}M{x - 3},{y + 3}L{x + 3},{y - 3}"
		/>
	{/each}
	{#each upper as p, i (i)}
		<circle class="dot c1" cx={p.x} cy={p.y} r="4.5" />
	{/each}
	{#each lower as p, i (i)}
		<circle class="dot c2" cx={p.x} cy={p.y} r="4.5" />
	{/each}
	<!-- Hover: a ring of colour travels along each crescent, point after point. -->
	{#each upper as p, i (i)}
		<circle class="wave" style="--d: {i * 0.1}s; --c: var(--series-1)" cx={p.x} cy={p.y} r="8" />
	{/each}
	{#each lower as p, i (i)}
		<circle class="wave" style="--d: {i * 0.1}s; --c: var(--series-2)" cx={p.x} cy={p.y} r="8" />
	{/each}
</svg>

<style>
	.wave {
		fill: none;
		stroke: var(--c);
		stroke-width: 1.5;
		opacity: 0;
	}
	@media (prefers-reduced-motion: no-preference) {
		:global(.tile:is(:hover, :focus-visible)) .wave {
			animation: wave 0.5s ease-out both;
			animation-delay: var(--d);
		}
	}
	@keyframes wave {
		0% {
			opacity: 0.9;
			transform: scale(0.4);
		}
		100% {
			opacity: 0;
			transform: scale(1.1);
		}
	}
	.wave {
		transform-box: fill-box;
		transform-origin: center;
	}
</style>

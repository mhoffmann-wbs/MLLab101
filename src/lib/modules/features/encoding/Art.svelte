<!-- Tile illustration: dots in four shapes, split into four parallel lines; on hover the lines fan out from one shared line. -->
<script lang="ts">
	import { ART_H, ART_W } from '#lib/ui/art.ts';

	const xs = [40, 70, 100, 130, 160, 190];
	const noise = [3, -4, 4, -3, 4, -3];
	const offsets = [-30, -10, 14, 34];
	const classes = ['c1', 'c4', 'c7', 'c5'];
	const base = (x: number) => 78 - 0.2 * (x - 20);
</script>

<svg class="art" viewBox="0 0 {ART_W} {ART_H}" aria-hidden="true" focusable="false">
	<path class="axis" d="M16,8V108H224" />
	{#each offsets as o, k (k)}
		<g class="fan" style="--o: {-o}px; --i: {k}">
			<line class="line c3" x1="24" x2="216" y1={base(24) + o} y2={base(216) + o} />
			{#each xs as x, i (i)}
				{@const y = base(x) + o + noise[(i + k) % 6]}
				{#if k === 0}
					<circle class="dot {classes[k]}" cx={x} cy={y} r="3.5" />
				{:else if k === 1}
					<rect class="dot {classes[k]}" x={x - 3.5} y={y - 3.5} width="7" height="7" />
				{:else if k === 2}
					<path class="dot {classes[k]}" d="M{x},{y - 4.5}L{x + 4.5},{y + 3.5}H{x - 4.5}Z" />
				{:else}
					<path
						class="dot {classes[k]}"
						d="M{x},{y - 4.5}L{x + 4.5},{y}L{x},{y + 4.5}L{x - 4.5},{y}Z"
					/>
				{/if}
			{/each}
		</g>
	{/each}
</svg>

<style>
	@media (prefers-reduced-motion: no-preference) {
		:global(.tile:is(:hover, :focus-visible)) .fan {
			animation: fan 0.9s cubic-bezier(0.34, 1.3, 0.64, 1) both;
			animation-delay: calc(var(--i) * 0.07s);
		}
	}
	@keyframes fan {
		from {
			transform: translateY(var(--o));
		}
	}
</style>

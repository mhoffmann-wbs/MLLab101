<!-- Tile illustration: dots shaded by distance; three parallel lines fan into place from one line. -->
<script lang="ts">
	import { ART_H, ART_W } from '#lib/ui/art.ts';

	const xs = [34, 52, 74, 92, 114, 136, 156, 178, 200];
	const noise = [4, -6, 5, -4, 6, -5, 3, -6, 4];
	const base = (x: number) => 82 - 0.2 * (x - 20);
	const pts = xs.map((x, i) => {
		const far = (x - 20) / 190;
		return { x, y: base(x) - far * 18 + noise[i] + 8 - far * 10, far };
	});
	const offsets = [-26, 0, 26];
</script>

<svg class="art" viewBox="0 0 {ART_W} {ART_H}" aria-hidden="true" focusable="false">
	<path class="axis" d="M16,8V108H224" />
	{#each offsets as o, i (i)}
		<g class="fan" style="--o: {-o}px; --i: {i}">
			<line
				class="line c3"
				style={i === 1 ? '' : 'opacity: 0.8'}
				x1="22"
				x2="218"
				y1={base(22) + o - 8}
				y2={base(218) + o - 8}
			/>
		</g>
	{/each}
	{#each pts as p, i (i)}
		<circle class="dot c1" style="opacity: {0.35 + 0.65 * p.far}" cx={p.x} cy={p.y} r="4.5" />
	{/each}
</svg>

<style>
	@media (prefers-reduced-motion: no-preference) {
		:global(.tile:is(:hover, :focus-visible)) .fan {
			animation: fan 0.9s cubic-bezier(0.34, 1.3, 0.64, 1) both;
			animation-delay: calc(var(--i) * 0.08s);
		}
	}
	@keyframes fan {
		from {
			transform: translateY(var(--o));
		}
	}
</style>

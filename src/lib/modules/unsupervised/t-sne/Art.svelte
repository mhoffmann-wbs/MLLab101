<!-- Tile illustration: three tight groups of points tied by short springs; on hover the points fly in from a jumbled start and the groups form. -->
<script lang="ts">
	import { ART_H, ART_W } from '#lib/ui/art.ts';

	// Group centres and hand-picked offsets of their members (px)
	const groups = [
		{ c: 'c1', x: 60, y: 42 },
		{ c: 'c4', x: 180, y: 36 },
		{ c: 'c7', x: 126, y: 82 }
	];
	const offsets: [number, number][] = [
		[-20, -9],
		[3, -18],
		[21, -5],
		[-10, 13],
		[15, 15],
		[0, 0]
	];
	const springs: [number, number][] = [
		[0, 5],
		[1, 5],
		[2, 5],
		[3, 5],
		[4, 5],
		[0, 3],
		[1, 2],
		[2, 4]
	];
	// Where each point starts when the animation plays: a fixed jumble across the tile
	const jumble = (g: number, i: number): [number, number] => [
		(((g * 6 + i) * 67) % 200) + 20 - (groups[g].x + offsets[i][0]),
		(((g * 6 + i) * 41) % 84) + 14 - (groups[g].y + offsets[i][1])
	];
</script>

<svg class="art" viewBox="0 0 {ART_W} {ART_H}" aria-hidden="true" focusable="false">
	<path class="axis" d="M16,8V108H224" />
	{#each groups as g (g.c)}
		<g class="springs">
			{#each springs as [a, b], k (k)}
				<line
					class="spring {g.c}"
					x1={g.x + offsets[a][0]}
					y1={g.y + offsets[a][1]}
					x2={g.x + offsets[b][0]}
					y2={g.y + offsets[b][1]}
				/>
			{/each}
		</g>
	{/each}
	{#each groups as g, gi (g.c)}
		{#each offsets as [dx, dy], i (i)}
			{@const [jx, jy] = jumble(gi, i)}
			<g class="fly" style="--dx: {jx}px; --dy: {jy}px">
				<circle class="dot {g.c}" cx={g.x + dx} cy={g.y + dy} r="5" />
			</g>
		{/each}
	{/each}
</svg>

<style>
	.spring {
		stroke: var(--c);
		stroke-width: 1.5;
		stroke-opacity: 0.6;
	}
	@media (prefers-reduced-motion: no-preference) {
		:global(.tile:is(:hover, :focus-visible)) .fly {
			animation: fly 1.1s cubic-bezier(0.34, 1.15, 0.64, 1) both;
		}
		:global(.tile:is(:hover, :focus-visible)) .springs {
			animation: fade 1.4s ease-in both;
		}
	}
	@keyframes fade {
		from,
		60% {
			opacity: 0;
		}
	}
	@keyframes fly {
		from {
			transform: translate(var(--dx), var(--dy));
		}
	}
</style>

<!-- Tile illustration: three small result panels (smiley, moons, blobs), each coloured by its clusters; on hover the colours spread from grey, panel by panel. -->
<script lang="ts">
	import { ART_H, ART_W } from '#lib/ui/art.ts';

	type Dot = { x: number; y: number; c: string; d: number };
	const W = 68;
	const panels = [8, 86, 164];

	/** Dots on an arc of radius r around (cx, cy), angles in degrees. */
	function arc(cx: number, cy: number, r: number, from: number, to: number, n: number, c: string) {
		return Array.from({ length: n }, (_, i): Dot => {
			const t = ((from + ((to - from) * i) / (n - 1)) * Math.PI) / 180;
			return { x: cx + r * Math.cos(t), y: cy - r * Math.sin(t), c, d: i / n };
		});
	}
	function blob(cx: number, cy: number, n: number, c: string) {
		return Array.from({ length: n }, (_, i): Dot => {
			const t = i * 2.39996;
			const r = 6.5 * Math.sqrt((i + 0.5) / n);
			return { x: cx + r * Math.cos(t), y: cy + r * Math.sin(t), c, d: i / n };
		});
	}
	const smiley: Dot[] = [
		...arc(42, 60, 27, 0, 348, 22, 'c1'),
		...blob(32, 49, 4, 'c2'),
		...blob(52, 49, 4, 'c3'),
		...arc(42, 58, 14, 205, 335, 7, 'c4')
	];
	const moons: Dot[] = [
		...arc(112, 62, 20, 0, 180, 11, 'c1'),
		...arc(130, 58, 20, 180, 360, 11, 'c2')
	];
	const blobs: Dot[] = [
		...blob(198, 42, 8, 'c1'),
		...blob(183, 76, 8, 'c2'),
		...blob(214, 78, 8, 'c3')
	];
	const groups = [smiley, moons, blobs];
</script>

<svg class="art" viewBox="0 0 {ART_W} {ART_H}" aria-hidden="true" focusable="false">
	{#each panels as x0 (x0)}
		<rect class="frame" x={x0} y="22" width={W} height={W + 8} rx="5" />
	{/each}
	{#each groups as dots, g (g)}
		{#each dots as p, i (i)}
			<circle
				class="dot pg {p.c}"
				cx={p.x.toFixed(1)}
				cy={p.y.toFixed(1)}
				r="3"
				style="--delay: {(g * 0.25 + p.d * 0.3).toFixed(2)}s"
			/>
		{/each}
	{/each}
</svg>

<style>
	.frame {
		fill: var(--surface);
		stroke: var(--border);
		stroke-width: 1.2;
	}
	@media (prefers-reduced-motion: no-preference) {
		:global(.tile:is(:hover, :focus-visible)) .pg {
			animation: colour 1s ease-out var(--delay) both;
		}
	}
	@keyframes colour {
		from {
			fill: var(--ink-2);
			opacity: 0.45;
		}
	}
</style>

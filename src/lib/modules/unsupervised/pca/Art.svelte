<!-- Tile illustration: an elongated point cloud with the PC1/PC2 arrows; on hover an axis rotates into PC1. -->
<script lang="ts">
	import { ART_H, ART_W } from '#lib/ui/art.ts';

	const cx = 120;
	const cy = 58;
	const ang = (-28 * Math.PI) / 180;
	const ca = Math.cos(ang);
	const sa = Math.sin(ang);
	// Hand-picked (along, across) offsets in px
	const offs: [number, number][] = [
		[-80, 4],
		[-66, -7],
		[-54, 6],
		[-42, -3],
		[-30, 8],
		[-20, -6],
		[-8, 3],
		[2, -8],
		[12, 7],
		[24, -2],
		[36, 6],
		[46, -7],
		[58, 2],
		[70, -5],
		[82, 5]
	];
	const pts = offs.map(([a, b]) => ({ x: cx + a * ca - b * sa, y: cy + a * sa + b * ca }));
	const arrow = (len: number, dir: number) => {
		const c = Math.cos(dir);
		const s = Math.sin(dir);
		return { x2: cx + len * c, y2: cy + len * s, hx: -c, hy: -s, px: -s, py: c, len };
	};
	const pc1 = arrow(62, ang);
	const pc2 = arrow(22, ang - Math.PI / 2);
	const head = (a: ReturnType<typeof arrow>) =>
		`M${a.x2},${a.y2}l${a.hx * 9 + a.px * 5},${a.hy * 9 + a.py * 5}M${a.x2},${a.y2}l${a.hx * 9 - a.px * 5},${a.hy * 9 - a.py * 5}`;
</script>

<svg class="art" viewBox="0 0 {ART_W} {ART_H}" aria-hidden="true" focusable="false">
	<g class="rot">
		<line class="line c3 dashed" x1={cx - 100} y1={cy} x2={cx + 100} y2={cy} />
	</g>
	{#each pts as p, i (i)}
		<circle class="dot c1" cx={p.x} cy={p.y} r="4" />
	{/each}
	<g class="c2">
		<line class="line" x1={cx} y1={cy} x2={pc1.x2} y2={pc1.y2} />
		<path class="line" d={head(pc1)} />
		<line class="line" x1={cx} y1={cy} x2={pc2.x2} y2={pc2.y2} />
		<path class="line" d={head(pc2)} />
	</g>
</svg>

<style>
	.rot {
		transform-origin: 120px 58px;
		opacity: 0;
	}
	@media (prefers-reduced-motion: no-preference) {
		:global(.tile:is(:hover, :focus-visible)) .rot {
			animation: rot 1.1s cubic-bezier(0.34, 1.2, 0.64, 1) both;
		}
	}
	@keyframes rot {
		from {
			opacity: 1;
			transform: rotate(40deg);
		}
		75% {
			opacity: 1;
		}
		to {
			opacity: 0;
			transform: rotate(-28deg);
		}
	}
</style>

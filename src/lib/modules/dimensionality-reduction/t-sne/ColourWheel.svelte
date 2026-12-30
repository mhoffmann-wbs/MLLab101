<script lang="ts">
	import { rgbToHsl } from './setup.ts';

	interface Props {
		/** The swatch colours, RGB 0–255. */
		rgbs: [number, number, number][];
		/** Index of the selected swatch, outlined. */
		selected: number;
		/** Accessible description of the figure. */
		label: string;
		caption: string;
	}
	let { rgbs, selected, label, caption }: Props = $props();

	const SIZE = 220;
	const C = SIZE / 2;
	/** Radius of the hue ring that frames the swatches. */
	const RING = 100;
	const BOX = 13;

	/** Hue → angle (0° = red at the top, clockwise); lightness → distance from the centre. */
	const place = (h: number, l: number) => {
		const r = RING * (0.72 + (l - 0.5) * 1.4);
		const a = (h * Math.PI) / 180;
		return { x: C + r * Math.sin(a), y: C - r * Math.cos(a) };
	};
	const points = $derived(
		rgbs.map((rgb) => {
			const [h, , l] = rgbToHsl(rgb);
			return place(h, l);
		})
	);

	/** The hue ring: 72 arcs of 5° at saturation 0.8, lightness 0.5 (the colours at grouping 0). */
	const arcs = Array.from({ length: 72 }, (_, k) => {
		const a0 = ((k * 5 - 2.6) * Math.PI) / 180;
		const a1 = ((k * 5 + 2.6) * Math.PI) / 180;
		const p = (a: number) => `${C + RING * Math.sin(a)},${C - RING * Math.cos(a)}`;
		return { d: `M${p(a0)}A${RING},${RING} 0 0 1 ${p(a1)}`, hue: k * 5 };
	});
</script>

<figure class="wheel">
	<svg viewBox="0 0 {SIZE} {SIZE}" role="img" aria-label={label}>
		{#each arcs as arc (arc.hue)}
			<path class="arc" d={arc.d} style:stroke="hsl({arc.hue} 80% 50%)" />
		{/each}
		<circle class="guide" cx={C} cy={C} r={RING * 0.72} />
		<circle class="centre" cx={C} cy={C} r="1.5" />
		{#each points as p, i (i)}
			{#if i !== selected}
				<rect
					class="swatch"
					width={BOX}
					height={BOX}
					x={-BOX / 2}
					y={-BOX / 2}
					rx="2"
					style:transform="translate({p.x}px, {p.y}px)"
					style:fill="rgb({rgbs[i].join(',')})"
				/>
			{/if}
		{/each}
		{#if points[selected]}
			<rect
				class="swatch sel"
				width={BOX + 3}
				height={BOX + 3}
				x={-(BOX + 3) / 2}
				y={-(BOX + 3) / 2}
				rx="2"
				style:transform="translate({points[selected].x}px, {points[selected].y}px)"
				style:fill="rgb({rgbs[selected].join(',')})"
			/>
		{/if}
	</svg>
	<figcaption>{caption}</figcaption>
</figure>

<style>
	.wheel {
		margin: 0 0 0.75rem;
		display: flex;
		align-items: center;
		gap: 0.5rem 1rem;
		flex-wrap: wrap;
	}
	svg {
		width: 180px;
		height: 180px;
		flex: none;
		overflow: visible;
	}
	figcaption {
		flex: 1 1 180px;
		font-size: 0.85rem;
		color: var(--ink-2);
	}
	.arc {
		fill: none;
		stroke-width: 5;
	}
	.guide {
		fill: none;
		stroke: var(--grid);
		stroke-dasharray: 2 3;
	}
	.centre {
		fill: var(--muted);
	}
	.swatch {
		stroke: var(--ink-2);
		stroke-width: 0.6;
	}
	.swatch.sel {
		stroke: var(--ink);
		stroke-width: 1.6;
	}
	@media (prefers-reduced-motion: no-preference) {
		.swatch {
			transition: transform 0.35s ease;
		}
	}
</style>

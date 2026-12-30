<script lang="ts">
	import { scaleLinear } from 'd3';
	import DraggablePoints, { type Point } from '#lib/viz/DraggablePoints.svelte';
	import { hslToRgb, rgbToHsl } from './setup.ts';

	type Rgb = [number, number, number];
	interface Props {
		/** The swatch colours, RGB 0–255. */
		rgbs: Rgb[];
		/** Index of the selected swatch, outlined. */
		selected: number;
		/** Accessible description of the figure. */
		label: string;
		caption: string;
		/** Accessible name of swatch i on the wheel. */
		describe: (i: number) => string;
		/** A swatch was dragged to a new colour. */
		onmove: (i: number, rgb: Rgb) => void;
		onselect: (i: number) => void;
	}
	let { rgbs, selected, label, caption, describe, onmove, onselect }: Props = $props();

	const SIZE = 220;
	/** The wheel in units of the rim's radius, y up. */
	const EXTENT = 1.12;
	const x = scaleLinear().domain([-EXTENT, EXTENT]).range([0, SIZE]);
	const y = scaleLinear().domain([-EXTENT, EXTENT]).range([SIZE, 0]);
	const BOX = 13;
	const L_MIN = 0.2;
	const L_MAX = 0.75;

	/** Hue → angle (0° = red at the top, clockwise); lightness → distance from the centre. */
	const radius = (l: number) => 0.2 + 1.4 * (l - L_MIN);
	const toPoint = (rgb: Rgb): Point => {
		const [h, , l] = rgbToHsl(rgb);
		const r = radius(l);
		const a = (h * Math.PI) / 180;
		return { x: r * Math.sin(a), y: r * Math.cos(a) };
	};
	const points = $derived(rgbs.map(toPoint));

	/** A dragged point back to a colour: angle → hue, distance → lightness, saturation kept. */
	function setPoints(next: Point[]) {
		next.forEach((p, i) => {
			const old = points[i];
			if (!old || Math.hypot(p.x - old.x, p.y - old.y) < 1e-9) return;
			const h = ((((Math.atan2(p.x, p.y) * 180) / Math.PI) % 360) + 360) % 360;
			const l = Math.min(L_MAX, Math.max(L_MIN, L_MIN + (Math.hypot(p.x, p.y) - 0.2) / 1.4));
			const s = rgbToHsl(rgbs[i])[1] || 0.8;
			onmove(i, hslToRgb(h, s, l));
		});
	}

	/** The hue rim: 72 arcs of 5° at saturation 0.8, lightness 0.5 (the colours at grouping 0). */
	const arcs = Array.from({ length: 72 }, (_, k) => {
		const a0 = ((k * 5 - 2.6) * Math.PI) / 180;
		const a1 = ((k * 5 + 2.6) * Math.PI) / 180;
		const p = (a: number) => `${x(Math.sin(a))},${y(Math.cos(a))}`;
		const R = x(1) - x(0);
		return { d: `M${p(a0)}A${R},${R} 0 0 1 ${p(a1)}`, hue: k * 5 };
	});
	const guide = x(radius(0.5)) - x(0);

	/** While a pointer drags, the swatches follow without their glide. */
	let live = $state(false);
</script>

<svelte:window onpointerup={() => (live = false)} onpointercancel={() => (live = false)} />

<figure class="wheel">
	<svg
		viewBox="0 0 {SIZE} {SIZE}"
		role="group"
		aria-label={label}
		class:live
		onpointerdown={() => (live = true)}
	>
		{#each arcs as arc (arc.hue)}
			<path class="arc" d={arc.d} style:stroke="hsl({arc.hue} 80% 50%)" />
		{/each}
		<circle class="guide" cx={x(0)} cy={y(0)} r={guide} />
		<circle class="centre" cx={x(0)} cy={y(0)} r="1.5" />
		{#snippet swatch(i: number, p: Point)}
			<rect
				class="swatch"
				class:sel={i === selected}
				width={BOX}
				height={BOX}
				x={-BOX / 2}
				y={-BOX / 2}
				rx="2"
				style:transform="translate({x(p.x)}px, {y(p.y)}px)"
				style:fill="rgb({rgbs[i].join(',')})"
			/>
		{/snippet}
		{#each points as p, i (i)}
			{#if i !== selected}{@render swatch(i, p)}{/if}
		{/each}
		<!-- the selected swatch on top -->
		{#if points[selected]}{@render swatch(selected, points[selected])}{/if}
		<DraggablePoints
			bind:points={() => points, setPoints}
			xScale={x}
			yScale={y}
			innerWidth={SIZE}
			innerHeight={SIZE}
			radius={BOX / 2 + 2}
			color="transparent"
			onactivate={onselect}
			describe={(p) => describe(points.indexOf(p))}
		/>
	</svg>
	<figcaption>{caption}</figcaption>
</figure>

<style>
	.wheel {
		margin: 0 0 0.75rem;
		display: flex;
		/* top, not centre: a longer caption must not move the wheel under the pointer */
		align-items: flex-start;
		gap: 0.5rem 1rem;
		flex-wrap: wrap;
	}
	svg {
		width: 200px;
		height: 200px;
		flex: none;
		overflow: visible;
		touch-action: none;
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
		pointer-events: none;
	}
	.swatch.sel {
		stroke: var(--ink);
		stroke-width: 2;
	}
	/* Hit circles: a ring only on hover, focus and drag */
	svg :global(circle[role='button']) {
		stroke: transparent;
		cursor: grab;
	}
	svg :global(circle[role='button']:is(:hover, :focus-visible, .dragging)) {
		stroke: var(--ink);
	}
	@media (prefers-reduced-motion: no-preference) {
		svg:not(.live) .swatch {
			transition: transform 0.35s ease;
		}
	}
</style>

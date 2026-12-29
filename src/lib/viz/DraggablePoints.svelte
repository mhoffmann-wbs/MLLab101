<script lang="ts" module>
	export interface Point {
		x: number;
		y: number;
	}
</script>

<script lang="ts">
	import type { InvertibleScale } from './types';

	// Two-dimensional points (scatter plot) the reader can drag. Rendered inside a <Chart> snippet.
	let {
		points = $bindable(),
		xScale,
		yScale,
		innerWidth,
		innerHeight,
		radius = 6,
		color = 'var(--series-1)',
		stepX = 0,
		stepY = 0,
		addOnClick = false,
		removable = false,
		highlight,
		highlightColor = 'var(--series-2)',
		describe = (p: Point) => `${p.x}, ${p.y}`,
		onactivate
	}: {
		points: Point[];
		xScale: InvertibleScale;
		yScale: InvertibleScale;
		innerWidth: number;
		innerHeight: number;
		radius?: number;
		color?: string;
		/** Snap steps (0 = no snapping). Also the keyboard step; Shift = 10 steps. */
		stepX?: number;
		stepY?: number;
		addOnClick?: boolean;
		/** Double-click or Delete/Backspace removes a point. */
		removable?: boolean;
		highlight?: (p: Point, index: number) => boolean;
		highlightColor?: string;
		describe?: (p: Point) => string;
		/** Called when a point is pressed or gets keyboard focus, e.g. to select it. */
		onactivate?: (index: number) => void;
	} = $props();

	let area = $state<SVGRectElement>();
	let dragging = $state<number | null>(null);
	let moved = false;
	// A click with a little hand jitter is still a click: only count movement beyond a few pixels.
	const DRAG_THRESHOLD = 3;
	let startX = 0;
	let startY = 0;

	const clampTo = (v: number, domain: number[]) =>
		Math.min(Math.max(...domain), Math.max(Math.min(...domain), v));
	const snap = (v: number, s: number) => (s > 0 ? Number((Math.round(v / s) * s).toFixed(10)) : v);

	function pointAt(clientX: number, clientY: number): Point {
		const box = area!.getBoundingClientRect();
		const px = ((clientX - box.left) / box.width) * innerWidth;
		const py = ((clientY - box.top) / box.height) * innerHeight;
		return {
			x: clampTo(snap(xScale.invert(px), stepX), xScale.domain()),
			y: clampTo(snap(yScale.invert(py), stepY), yScale.domain())
		};
	}

	function setPoint(i: number, p: Point) {
		points = points.map((old, j) => (j === i ? p : old));
	}

	function onKey(e: KeyboardEvent, i: number) {
		const p = points[i];
		const kx =
			(stepX || (Math.max(...xScale.domain()) - Math.min(...xScale.domain())) / 100) *
			(e.shiftKey ? 10 : 1);
		const ky =
			(stepY || (Math.max(...yScale.domain()) - Math.min(...yScale.domain())) / 100) *
			(e.shiftKey ? 10 : 1);
		let next: Point | null = null;
		if (e.key === 'ArrowRight') next = { x: p.x + kx, y: p.y };
		else if (e.key === 'ArrowLeft') next = { x: p.x - kx, y: p.y };
		else if (e.key === 'ArrowUp') next = { x: p.x, y: p.y + ky };
		else if (e.key === 'ArrowDown') next = { x: p.x, y: p.y - ky };
		else if (removable && (e.key === 'Delete' || e.key === 'Backspace')) {
			points = points.filter((_, j) => j !== i);
		} else return;
		if (next) {
			setPoint(i, {
				x: clampTo(snap(next.x, stepX), xScale.domain()),
				y: clampTo(snap(next.y, stepY), yScale.domain())
			});
		}
		e.preventDefault();
	}
</script>

<rect
	bind:this={area}
	width={innerWidth}
	height={innerHeight}
	fill="transparent"
	role="presentation"
	pointer-events={addOnClick ? undefined : 'none'}
	style:cursor={addOnClick ? 'copy' : undefined}
	onclick={(e) => {
		if (addOnClick && dragging === null) points = [...points, pointAt(e.clientX, e.clientY)];
	}}
/>

{#each points as p, i (i)}
	<circle
		cx={xScale(p.x)}
		cy={yScale(p.y)}
		r={radius}
		fill={highlight?.(p, i) ? highlightColor : color}
		class:dragging={dragging === i}
		tabindex="0"
		role="button"
		aria-label={describe(p)}
		onpointerdown={(e) => {
			e.stopPropagation();
			try {
				(e.currentTarget as SVGCircleElement).setPointerCapture(e.pointerId);
			} catch {
				// Synthetic or already-released pointers can't be captured; dragging still works.
			}
			dragging = i;
			moved = false;
			onactivate?.(i);
			startX = e.clientX;
			startY = e.clientY;
		}}
		onpointermove={(e) => {
			if (dragging !== i) return;
			if (!moved && Math.hypot(e.clientX - startX, e.clientY - startY) < DRAG_THRESHOLD) return;
			moved = true;
			setPoint(i, pointAt(e.clientX, e.clientY));
		}}
		onpointerup={() => (dragging = null)}
		onpointercancel={() => (dragging = null)}
		onclick={(e) => e.stopPropagation()}
		ondblclick={(e) => {
			e.stopPropagation();
			if (removable && !moved) points = points.filter((_, j) => j !== i);
		}}
		onkeydown={(e) => onKey(e, i)}
		onfocus={() => onactivate?.(i)}
	/>
{/each}

<style>
	circle {
		stroke: var(--surface);
		stroke-width: 2;
		cursor: grab;
		touch-action: none;
	}
	circle:hover,
	circle:focus-visible,
	circle.dragging {
		stroke: var(--ink);
	}
	circle.dragging {
		cursor: grabbing;
	}
	circle:focus {
		outline: none;
	}
</style>

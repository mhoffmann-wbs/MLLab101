<script lang="ts">
	import type { InvertibleScale } from './types';

	// One-dimensional data points the reader can drag along the x-axis. Dots that would
	// overlap are stacked upwards, like a dot plot. Rendered inside a <Chart> snippet.
	let {
		values = $bindable(),
		xScale,
		innerWidth,
		innerHeight,
		radius = 7,
		color = 'var(--series-1)',
		step = 1,
		min,
		max,
		addOnClick = false,
		removable = false,
		highlight,
		highlightColor = 'var(--series-2)',
		describe = (v: number) => String(v)
	}: {
		values: number[];
		xScale: InvertibleScale;
		innerWidth: number;
		innerHeight: number;
		radius?: number;
		color?: string;
		/** Values snap to multiples of step (also the keyboard step; Shift = 10 steps). */
		step?: number;
		/** Defaults to the x-domain. */
		min?: number;
		max?: number;
		/** Clicking empty plot space adds a point there. */
		addOnClick?: boolean;
		/** Double-click or Delete/Backspace removes a point. */
		removable?: boolean;
		/** Draw some points in a second colour (e.g. outliers). */
		highlight?: (value: number, index: number) => boolean;
		highlightColor?: string;
		/** Accessible text for a point's value. */
		describe?: (value: number) => string;
	} = $props();

	let area = $state<SVGRectElement>();
	let dragging = $state<number | null>(null);
	let moved = false;
	// A click with a little hand jitter is still a click: only count movement beyond a few pixels.
	const DRAG_THRESHOLD = 3;
	let startX = 0;
	let startY = 0;

	const lo = $derived(min ?? Math.min(...xScale.domain()));
	const hi = $derived(max ?? Math.max(...xScale.domain()));

	function snap(v: number) {
		const s = Math.round(v / step) * step;
		return Math.min(hi, Math.max(lo, Number(s.toFixed(10))));
	}

	function valueAt(clientX: number): number {
		const box = area!.getBoundingClientRect();
		return snap(xScale.invert(((clientX - box.left) / box.width) * innerWidth));
	}

	function setValue(i: number, v: number) {
		if (values[i] !== v) values = values.map((old, j) => (j === i ? v : old));
	}

	function remove(i: number) {
		values = values.filter((_, j) => j !== i);
	}

	// Stack dots that would overlap: each dot goes into the lowest row with room.
	const rows = $derived.by(() => {
		const order = values.map((v, i) => ({ px: xScale(v), i })).sort((a, b) => a.px - b.px);
		const lastInRow: number[] = [];
		const row = new Array<number>(values.length);
		for (const { px, i } of order) {
			let r = 0;
			while (lastInRow[r] !== undefined && px - lastInRow[r] < radius * 2 + 1) r++;
			lastInRow[r] = px;
			row[i] = r;
		}
		return row;
	});
	const baseline = $derived(innerHeight - radius - 2);

	function onKey(e: KeyboardEvent, i: number) {
		const k = e.shiftKey ? 10 * step : step;
		if (e.key === 'ArrowRight' || e.key === 'ArrowUp') setValue(i, snap(values[i] + k));
		else if (e.key === 'ArrowLeft' || e.key === 'ArrowDown') setValue(i, snap(values[i] - k));
		else if (removable && (e.key === 'Delete' || e.key === 'Backspace')) remove(i);
		else return;
		e.preventDefault();
	}
</script>

<!-- Background: catches clicks for adding points and keeps pointer capture coordinates stable. -->
<rect
	bind:this={area}
	width={innerWidth}
	height={innerHeight}
	fill="transparent"
	role="presentation"
	style:cursor={addOnClick ? 'copy' : undefined}
	onclick={(e) => {
		if (addOnClick && dragging === null) values = [...values, valueAt(e.clientX)];
	}}
/>

{#each values as v, i (i)}
	{@const cy = baseline - rows[i] * (radius * 2 + 1)}
	<circle
		cx={xScale(v)}
		cy={Math.max(radius, cy)}
		r={radius}
		fill={highlight?.(v, i) ? highlightColor : color}
		class:dragging={dragging === i}
		tabindex="0"
		role="slider"
		aria-valuenow={v}
		aria-valuemin={lo}
		aria-valuemax={hi}
		aria-valuetext={describe(v)}
		aria-label={describe(v)}
		onpointerdown={(e) => {
			e.stopPropagation();
			try {
				(e.currentTarget as SVGCircleElement).setPointerCapture(e.pointerId);
			} catch {
				// Synthetic or already-released pointers can't be captured; dragging still works.
			}
			dragging = i;
			moved = false;
			startX = e.clientX;
			startY = e.clientY;
		}}
		onpointermove={(e) => {
			if (dragging !== i) return;
			if (!moved && Math.hypot(e.clientX - startX, e.clientY - startY) < DRAG_THRESHOLD) return;
			moved = true;
			setValue(i, valueAt(e.clientX));
		}}
		onpointerup={() => (dragging = null)}
		onpointercancel={() => (dragging = null)}
		onclick={(e) => e.stopPropagation()}
		ondblclick={(e) => {
			e.stopPropagation();
			if (removable && !moved) remove(i);
		}}
		onkeydown={(e) => onKey(e, i)}
	/>
{/each}

<style>
	circle {
		stroke: var(--surface);
		stroke-width: 2;
		cursor: grab;
		touch-action: none;
		transition: r 0.1s;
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

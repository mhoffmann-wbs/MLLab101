<script lang="ts">
	import type { Snippet } from 'svelte';
	import { frame3d, project3d, type Projected, type View3D } from './project3d.ts';

	// A 3-D scatter plot the reader can turn: drag, or use the arrow keys (left/right turn it, up/down
	// tilt it). Orthographic, with the data's bounding box as a wire frame and farther points drawn
	// smaller and paler. Rendered inside a <Chart> snippet (margins of a few pixels are enough).
	let {
		points,
		colors = 'var(--series-1)',
		innerWidth,
		innerHeight,
		view = $bindable({ yaw: 0.6, pitch: 0.4, up: 2 }),
		path,
		axisLabels,
		radius = 3.5,
		frame,
		label,
		describe = (yaw: number, pitch: number) => `turned ${yaw}°, tilted ${pitch}°`,
		children
	}: {
		points: readonly (readonly number[])[];
		/** One colour for all points, or one per point. */
		colors?: string | readonly string[];
		innerWidth: number;
		innerHeight: number;
		view?: View3D;
		/** Join the points in their order: an open or a closed line behind them. */
		path?: 'open' | 'closed';
		/** Names of the three coordinates, drawn at the edges of the box. */
		axisLabels?: [string, string, string];
		radius?: number;
		/** A fixed centre and radius, so that the view does not jump when the points change. */
		frame?: { centre: number[]; radius: number };
		/** Accessible name of the rotation control. */
		label: string;
		/** Spoken value of the rotation control, in whole degrees. */
		describe?: (yawDegrees: number, pitchDegrees: number) => string;
		/** Extra marks (axes, planes) in screen coordinates: `project` maps a 3-D point to the screen. */
		children?: Snippet<[(p: readonly number[]) => Projected]>;
	} = $props();

	const box = $derived(frame ?? frame3d(points));
	const scale = $derived((Math.min(innerWidth, innerHeight) / 2 / box.radius) * 0.92);
	/** A 3-D point on the screen (x right, y down), with its depth (larger = farther). */
	const project = (p: readonly number[]): Projected => {
		const q = project3d(p, box.centre, view);
		return { x: innerWidth / 2 + q.x * scale, y: innerHeight / 2 - q.y * scale, depth: q.depth };
	};
	const shown = $derived(points.map(project));
	/** Back to front, so that nearer points cover farther ones. */
	const order = $derived(shown.map((_, i) => i).sort((a, b) => shown[b].depth - shown[a].depth));
	const colorOf = (i: number) => (typeof colors === 'string' ? colors : colors[i]);
	/** 0 at the front of the data, 1 at the back. */
	const far = (depth: number) => Math.min(1, Math.max(0, (depth / scale / box.radius + 1) / 2));

	const lo = $derived([0, 1, 2].map((d) => Math.min(...points.map((p) => p[d]))));
	const hi = $derived([0, 1, 2].map((d) => Math.max(...points.map((p) => p[d]))));
	const corner = (bits: number) => [0, 1, 2].map((d) => ((bits >> d) & 1 ? hi[d] : lo[d]));
	/** The 12 edges of the bounding box: corners that differ in one coordinate. */
	const edges = $derived(
		[0, 1, 2, 3, 4, 5, 6, 7].flatMap((a) =>
			[1, 2, 4]
				.filter((bit) => !(a & bit))
				.map((bit) => [project(corner(a)), project(corner(a | bit))])
		)
	);
	const axisMarks = $derived(
		axisLabels
			? [1, 2, 4].map((bit, d) => {
					const end = project(corner(bit));
					const start = project(corner(0));
					return {
						text: axisLabels[d],
						x: start.x + (end.x - start.x) * 1.08,
						y: start.y + (end.y - start.y) * 1.08
					};
				})
			: []
	);

	const STEP = Math.PI / 18;
	const deg = (r: number) => Math.round((r * 180) / Math.PI);
	const yawDegrees = $derived(((deg(view.yaw) % 360) + 360) % 360);
	const clampPitch = (p: number) => Math.min(Math.PI / 2, Math.max(-Math.PI / 2, p));

	let dragFrom: { x: number; y: number } | null = null;
	function down(e: PointerEvent) {
		dragFrom = { x: e.clientX, y: e.clientY };
		(e.currentTarget as Element).setPointerCapture(e.pointerId);
	}
	function move(e: PointerEvent) {
		if (!dragFrom) return;
		const dx = e.clientX - dragFrom.x;
		const dy = e.clientY - dragFrom.y;
		dragFrom = { x: e.clientX, y: e.clientY };
		view = { ...view, yaw: view.yaw + dx * 0.01, pitch: clampPitch(view.pitch + dy * 0.01) };
	}
	function up() {
		dragFrom = null;
	}
	function key(e: KeyboardEvent) {
		const k = e.shiftKey ? 3 : 1;
		const turn = { ArrowLeft: -1, ArrowRight: 1 }[e.key];
		const tilt = { ArrowDown: -1, ArrowUp: 1 }[e.key];
		if (turn) view = { ...view, yaw: view.yaw + turn * k * STEP };
		else if (tilt) view = { ...view, pitch: clampPitch(view.pitch + tilt * k * STEP) };
		else return;
		e.preventDefault();
	}
</script>

<g class="scatter3d">
	{#each edges as [a, b], i (i)}
		<line class="edge" x1={a.x} y1={a.y} x2={b.x} y2={b.y} />
	{/each}
	{#each axisMarks as m (m.text)}
		<text class="axis" x={m.x} y={m.y} text-anchor="middle" dominant-baseline="middle"
			>{m.text}</text
		>
	{/each}
	{#if path}
		{#each shown as p, i (i)}
			{#if i + 1 < shown.length || path === 'closed'}
				{@const q = shown[(i + 1) % shown.length]}
				<line class="link" x1={p.x} y1={p.y} x2={q.x} y2={q.y} />
			{/if}
		{/each}
	{/if}
	{#each order as i (i)}
		{@const p = shown[i]}
		{@const f = far(p.depth)}
		<circle
			class="pt"
			cx={p.x}
			cy={p.y}
			r={radius * (1.15 - 0.4 * f)}
			style="--c: {colorOf(i)}; opacity: {1 - 0.45 * f}"
		/>
	{/each}
	{@render children?.(project)}
	<rect
		class="handle"
		width={innerWidth}
		height={innerHeight}
		tabindex="0"
		role="slider"
		aria-label={label}
		aria-valuemin={0}
		aria-valuemax={359}
		aria-valuenow={yawDegrees}
		aria-valuetext={describe(yawDegrees, deg(view.pitch))}
		onpointerdown={down}
		onpointermove={move}
		onpointerup={up}
		onpointercancel={up}
		onkeydown={key}
	/>
</g>

<style>
	.edge {
		stroke: var(--border);
	}
	.axis {
		font-size: 0.75rem;
		fill: var(--ink-2);
	}
	.link {
		stroke: var(--ink-2);
		stroke-opacity: 0.35;
	}
	.pt {
		fill: var(--c);
		stroke: var(--surface);
		stroke-width: 0.6;
		pointer-events: none;
	}
	.handle {
		fill: transparent;
		cursor: grab;
		touch-action: none;
	}
	.handle:active {
		cursor: grabbing;
	}
</style>

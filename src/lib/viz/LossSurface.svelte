<!--
	Contour map of a loss over two parameters (a on the x axis, b on the y axis), with an optional
	optimisation path and a marker for the current parameters. With `onpick`, clicking the map or
	moving the marker with the arrow keys picks new parameters. Rendered inside a <Chart> snippet.
	Darker bands = lower loss.
-->
<script lang="ts">
	import { contourPaths, logThresholds, sampleGrid } from './grid.ts';
	import type { InvertibleScale } from './types';

	interface AB {
		a: number;
		b: number;
	}

	let {
		loss,
		xScale,
		yScale,
		innerWidth,
		innerHeight,
		levels = 12,
		cells = 64,
		path = [],
		current,
		onpick,
		describe = (p: AB) => `${p.a}, ${p.b}`
	}: {
		loss: (a: number, b: number) => number;
		xScale: InvertibleScale;
		yScale: InvertibleScale;
		innerWidth: number;
		innerHeight: number;
		/** Number of contour lines (log-spaced between the smallest and largest loss shown). */
		levels?: number;
		cells?: number;
		/** Optimisation path, drawn as a line with dots. */
		path?: AB[];
		/** The parameters currently shown elsewhere (e.g. your line). */
		current?: AB;
		onpick?: (p: AB) => void;
		/** Accessible description of the current marker. */
		describe?: (p: AB) => string;
	} = $props();

	const grid = $derived.by(() => {
		const nx = Math.max(4, cells);
		const ny = Math.max(4, Math.round((nx * innerHeight) / Math.max(1, innerWidth)));
		const values = sampleGrid(
			loss,
			xScale.domain() as [number, number],
			yScale.domain() as [number, number],
			nx,
			ny
		);
		return { nx, ny, values };
	});

	// Contours of −log(loss) so that the "≥ threshold" regions are the low-loss areas.
	const bands = $derived.by(() => {
		const { nx, ny, values } = grid;
		const finite = values.filter((v) => Number.isFinite(v) && v > 0);
		if (!finite.length) return [];
		const lo = Math.min(...finite);
		const hi = Math.max(...finite);
		const thresholds = logThresholds(lo, hi, levels)
			.reverse()
			.map((t) => -Math.log(t));
		const neg = values.map((v) => (Number.isFinite(v) && v > 0 ? -Math.log(v) : -Infinity));
		return contourPaths(neg, nx, ny, thresholds, innerWidth, innerHeight).map((d, i) => ({
			d,
			level: (i + 1) / levels
		}));
	});

	const pathD = $derived(
		path.length > 1
			? 'M' + path.map((p) => `${xScale(p.a).toFixed(1)},${yScale(p.b).toFixed(1)}`).join('L')
			: ''
	);

	const uid = $props.id();
	const inset = 1;
	const clipId = `surface-${uid}`;
	let area = $state<SVGRectElement>();
	const clampTo = (v: number, d: number[]) => Math.min(Math.max(...d), Math.max(Math.min(...d), v));

	function pick(e: MouseEvent) {
		if (!onpick || !area) return;
		const box = area.getBoundingClientRect();
		const px = ((e.clientX - box.left) / box.width) * innerWidth;
		const py = ((e.clientY - box.top) / box.height) * innerHeight;
		onpick({ a: xScale.invert(px), b: yScale.invert(py) });
	}

	function onKey(e: KeyboardEvent) {
		if (!onpick || !current) return;
		const [x0, x1] = xScale.domain();
		const [y0, y1] = yScale.domain();
		const f = e.shiftKey ? 0.1 : 0.01;
		const da = (x1 - x0) * f;
		const db = (y1 - y0) * f;
		let next: AB | null = null;
		if (e.key === 'ArrowRight') next = { a: current.a + da, b: current.b };
		else if (e.key === 'ArrowLeft') next = { a: current.a - da, b: current.b };
		else if (e.key === 'ArrowUp') next = { a: current.a, b: current.b + db };
		else if (e.key === 'ArrowDown') next = { a: current.a, b: current.b - db };
		if (!next) return;
		e.preventDefault();
		onpick({ a: clampTo(next.a, xScale.domain()), b: clampTo(next.b, yScale.domain()) });
	}
</script>

<g class="surface">
	<clipPath id={clipId}>
		<rect
			x={inset}
			y={inset}
			width={Math.max(0, innerWidth - 2 * inset)}
			height={Math.max(0, innerHeight - 2 * inset)}
		/>
	</clipPath>
	<g clip-path="url(#{clipId})">
		{#each bands as band, i (i)}
			<path class="band" d={band.d} fill-opacity={0.05 + band.level * 0.3} />
		{/each}
	</g>
	<rect
		bind:this={area}
		width={innerWidth}
		height={innerHeight}
		fill="transparent"
		role="presentation"
		style:cursor={onpick ? 'crosshair' : undefined}
		onclick={pick}
	/>
	{#if pathD}
		<path class="path" d={pathD} />
		{#each path as p, i (i)}
			<circle class="step" cx={xScale(p.a)} cy={yScale(p.b)} r="2.5" />
		{/each}
	{/if}
	{#if current}
		{@const cx = xScale(clampTo(current.a, xScale.domain()))}
		{@const cy = yScale(clampTo(current.b, yScale.domain()))}
		{#if onpick}
			<circle
				class="current"
				{cx}
				{cy}
				r="7"
				tabindex="0"
				role="button"
				aria-label={describe(current)}
				onkeydown={onKey}
			/>
		{:else}
			<circle class="current" {cx} {cy} r="7" role="img" aria-label={describe(current)} />
		{/if}
	{/if}
</g>

<style>
	.band {
		fill: var(--series-1);
		stroke: var(--series-1);
		stroke-opacity: 0.5;
		stroke-width: 0.75;
	}
	.path {
		fill: none;
		stroke: var(--series-2);
		stroke-width: 2;
	}
	.step {
		fill: var(--series-2);
	}
	.current {
		fill: var(--series-3);
		stroke: var(--surface);
		stroke-width: 2;
	}
	.current:focus-visible {
		outline: none;
		stroke: var(--ink);
		stroke-width: 3;
	}
</style>

<script lang="ts">
	import { scaleLinear } from 'd3';
	import Chart from '#lib/viz/Chart.svelte';
	import AxisX from '#lib/viz/AxisX.svelte';
	import AxisY from '#lib/viz/AxisY.svelte';
	import Line from '#lib/viz/Line.svelte';
	import Area from '#lib/viz/Area.svelte';
	import RuleX from '#lib/viz/RuleX.svelte';
	import RuleY from '#lib/viz/RuleY.svelte';
	import Histogram from '#lib/viz/Histogram.svelte';
	import DensityCurve from '#lib/viz/DensityCurve.svelte';
	import IntervalStack from '#lib/viz/IntervalStack.svelte';
	import HoverLayer from '#lib/viz/HoverLayer.svelte';
	import Tooltip from '#lib/viz/Tooltip.svelte';
	import Legend from '#lib/viz/Legend.svelte';
	import { binValues } from '#lib/viz/bins.ts';
	import NumberInput from '#lib/ui/NumberInput.svelte';
	import SegmentedControl from '#lib/ui/SegmentedControl.svelte';
	import DraggableDots from '#lib/viz/DraggableDots.svelte';
	import DraggablePoints from '#lib/viz/DraggablePoints.svelte';

	const pdf = (x: number) => Math.exp(-(x * x) / 2) / Math.sqrt(2 * Math.PI);

	// Deterministic pseudo-normal data (sum of 6 uniforms from a small LCG).
	let s = 7;
	const rnd = () => (s = (s * 1664525 + 1013904223) % 4294967296) / 4294967296;
	const values = Array.from({ length: 600 }, () => {
		let acc = 0;
		for (let i = 0; i < 12; i++) acc += rnd();
		return acc - 6;
	});
	const bins = binValues(
		values,
		Array.from({ length: 15 }, (_, i) => -3.5 + i * 0.5),
		[-4, 4]
	).map((b) => ({ ...b, count: b.count / values.length / (b.x1 - b.x0) }));

	const linePts = Array.from({ length: 40 }, (_, i) => ({
		x: i,
		y: 0.5 + (0.3 * Math.sin(i / 5)) / (1 + i / 15)
	}));
	const band = linePts.map((p) => ({ x: p.x, y0: p.y - 0.1, y1: p.y + 0.1 }));

	const intervals = Array.from({ length: 30 }, () => {
		const est = rnd() * 0.8 - 0.4;
		return { lo: est - 0.25, hi: est + 0.25, est, hit: Math.abs(est) <= 0.25 };
	});

	let hoverX = $state<number | null>(null);
	let num = $state(0.5);
	let seg = $state<'a' | 'b'>('a');
	const z = 1.64;

	let dots = $state([2, 3, 3, 4, 5, 5, 5, 6, 8]);
	let scatter = $state([
		{ x: 1, y: 2 },
		{ x: 2, y: 3.5 },
		{ x: 4, y: 4 },
		{ x: 6, y: 7 },
		{ x: 8, y: 7.5 }
	]);
</script>

<svelte:head><title>Viz gallery (dev)</title></svelte:head>

<main>
	<h1>Viz primitives</h1>

	<section class="panel">
		<h2>Line, Area, RuleY, HoverLayer, Tooltip, Legend</h2>
		<Legend
			items={[
				{ label: 'Series', color: 'var(--series-1)' },
				{ label: 'Reference', color: 'var(--series-2)', dashed: true }
			]}
		/>
		<Chart label="Line demo" height={260}>
			{#snippet children({ innerWidth, innerHeight })}
				{@const x = scaleLinear().domain([0, 39]).range([0, innerWidth])}
				{@const y = scaleLinear().domain([0, 1]).range([innerHeight, 0])}
				{@const hi = hoverX === null ? null : Math.min(39, Math.max(0, Math.round(hoverX)))}
				<AxisY scale={y} {innerWidth} />
				<AxisX scale={x} {innerHeight} />
				<Area data={band} xScale={x} yScale={y} />
				<RuleY value={0.5} yScale={y} {innerWidth} label="p = 0.50" />
				<Line points={linePts} xScale={x} yScale={y} />
				<Line
					points={linePts.map((p) => ({ x: p.x, y: 0.8 - p.y / 2 }))}
					xScale={x}
					yScale={y}
					color="var(--series-2)"
					dashed
				/>
				{#if hi !== null}
					<RuleX value={hi} xScale={x} {innerHeight} dashed={false} color="var(--axis)" />
					<Tooltip
						x={x(hi)}
						y={y(linePts[hi].y)}
						{innerWidth}
						lines={[`x: ${hi}`, `y: ${linePts[hi].y.toFixed(3)}`]}
					/>
				{/if}
				<HoverLayer xScale={x} {innerWidth} {innerHeight} bind:x={hoverX} />
			{/snippet}
		</Chart>
	</section>

	<section class="panel">
		<h2>Histogram + DensityCurve + RuleX</h2>
		<Chart label="Histogram demo" height={280}>
			{#snippet children({ innerWidth, innerHeight })}
				{@const x = scaleLinear().domain([-4, 4]).range([0, innerWidth])}
				{@const y = scaleLinear().domain([0, 0.5]).range([innerHeight, 0])}
				<AxisY scale={y} {innerWidth} />
				<AxisX scale={x} {innerHeight} />
				<Histogram {bins} xScale={x} yScale={y} highlight={(b) => b.x0 >= z} />
				<DensityCurve fn={pdf} xScale={x} yScale={y} color="var(--ink)" />
				<RuleX value={z} xScale={x} {innerHeight} label="critical value" />
			{/snippet}
		</Chart>
	</section>

	<section class="panel">
		<h2>DensityCurve with shaded tails (±Infinity)</h2>
		<Chart label="Density demo" height={260}>
			{#snippet children({ innerWidth, innerHeight })}
				{@const x = scaleLinear().domain([-4, 4]).range([0, innerWidth])}
				{@const y = scaleLinear().domain([0, 0.45]).range([innerHeight, 0])}
				<AxisY scale={y} {innerWidth} />
				<AxisX scale={x} {innerHeight} />
				<DensityCurve
					fn={pdf}
					xScale={x}
					yScale={y}
					fill
					shade={[
						{ from: z, to: Infinity, label: 'p/2' },
						{ from: -Infinity, to: -z, color: 'var(--series-2)' }
					]}
				/>
				<RuleX value={2.1} xScale={x} {innerHeight} label="observed z" />
			{/snippet}
		</Chart>
	</section>

	<section class="panel">
		<h2>IntervalStack</h2>
		<Chart label="Interval demo" height={320}>
			{#snippet children({ innerWidth, innerHeight })}
				{@const x = scaleLinear().domain([-0.6, 0.6]).range([0, innerWidth])}
				<AxisX scale={x} {innerHeight} />
				<IntervalStack {intervals} xScale={x} {innerHeight} truth={0} truthLabel="truth" />
			{/snippet}
		</Chart>
	</section>

	<section class="panel inputs">
		<h2>NumberInput, SegmentedControl</h2>
		<NumberInput label="Rate" bind:value={num} min={0} max={1} step={0.05} />
		<NumberInput label="Share" bind:value={num} min={0} max={1} step={0.05} suffix="%" />
		<p>value: {num}</p>
		<SegmentedControl
			label="Mode"
			bind:value={seg}
			options={[
				{ value: 'a', label: 'One-sided' },
				{ value: 'b', label: 'Two-sided' }
			]}
		/>
		<p>selected: {seg}</p>
	</section>
	<section class="panel">
		<h2>DraggableDots (click to add, double-click / Delete to remove)</h2>
		<Chart label="Draggable dots" height={140} margin={{ top: 8, right: 16, bottom: 30, left: 16 }}>
			{#snippet children({ innerWidth, innerHeight })}
				{@const x = scaleLinear().domain([0, 10]).range([0, innerWidth])}
				<AxisX scale={x} {innerHeight} />
				<DraggableDots
					bind:values={dots}
					xScale={x}
					{innerWidth}
					{innerHeight}
					step={0.5}
					addOnClick
					removable
					highlight={(v) => v > 7}
				/>
			{/snippet}
		</Chart>
		<p class="dots-out">values: {dots.join(', ')}</p>
	</section>

	<section class="panel">
		<h2>DraggablePoints</h2>
		<Chart label="Draggable scatter" height={260}>
			{#snippet children({ innerWidth, innerHeight })}
				{@const x = scaleLinear().domain([0, 10]).range([0, innerWidth])}
				{@const y = scaleLinear().domain([0, 10]).range([innerHeight, 0])}
				<AxisX scale={x} {innerHeight} grid />
				<AxisY scale={y} {innerWidth} />
				<DraggablePoints
					bind:points={scatter}
					xScale={x}
					yScale={y}
					{innerWidth}
					{innerHeight}
					stepX={0.1}
					stepY={0.1}
					addOnClick
					removable
				/>
			{/snippet}
		</Chart>
		<p class="pts-out">points: {scatter.map((p) => `(${p.x}, ${p.y})`).join(' ')}</p>
	</section>
</main>

<style>
	main {
		max-width: var(--content-width);
		margin: 0 auto;
		padding: 1.5rem 1rem 4rem;
		display: grid;
		gap: 1.5rem;
	}
	section {
		display: grid;
		gap: 0.75rem;
	}
	h1,
	h2,
	p {
		margin: 0;
	}
	h2 {
		font-size: 1rem;
	}
	.inputs {
		justify-items: start;
	}
</style>

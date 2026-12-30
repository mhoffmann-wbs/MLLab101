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
	import PythonPanel from '#lib/python/PythonPanel.svelte';
	import HoverLayer from '#lib/viz/HoverLayer.svelte';
	import Tooltip from '#lib/viz/Tooltip.svelte';
	import Legend from '#lib/viz/Legend.svelte';
	import { binValues } from '#lib/viz/bins.ts';
	import NumberInput from '#lib/ui/NumberInput.svelte';
	import SegmentedControl from '#lib/ui/SegmentedControl.svelte';
	import DraggableDots from '#lib/viz/DraggableDots.svelte';
	import DraggablePoints from '#lib/viz/DraggablePoints.svelte';

	const netLayers: Layer[] = [
		{
			W: [
				[6, -4],
				[6, -4]
			],
			b: [-3, 7]
		},
		{ W: [[8], [8]], b: [-12] }
	];
	let netSel = $state<NetworkSelection | null>(null);
	const netValues = $derived(
		forward({ layers: netLayers, activation: 'logistic', output: 'logistic' }, [1, 0]).a
	);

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
	import DecisionRegion from '#lib/viz/DecisionRegion.svelte';
	import LossSurface from '#lib/viz/LossSurface.svelte';
	import TreeDiagram from '#lib/viz/TreeDiagram.svelte';
	import NetworkDiagram, { type NetworkSelection } from '#lib/viz/NetworkDiagram.svelte';
	import { forward, type Layer } from '#lib/ml/nn.ts';
	import Dendrogram from '#lib/viz/Dendrogram.svelte';
	import LabelMap from '#lib/viz/LabelMap.svelte';
	import Scatter3D from '#lib/viz/Scatter3D.svelte';
	import { trefoil } from '#lib/data/clusters.ts';
	import { linkage } from '#lib/ml/hierarchical.ts';
	import { villages } from '#lib/data/clusters.ts';
	import { growTree } from '#lib/ml/tree.ts';
	import PlayControls from '#lib/ui/PlayControls.svelte';
	import { Stepper } from '#lib/ui/stepper.svelte.ts';
	import { blobs, moons } from '#lib/data/synthetic.ts';
	import { apartments } from '#lib/data/apartments.ts';
	import { gradientDescent, mse } from '#lib/ml/linreg.ts';

	// DecisionRegion demos: a logistic boundary on two blobs, nearest-centre softmax on three.
	const two = blobs(3, {
		centers: [
			[3, 3],
			[7, 6]
		],
		n: 30,
		sd: 1.1
	});
	let tilt = $state(1);
	const logistic = (x: number, y: number) => {
		const p = 1 / (1 + Math.exp(-tilt * (x + y - 9.5)));
		return [1 - p, p];
	};
	const centres: [number, number][] = [
		[2.5, 7],
		[7.5, 7],
		[5, 2.5]
	];
	const three = blobs(4, { centers: centres, n: 25, sd: 1 });
	const softmax = (x: number, y: number) => {
		const e = centres.map(([cx, cy]) => Math.exp(-((x - cx) ** 2 + (y - cy) ** 2) / 4));
		const s = e.reduce((a, b) => a + b, 0);
		return e.map((v) => v / s);
	};
	const moonPts = moons(5, { n: 40 });
	const moonTree = growTree(
		moonPts.map((p) => [p.x1, p.x2]),
		moonPts.map((p) => p.label),
		{ maxDepth: 2 }
	);

	// Dendrogram demo: average linkage of the villages, draggable cut.
	const villageMerges = linkage(
		villages.map((v) => [v.x, v.y]),
		'average'
	);
	let villageCut = $state(2.5);

	// LossSurface + PlayControls demo: MSE of the apartment line, gradient descent from a pick.
	const apt = apartments();
	const ax = apt.map((d) => d.size);
	const ay = apt.map((d) => d.rent);
	let start = $state({ a: 2, b: 900 });
	const stepper = new Stepper({ interval: 60 });
	const gdPath = $derived(
		gradientDescent(ax, ay, { slope: start.a, intercept: start.b }, { steps: 40 }).map((l) => ({
			a: l.slope,
			b: l.intercept
		}))
	);
	$effect(() => () => stepper.pause());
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

	<section class="panel">
		<h2>DecisionRegion (binary, tilt = {tilt.toFixed(1)})</h2>
		<NumberInput label="tilt" bind:value={tilt} min={0.1} max={5} step={0.1} />
		<Chart label="Decision region demo" height={260}>
			{#snippet children({ innerWidth, innerHeight })}
				{@const x = scaleLinear().domain([0, 10]).range([0, innerWidth])}
				{@const y = scaleLinear().domain([0, 10]).range([innerHeight, 0])}
				<DecisionRegion probabilities={logistic} xScale={x} yScale={y} {innerWidth} {innerHeight} />
				<AxisX scale={x} {innerHeight} />
				<AxisY scale={y} {innerWidth} grid={false} />
				{#each two as p, i (i)}
					<circle cx={x(p.x1)} cy={y(p.x2)} r="4" fill="var(--series-{p.label + 1})" />
				{/each}
			{/snippet}
		</Chart>
	</section>

	<section class="panel">
		<h2>DecisionRegion (three classes) and moons data</h2>
		<Chart label="Three-class decision region demo" height={260}>
			{#snippet children({ innerWidth, innerHeight })}
				{@const x = scaleLinear().domain([0, 10]).range([0, innerWidth])}
				{@const y = scaleLinear().domain([0, 10]).range([innerHeight, 0])}
				<DecisionRegion probabilities={softmax} xScale={x} yScale={y} {innerWidth} {innerHeight} />
				<AxisX scale={x} {innerHeight} />
				<AxisY scale={y} {innerWidth} grid={false} />
				{#each three as p, i (i)}
					<circle cx={x(p.x1)} cy={y(p.x2)} r="4" fill="var(--series-{p.label + 1})" />
				{/each}
			{/snippet}
		</Chart>
		<Chart label="Moons dataset" height={200}>
			{#snippet children({ innerWidth, innerHeight })}
				{@const x = scaleLinear().domain([-1.5, 2.5]).range([0, innerWidth])}
				{@const y = scaleLinear().domain([-1, 1.5]).range([innerHeight, 0])}
				<AxisX scale={x} {innerHeight} />
				<AxisY scale={y} {innerWidth} />
				{#each moonPts as p, i (i)}
					<circle cx={x(p.x1)} cy={y(p.x2)} r="3.5" fill="var(--series-{p.label + 1})" />
				{/each}
			{/snippet}
		</Chart>
	</section>

	<section class="panel">
		<h2>TreeDiagram (CART, depth 2, on the moons)</h2>
		<TreeDiagram
			tree={moonTree}
			featureNames={['x1', 'x2']}
			classNames={['upper', 'lower']}
			classColors={['var(--series-1)', 'var(--series-2)']}
			label="Decision tree demo"
		/>
	</section>

	<section class="panel">
		<h2>Dendrogram (average linkage, drag the cut)</h2>
		<Chart
			label="Dendrogram demo"
			height={240}
			margin={{ top: 12, right: 16, bottom: 36, left: 44 }}
		>
			{#snippet children({ innerWidth, innerHeight })}
				{@const x = scaleLinear()
					.domain([-0.5, villages.length - 0.5])
					.range([0, innerWidth])}
				{@const y = scaleLinear().domain([0, 6]).range([innerHeight, 0])}
				<AxisY scale={y} {innerWidth} label="distance" />
				<Dendrogram
					merges={villageMerges}
					n={villages.length}
					xScale={x}
					yScale={y}
					{innerWidth}
					{innerHeight}
					leafLabels={villages.map((v) => v.name)}
					colors={[
						'var(--series-1)',
						'var(--series-2)',
						'var(--series-3)',
						'var(--series-4)',
						'var(--series-5)'
					]}
					cut={villageCut}
					oncut={(h) => (villageCut = h)}
				/>
			{/snippet}
		</Chart>
	</section>

	<section class="panel">
		<h2>LabelMap (labelled class discs, ringed points)</h2>
		<LabelMap
			codes={Array.from({ length: 40 }, (_, i) => [
				(i % 10) + Math.sin(i) * 0.6,
				Math.floor(i / 10) + Math.cos(i * 1.7) * 0.4
			])}
			labels={Array.from({ length: 40 }, (_, i) => i % 10)}
			xDomain={[-1, 10]}
			yDomain={[-1, 4]}
			label="LabelMap demo"
			xLabel="dimension 1"
			yLabel="dimension 2"
			height={240}
			ringed={[3, 17]}
		/>
	</section>

	<section class="panel">
		<h2>Scatter3D (drag or arrow keys to turn; closed path)</h2>
		<Chart
			label="Scatter3D demo: a trefoil knot"
			height={280}
			margin={{ top: 8, right: 8, bottom: 8, left: 8 }}
		>
			{#snippet children({ innerWidth, innerHeight })}
				<Scatter3D
					points={trefoil.X}
					colors={trefoil.t.map((t) => (t < Math.PI ? 'var(--series-1)' : 'var(--series-2)'))}
					{innerWidth}
					{innerHeight}
					path="closed"
					axisLabels={['x', 'y', 'z']}
					label="Turn the 3-D view"
				/>
			{/snippet}
		</Chart>
	</section>

	<section class="panel">
		<h2>LossSurface + PlayControls (click to pick a start)</h2>
		<Chart
			label="Loss surface demo"
			height={300}
			margin={{ top: 16, right: 16, bottom: 44, left: 60 }}
		>
			{#snippet children({ innerWidth, innerHeight })}
				{@const x = scaleLinear().domain([-5, 25]).range([0, innerWidth])}
				{@const y = scaleLinear().domain([-500, 1500]).range([innerHeight, 0])}
				<LossSurface
					loss={(a, b) => mse({ slope: a, intercept: b }, ax, ay)}
					xScale={x}
					yScale={y}
					{innerWidth}
					{innerHeight}
					path={gdPath.slice(0, stepper.index + 1)}
					current={start}
					onpick={(p) => {
						start = p;
						stepper.load(gdPath.length);
					}}
					describe={(p) => `slope ${p.a.toFixed(1)}, intercept ${p.b.toFixed(0)}`}
				/>
				<AxisX scale={x} {innerHeight} label="slope" />
				<AxisY scale={y} {innerWidth} label="intercept" grid={false} />
			{/snippet}
		</Chart>
		<PlayControls {stepper} />
	</section>

	<section class="panel">
		<h2>NetworkDiagram (click or focus a unit or edge; dashed = negative weight)</h2>
		<NetworkDiagram
			layers={netLayers}
			label="A 2-2-1 network with example weights"
			labels={[['x1', 'x2'], ['h1', 'h2'], ['ŷ']]}
			columnTitles={['input', 'hidden', 'output']}
			values={netValues}
			showBias
			selected={netSel}
			onselect={(s) => (netSel = s)}
		/>
	</section>

	<section class="panel">
		<h2>PythonPanel with framework tabs (deep-learning modules)</h2>
		<PythonPanel
			code={{
				numpy: 'import numpy as np\nprint(np.tanh(np.array([-1.0, 0.0, 1.0])))',
				pytorch: 'import torch\nprint(torch.tanh(torch.tensor([-1.0, 0.0, 1.0])))',
				keras: 'import tensorflow as tf\nprint(tf.math.tanh([-1.0, 0.0, 1.0]).numpy())'
			}}
		/>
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

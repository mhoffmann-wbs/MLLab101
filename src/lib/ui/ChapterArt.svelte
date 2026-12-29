<!--
	Decorative illustration for a chapter tile on the start page (vocabulary in art.css). The resting
	state is the finished picture; hovering or focusing the surrounding `.tile` plays the animation.
-->
<script lang="ts">
	import { ART_H, ART_W, BASE, polyline } from './art.ts';

	let { chapter }: { chapter: string } = $props();

	// features – three features on very different scales, then standardised to one height
	const rawBars = [
		{ h: 12, c: 'c1' },
		{ h: 82, c: 'c2' },
		{ h: 34, c: 'c3' }
	];

	// regression – scatter around a line, with residuals
	const lineAt = (x: number) => 98 - 0.32 * (x - 24);
	const noise = [6, -8, 3, 10, -5, 8, -9, 4, -6, 9, -3, -10, 5, -4];
	const scatter = [32, 44, 58, 66, 80, 92, 104, 116, 128, 142, 154, 168, 182, 198].map((x, i) => ({
		x,
		y: lineAt(x) + noise[i]
	}));

	// classification – two classes separated by two axis-parallel tree splits
	const classA = [
		[40, 30],
		[58, 48],
		[46, 70],
		[72, 26],
		[88, 58],
		[64, 88],
		[150, 24],
		[172, 38]
	];
	const classB = [
		[138, 66],
		[160, 84],
		[184, 72],
		[200, 92],
		[150, 96],
		[196, 56],
		[120, 88]
	];

	// evaluation – ROC curve above the diagonal
	const roc = polyline(
		Array.from({ length: 25 }, (_, i) => {
			const f = i / 24;
			return [32 + f * 176, BASE - Math.pow(f, 0.28) * 84];
		})
	);

	// clustering – three clusters with their centres
	const clusters = [
		{ cx: 62, cy: 40, c: 'c1' },
		{ cx: 170, cy: 36, c: 'c2' },
		{ cx: 118, cy: 86, c: 'c3' }
	];
	const offsets = [
		[-14, -6],
		[10, -10],
		[-6, 12],
		[14, 8],
		[0, -16],
		[-16, 10]
	];

	// dimensionality reduction – a tilted cloud, its principal axis, each point dropped onto the axis
	const pc = { x: 120, y: 60, ux: 0.928, uy: -0.371 };
	const cloud = [
		[-78, 6],
		[-62, -10],
		[-48, 12],
		[-34, -6],
		[-20, 14],
		[-8, -12],
		[6, 8],
		[20, -14],
		[34, 10],
		[48, -8],
		[62, 12],
		[76, -6]
	].map(([t, o]) => ({
		x: pc.x + t * pc.ux - o * pc.uy,
		y: pc.y + t * pc.uy + o * pc.ux,
		px: pc.x + t * pc.ux,
		py: pc.y + t * pc.uy
	}));

	// time series – trend + season, then a dashed forecast
	const series = (x: number) => 82 - 0.18 * (x - 24) - 14 * Math.sin((x - 24) / 9);
	const history = polyline(Array.from({ length: 33 }, (_, i) => [24 + i * 4, series(24 + i * 4)]));
	const forecast = polyline(
		Array.from({ length: 15 }, (_, i) => [152 + i * 4, series(152 + i * 4)])
	);

	// neural networks – a 2-3-1 network
	const layers = [
		[44, 76].map((y) => ({ x: 52, y })),
		[28, 60, 92].map((y) => ({ x: 120, y })),
		[60].map((y) => ({ x: 188, y }))
	];
	const edges = layers
		.slice(0, -1)
		.flatMap((layer, l) => layer.flatMap((a) => layers[l + 1].map((b) => ({ a, b }))));

	// explainability – a waterfall from the base value to one prediction, one bar per feature
	const steps = [56, -24, 38, -14, 12];
	const waterfall = steps.map((d, i) => {
		const start = 72 + steps.slice(0, i).reduce((a, b) => a + b, 0);
		return { x: Math.min(start, start + d), w: Math.abs(d), y: 14 + i * 18, up: d > 0 };
	});
	const wfEnd = 72 + steps.reduce((a, b) => a + b, 0);

	// deep learning – training loss keeps falling, validation loss turns up: early stopping cuts at its minimum
	// (SVG y grows downward, so a falling loss is a rising y)
	const trainY = (x: number) => 88 - 70 * Math.exp(-(x - 24) / 34);
	const valY = (x: number) => trainY(x) - 7 - 0.0016 * Math.max(0, x - 76) ** 2;
	const curve = (f: (x: number) => number) =>
		polyline(Array.from({ length: 49 }, (_, i) => [24 + i * 4, f(24 + i * 4)]));
	const stopX = Array.from({ length: 49 }, (_, i) => 24 + i * 4).reduce((best, x) =>
		valY(x) > valY(best) ? x : best
	);
</script>

<svg class="art" viewBox="0 0 {ART_W} {ART_H}" aria-hidden="true" focusable="false">
	{#if chapter === 'features'}
		<line class="axis" x1="24" x2="216" y1={BASE} y2={BASE} />
		{#each rawBars as b, i (i)}
			<rect class="soft {b.c}" x={44 + i * 28} y={BASE - b.h} width="20" height={b.h} rx="2" />
			<rect
				class="fill grow {b.c}"
				style="--i: {i}"
				x={140 + i * 28}
				y={BASE - 50}
				width="20"
				height="50"
				rx="2"
			/>
		{/each}
		<path class="guide solid" d="M116,52 L128,52 M122,46 L128,52 L122,58" />
	{:else if chapter === 'regression'}
		<line class="axis" x1="24" x2="216" y1={BASE + 8} y2={BASE + 8} />
		{#each scatter as p, i (i)}
			<line
				class="guide fade"
				style="--i: {i}; --d: 0.4s; stroke-dasharray: 2 2"
				x1={p.x}
				x2={p.x}
				y1={p.y}
				y2={lineAt(p.x)}
			/>
		{/each}
		<line class="line c2 thick swing" x1="24" x2="216" y1={lineAt(24)} y2={lineAt(216)} />
		{#each scatter as p, i (i)}
			<circle class="dot pop" style="--i: {i}" cx={p.x} cy={p.y} r="4.5" />
		{/each}
	{:else if chapter === 'classification'}
		<line
			class="guide solid draw"
			style="--d: 0.1s"
			x1="112"
			x2="112"
			y1="12"
			y2="108"
			pathLength="1"
		/>
		<line
			class="guide solid draw"
			style="--d: 0.6s"
			x1="112"
			x2="216"
			y1="50"
			y2="50"
			pathLength="1"
		/>
		{#each classA as [x, y], i (i)}
			<circle class="dot pop c1" style="--i: {i}" cx={x} cy={y} r="4.5" />
		{/each}
		{#each classB as [x, y], i (i)}
			<rect class="dot pop c2" style="--i: {i + 8}" x={x - 4} y={y - 4} width="8" height="8" />
		{/each}
	{:else if chapter === 'evaluation'}
		<line class="axis" x1="32" x2="208" y1={BASE} y2={BASE} />
		<line class="axis" x1="32" x2="32" y1={BASE} y2="12" />
		<line class="guide" x1="32" x2="208" y1={BASE} y2="16" />
		<path class="soft c1 fade" style="--d: 0.7s" d={`${roc}L208,${BASE}L32,${BASE}Z`} />
		<path class="line c1 thick draw" d={roc} pathLength="1" />
	{:else if chapter === 'clustering'}
		{#each clusters as cl, k (k)}
			{#each offsets as [dx, dy], i (i)}
				<circle
					class="dot pop {cl.c}"
					style="--i: {k * 6 + i}"
					cx={cl.cx + dx * (1 + k * 0.15)}
					cy={cl.cy + dy}
					r="4.5"
				/>
			{/each}
			<path
				class="line thick fade {cl.c}"
				style="--d: {0.7 + k * 0.1}s"
				d="M{cl.cx - 6},{cl.cy - 6}L{cl.cx + 6},{cl.cy + 6}M{cl.cx - 6},{cl.cy + 6}L{cl.cx +
					6},{cl.cy - 6}"
			/>
		{/each}
	{:else if chapter === 'dimensionality-reduction'}
		{#each cloud as p, i (i)}
			<line
				class="guide fade"
				style="--i: {i}; --d: 0.7s; stroke-dasharray: 2 2"
				x1={p.x}
				y1={p.y}
				x2={p.px}
				y2={p.py}
			/>
		{/each}
		<line
			class="line c2 thick draw"
			style="--d: 0.3s"
			x1={pc.x - 96 * pc.ux}
			y1={pc.y - 96 * pc.uy}
			x2={pc.x + 96 * pc.ux}
			y2={pc.y + 96 * pc.uy}
			pathLength="1"
		/>
		{#each cloud as p, i (i)}
			<circle class="dot pop" style="--i: {i}" cx={p.x} cy={p.y} r="4.5" />
		{/each}
		{#each cloud as p, i (i)}
			<circle class="dot pop c2" style="--i: {i + 12}" cx={p.px} cy={p.py} r="2.5" />
		{/each}
	{:else if chapter === 'time-series'}
		<line class="axis" x1="24" x2="216" y1={BASE + 8} y2={BASE + 8} />
		<line class="guide" x1="152" x2="152" y1="12" y2={BASE + 8} />
		<path class="line c1 draw" style="--d: 0s" d={history} pathLength="1" />
		<path class="line c2 dashed reveal" style="--d: 0.8s" d={forecast} />
	{:else if chapter === 'neural-networks'}
		{#each edges as e, i (i)}
			<line
				class="guide solid fade"
				style="--d: {0.1 + i * 0.04}s"
				x1={e.a.x}
				y1={e.a.y}
				x2={e.b.x}
				y2={e.b.y}
			/>
		{/each}
		{#each layers as layer, l (l)}
			{#each layer as n, i (i)}
				<circle class="dot pop c{l + 1}" style="--i: {l * 3 + i}" cx={n.x} cy={n.y} r="9" />
			{/each}
		{/each}
	{:else if chapter === 'explainability'}
		<line class="guide" x1="72" x2="72" y1="8" y2="110" />
		<line class="guide solid fade" style="--d: 0.9s" x1={wfEnd} x2={wfEnd} y1="8" y2="110" />
		{#each waterfall as b, i (i)}
			<rect
				class="fill grow-x {b.up ? 'c1' : 'c2'}"
				style="--i: {i}{b.up ? '' : '; transform-origin: 100% 50%'}"
				x={b.x}
				y={b.y}
				width={b.w}
				height="12"
				rx="2"
			/>
		{/each}
	{:else if chapter === 'deep-learning'}
		<line class="axis" x1="24" x2="216" y1={BASE + 8} y2={BASE + 8} />
		<line class="guide fade" style="--d: 1.1s" x1={stopX} x2={stopX} y1="12" y2={BASE + 8} />
		<path class="line c1 draw" d={curve(trainY)} pathLength="1" />
		<path class="line c2 draw" style="--d: 0.3s" d={curve(valY)} pathLength="1" />
		<circle class="dot pop c2" style="--i: 8" cx={stopX} cy={valY(stopX)} r="4.5" />
	{/if}
</svg>

<style>
	.line.thick {
		stroke-width: 3;
	}
	.guide.solid {
		stroke-dasharray: none;
	}
	.guide.solid.draw {
		stroke-dasharray: 1;
	}
	.swing {
		transform-box: fill-box;
		transform-origin: 50% 50%;
	}

	@media (prefers-reduced-motion: no-preference) {
		:global(.tile:is(:hover, :focus-visible)) .swing {
			animation: swing 0.8s cubic-bezier(0.34, 1.5, 0.64, 1) both;
		}
	}

	@keyframes swing {
		from {
			transform: rotate(-16deg);
		}
	}
</style>

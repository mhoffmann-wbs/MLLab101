<script lang="ts">
	import { scaleLinear } from 'd3';
	import { currentLang, fmt, t } from '#lib/i18n/index.ts';
	import {
		fitOls,
		gradientDescent,
		mse,
		predict,
		type Line as LineParams
	} from '#lib/ml/linreg.ts';
	import {
		apartments,
		apartmentsWithOutlier,
		OUTLIER,
		RENT_DOMAIN,
		SIZE_DOMAIN
	} from '#lib/data/apartments.ts';
	import Chart from '#lib/viz/Chart.svelte';
	import AxisX from '#lib/viz/AxisX.svelte';
	import AxisY from '#lib/viz/AxisY.svelte';
	import Line from '#lib/viz/Line.svelte';
	import DraggablePoints, { type Point } from '#lib/viz/DraggablePoints.svelte';
	import Legend from '#lib/viz/Legend.svelte';
	import Slider from '#lib/ui/Slider.svelte';
	import Button from '#lib/ui/Button.svelte';
	import SegmentedControl from '#lib/ui/SegmentedControl.svelte';
	import Scoreboard from '#lib/ui/Scoreboard.svelte';
	import PlayControls from '#lib/ui/PlayControls.svelte';
	import { Stepper } from '#lib/ui/stepper.svelte.ts';
	import PythonPanel from '#lib/python/PythonPanel.svelte';
	import { python } from './python.ts';

	const START: LineParams = { slope: 2, intercept: 900 };
	const SLOPE_RANGE = [-5, 25] as const;
	const INTERCEPT_RANGE = [-500, 1500] as const;
	/** x positions of the two drag handles on your line. */
	const HANDLE_X = [40, 110] as const;
	const STEPS = 40;

	const text = {
		en: {
			slope: 'Slope (€ per m²)',
			intercept: 'Intercept (€)',
			squares: 'Show squared errors',
			hint: 'Drag the two round handles to move your line, or use the sliders.',
			xAxis: 'Living area (m²)',
			yAxis: 'Rent per month (€)',
			chart:
				'Scatter plot of apartment size against rent, with your line, its squared errors and, after fitting, the algorithm’s line.',
			handle: 'Handle of your line at {x} m², rent {y} €',
			legData: 'apartments',
			legYours: 'your line',
			legModel: 'algorithm',
			legSquares: 'squared errors',
			lr: 'Learning rate',
			loss: 'MSE per step',
			lossChart: 'Line chart of the mean squared error after each gradient-descent step.',
			stepAxis: 'step',
			equation: 'rent ≈ {b} + {m} · size',
			rmse: 'A typical miss (√MSE) is about {r} €.',
			restart: 'Start again from your line',
			exRents: 'Rents',
			exOutlier: 'With an outlier',
			scenarioRents: '30 apartments: living area and monthly rent.',
			scenarioOutlier:
				'The same 30 apartments plus one more: 128 m² for 600 €, an old contract that was never raised. It sits at the far right edge of the data.',
			outlier: 'The 128 m² apartment',
			outlierIn: 'in the data',
			outlierOut: 'left out',
			outlierLabel: 'outlier',
			legOut: 'left out',
			slopes:
				'Least-squares slope with the outlier: {a} €/m², without it: {b} €/m². One apartment out of 31 moves it by {d} %.'
		},
		de: {
			slope: 'Steigung (€ pro m²)',
			intercept: 'Achsenabschnitt (€)',
			squares: 'Quadrierte Fehler zeigen',
			hint: 'Zieh die beiden runden Griffe, um deine Gerade zu verschieben, oder nutze die Regler.',
			xAxis: 'Wohnfläche (m²)',
			yAxis: 'Miete pro Monat (€)',
			chart:
				'Streudiagramm von Wohnfläche gegen Miete mit deiner Geraden, ihren quadrierten Fehlern und nach dem Anpassen der Geraden des Algorithmus.',
			handle: 'Griff deiner Geraden bei {x} m², Miete {y} €',
			legData: 'Wohnungen',
			legYours: 'deine Gerade',
			legModel: 'Algorithmus',
			legSquares: 'quadrierte Fehler',
			lr: 'Lernrate',
			loss: 'MSE pro Schritt',
			lossChart:
				'Liniendiagramm des mittleren quadratischen Fehlers nach jedem Schritt des Gradientenabstiegs.',
			stepAxis: 'Schritt',
			equation: 'Miete ≈ {b} + {m} · Fläche',
			rmse: 'Ein typischer Fehler (√MSE) liegt bei etwa {r} €.',
			restart: 'Neu von deiner Geraden starten',
			exRents: 'Mieten',
			exOutlier: 'Mit Ausreißer',
			scenarioRents: '30 Wohnungen: Wohnfläche und Monatsmiete.',
			scenarioOutlier:
				'Dieselben 30 Wohnungen und eine weitere: 128 m² für 600 €, ein alter Vertrag, dessen Miete nie erhöht wurde. Sie liegt ganz rechts am Rand der Daten.',
			outlier: 'Die 128-m²-Wohnung',
			outlierIn: 'in den Daten',
			outlierOut: 'weggelassen',
			outlierLabel: 'Ausreißer',
			legOut: 'weggelassen',
			slopes:
				'Steigung der kleinsten Quadrate mit dem Ausreißer: {a} €/m², ohne ihn: {b} €/m². Eine von 31 Wohnungen verschiebt sie um {d} %.'
		}
	};

	const lang = $derived(currentLang());
	const L = $derived(text[lang]);
	const fill = (s: string, vars: Record<string, string | number>) =>
		s.replace(/\{(\w+)\}/g, (_, k) => String(vars[k]));

	type Example = 'rents' | 'outlier';
	let example = $state<Example>('rents');
	let outlierIn = $state<'in' | 'out'>('in');
	const clean = apartments();
	const withOutlier = apartmentsWithOutlier();
	/** Points drawn in the chart (the outlier stays visible, as a ring, when left out). */
	const data = $derived(example === 'outlier' ? withOutlier : clean);
	/** Points the lines are scored and fitted on. */
	const used = $derived(example === 'outlier' && outlierIn === 'in' ? withOutlier : clean);
	const xs = $derived(used.map((d) => d.size));
	const ys = $derived(used.map((d) => d.rent));
	const ols = $derived(fitOls(xs, ys));
	const bestMse = $derived(mse(ols, xs, ys));
	const slopeClean = fitOls(
		clean.map((d) => d.size),
		clean.map((d) => d.rent)
	).slope;
	const slopeOutlier = fitOls(
		withOutlier.map((d) => d.size),
		withOutlier.map((d) => d.rent)
	).slope;
	const isOutlier = (d: { size: number; rent: number }) => example === 'outlier' && d === OUTLIER;

	let mode = $state<'manual' | 'model'>('manual');
	let slope = $state(START.slope);
	let intercept = $state(START.intercept);
	let squares = $state<'on' | 'off'>('on');
	const showSquares = $derived(squares === 'on');
	let learningRate = $state(0.1);
	let path = $state<LineParams[]>([]);
	const stepper = new Stepper({ interval: 70 });

	const yours = $derived<LineParams>({ slope, intercept });
	const yourMse = $derived(mse(yours, xs, ys));
	const modelLine = $derived(path.length ? path[stepper.index] : null);
	const modelMse = $derived(modelLine ? mse(modelLine, xs, ys) : null);
	const losses = $derived(path.map((l) => mse(l, xs, ys)));

	const clamp = (v: number, [lo, hi]: readonly [number, number]) => Math.min(hi, Math.max(lo, v));

	// The handles are derived from slope/intercept; dragging one pivots the line around the other.
	const handles = $derived<Point[]>(HANDLE_X.map((x) => ({ x, y: predict(yours, x) })));
	function setHandles(next: Point[]) {
		const moved = next.findIndex((p, i) => p.y !== handles[i].y || p.x !== handles[i].x);
		if (moved < 0) return;
		const a = { x: HANDLE_X[moved], y: next[moved].y };
		const b = handles[1 - moved];
		const m = (b.y - a.y) / (b.x - a.x);
		slope = Number(clamp(m, SLOPE_RANGE).toFixed(2));
		intercept = Number(clamp(a.y - slope * a.x, INTERCEPT_RANGE).toFixed(1));
	}

	$effect(() => () => stepper.pause());

	function clearFit() {
		stepper.pause();
		path = [];
		stepper.load(0, { play: false });
	}
	function setExample(next: Example) {
		if (next === example) return;
		example = next;
		outlierIn = 'in';
		clearFit();
	}
	function setOutlierIn(next: 'in' | 'out') {
		if (next === outlierIn) return;
		outlierIn = next;
		clearFit();
	}

	function runFit() {
		path = gradientDescent(xs, ys, yours, { learningRate, steps: STEPS });
		stepper.load(path.length);
	}

	function reset() {
		clearFit();
		slope = START.slope;
		intercept = START.intercept;
		outlierIn = 'in';
		learningRate = 0.1;
	}

	/** Clip y = intercept + slope·x over the x domain to the y domain. */
	function segment(l: LineParams): Point[] {
		const [x0, x1] = SIZE_DOMAIN;
		const [ylo, yhi] = RENT_DOMAIN;
		if (Math.abs(l.slope) < 1e-12) {
			return l.intercept >= ylo && l.intercept <= yhi
				? [
						{ x: x0, y: l.intercept },
						{ x: x1, y: l.intercept }
					]
				: [];
		}
		const xa = (ylo - l.intercept) / l.slope;
		const xb = (yhi - l.intercept) / l.slope;
		const a = Math.max(x0, Math.min(xa, xb));
		const b = Math.min(x1, Math.max(xa, xb));
		if (!(a < b)) return [];
		return [
			{ x: a, y: predict(l, a) },
			{ x: b, y: predict(l, b) }
		];
	}

	let boxWidth = $state(0);
	const chartHeight = $derived(Math.round(Math.min(Math.max(boxWidth * 0.75, 300), 440)));

	const exampleOptions = $derived([
		{ value: 'rents' as const, label: L.exRents },
		{ value: 'outlier' as const, label: L.exOutlier }
	]);
	const outlierOptions = $derived([
		{ value: 'in' as const, label: L.outlierIn },
		{ value: 'out' as const, label: L.outlierOut }
	]);
	const modeOptions = $derived([
		{ value: 'manual' as const, label: t(lang, 'fit.manual') },
		{ value: 'model' as const, label: t(lang, 'fit.model') }
	]);
	const squareOptions = $derived([
		{ value: 'on' as const, label: lang === 'de' ? 'an' : 'on' },
		{ value: 'off' as const, label: lang === 'de' ? 'aus' : 'off' }
	]);
	const legendItems = $derived([
		{ label: L.legData, color: 'var(--series-1)', kind: 'dot' as const },
		...(example === 'outlier' && outlierIn === 'out'
			? [{ label: L.legOut, color: 'var(--ink-2)', kind: 'ring' as const }]
			: []),
		{ label: L.legYours, color: 'var(--series-3)', dashed: mode === 'model' },
		...(modelLine ? [{ label: L.legModel, color: 'var(--series-2)' }] : []),
		...(showSquares
			? [
					{
						label: L.legSquares,
						color: mode === 'model' && modelLine ? 'var(--series-2)' : 'var(--series-3)',
						kind: 'swatch' as const
					}
				]
			: [])
	]);
	const fmtNum = (v: number) => v.toLocaleString(lang);
	const fmtMse = (v: number) => (Number.isFinite(v) ? fmt(lang, v, 0) : '∞');
	const shown = $derived(mode === 'model' && modelLine ? modelLine : yours);
</script>

<div class="panel sim">
	<div class="top">
		<div class="field">
			<span class="label">{t(lang, 'fit.example')}</span>
			<SegmentedControl
				label={t(lang, 'fit.example')}
				options={exampleOptions}
				bind:value={() => example, setExample}
			/>
		</div>
		<p class="note scenario">
			{example === 'outlier' ? L.scenarioOutlier : L.scenarioRents}
		</p>
	</div>
	{#if example === 'outlier'}
		<div class="field">
			<span class="label">{L.outlier}</span>
			<SegmentedControl
				label={L.outlier}
				options={outlierOptions}
				bind:value={() => outlierIn, setOutlierIn}
			/>
		</div>
	{/if}
	<div class="field">
		<span class="label">{t(lang, 'fit.mode')}</span>
		<SegmentedControl label={t(lang, 'fit.mode')} options={modeOptions} bind:value={mode} />
	</div>

	{#if mode === 'manual'}
		<div class="controls">
			<Slider
				label={L.slope}
				bind:value={slope}
				min={SLOPE_RANGE[0]}
				max={SLOPE_RANGE[1]}
				step={0.1}
				format={(v) => fmt(lang, v, 1)}
			/>
			<Slider
				label={L.intercept}
				bind:value={intercept}
				min={INTERCEPT_RANGE[0]}
				max={INTERCEPT_RANGE[1]}
				step={5}
				format={(v) => fmt(lang, v, 0)}
			/>
			<div class="field">
				<span class="label">{L.squares}</span>
				<SegmentedControl label={L.squares} options={squareOptions} bind:value={squares} />
			</div>
		</div>
	{:else}
		<div class="controls">
			<Slider
				label={L.lr}
				bind:value={learningRate}
				min={0.01}
				max={1.1}
				step={0.01}
				format={(v) => fmt(lang, v, 2)}
			/>
			<div class="buttons">
				<Button variant="primary" onclick={runFit}
					>{path.length ? L.restart : t(lang, 'fit.run')}</Button
				>
			</div>
		</div>
		<PlayControls {stepper} />
	{/if}
	<div class="buttons">
		<Button onclick={reset}>{t(lang, 'controls.reset')}</Button>
	</div>

	<div class="main">
		<div class="plot" bind:clientWidth={boxWidth}>
			<Chart label={L.chart} height={chartHeight}>
				{#snippet children({ innerWidth, innerHeight })}
					{@const x = scaleLinear().domain(SIZE_DOMAIN).range([0, innerWidth])}
					{@const y = scaleLinear().domain(RENT_DOMAIN).range([innerHeight, 0])}
					<AxisY scale={y} {innerWidth} label={L.yAxis} grid format={fmtNum} />
					<AxisX scale={x} {innerHeight} label={L.xAxis} ticks={6} format={fmtNum} />
					{#if showSquares}
						{#each used as d, i (i)}
							{@const yh = clamp(predict(shown, d.size), RENT_DOMAIN)}
							{@const side = Math.abs(y(d.rent) - y(yh))}
							<rect
								class="square"
								class:model={mode === 'model' && modelLine}
								x={x(d.size) <= innerWidth - side ? x(d.size) : x(d.size) - side}
								y={Math.min(y(d.rent), y(yh))}
								width={side}
								height={side}
							/>
						{/each}
					{/if}
					<Line
						points={segment(yours)}
						xScale={x}
						yScale={y}
						color="var(--series-3)"
						dashed={mode === 'model'}
						width={2.5}
					/>
					{#if mode === 'model' && modelLine}
						<Line
							points={segment(modelLine)}
							xScale={x}
							yScale={y}
							color="var(--series-2)"
							width={2.5}
						/>
					{/if}
					{#each data as d, i (i)}
						<circle
							class="pt"
							class:out={isOutlier(d) && outlierIn === 'out'}
							cx={x(d.size)}
							cy={y(d.rent)}
							r="4.5"
						/>
						{#if isOutlier(d)}
							<text class="tag" x={x(d.size) - 10} y={y(d.rent) + 4} text-anchor="end"
								>{L.outlierLabel}</text
							>
						{/if}
					{/each}
					{#if mode === 'manual'}
						<DraggablePoints
							bind:points={() => handles, setHandles}
							xScale={x}
							yScale={y}
							{innerWidth}
							{innerHeight}
							stepY={5}
							radius={8}
							color="var(--series-3)"
							describe={(p) => fill(L.handle, { x: fmt(lang, p.x, 0), y: fmt(lang, p.y, 0) })}
						/>
					{/if}
				{/snippet}
			</Chart>
			{#if mode === 'manual'}<p class="hint">{L.hint}</p>{/if}
			<Legend items={legendItems} />
		</div>

		<div class="readout">
			<Scoreboard
				metric="MSE"
				yoursLabel={mode === 'model' && modelLine ? t(lang, 'fit.current') : undefined}
				yoursColor={mode === 'model' && modelLine ? 'var(--series-2)' : undefined}
				yours={mode === 'model' && modelMse !== null ? modelMse : yourMse}
				best={bestMse}
				format={fmtMse}
			/>
			<p class="eq tabular">
				{fill(L.equation, { b: fmt(lang, shown.intercept, 0), m: fmt(lang, shown.slope, 2) })}
			</p>
			{#if example === 'outlier'}
				<p class="note">
					{fill(L.slopes, {
						a: fmt(lang, slopeOutlier, 1),
						b: fmt(lang, slopeClean, 1),
						d: fmt(lang, (100 * (slopeClean - slopeOutlier)) / slopeClean, 0)
					})}
				</p>
			{/if}
			<p class="note">
				{fill(L.rmse, {
					r: fmtMse(Math.sqrt(mode === 'model' && modelMse !== null ? modelMse : yourMse))
				})}
			</p>
			{#if mode === 'model' && path.length}
				<Chart label={L.lossChart} height={150} margin={{ top: 8, right: 8, bottom: 30, left: 64 }}>
					{#snippet children({ innerWidth, innerHeight })}
						{@const finite = losses.filter(Number.isFinite)}
						{@const sx = scaleLinear()
							.domain([0, path.length - 1])
							.range([0, innerWidth])}
						{@const sy = scaleLinear()
							.domain([0, Math.min(Math.max(...finite, bestMse * 2), 1e7)])
							.range([innerHeight, 0])
							.clamp(true)}
						<AxisY scale={sy} {innerWidth} ticks={3} format={(v) => fmtMse(v)} />
						<AxisX scale={sx} {innerHeight} ticks={4} label={L.stepAxis} />
						<Line
							points={losses
								.slice(0, stepper.index + 1)
								.map((v, i) => ({ x: i, y: Math.min(v, 1e7) }))}
							xScale={sx}
							yScale={sy}
							color="var(--series-2)"
						/>
					{/snippet}
				</Chart>
				<p class="note">{L.loss}</p>
			{/if}
		</div>
	</div>
</div>

<PythonPanel
	code={python({
		sizes: clean.map((d) => d.size),
		rents: clean.map((d) => d.rent),
		slope,
		intercept,
		outlier: example === 'outlier' ? { ...OUTLIER, included: outlierIn === 'in' } : undefined
	})}
/>

<style>
	.sim {
		margin: 1.5rem 0;
		display: grid;
		gap: 1rem;
	}
	.top {
		display: flex;
		flex-wrap: wrap;
		gap: 0.5rem 1.5rem;
		align-items: end;
	}
	.scenario {
		flex: 1 1 240px;
	}
	.controls {
		display: grid;
		grid-template-columns: repeat(auto-fit, minmax(240px, 1fr));
		gap: 0.75rem 1.5rem;
		align-items: end;
	}
	.field {
		display: grid;
		gap: 0.25rem;
		justify-items: start;
	}
	.label {
		font-size: 0.9rem;
		color: var(--ink-2);
	}
	.buttons {
		display: flex;
		flex-wrap: wrap;
		gap: 0.4rem;
	}
	.main {
		display: grid;
		grid-template-columns: minmax(0, 1.5fr) minmax(220px, 1fr);
		gap: 1rem 1.5rem;
		align-items: start;
	}
	.plot {
		min-width: 0;
	}
	.hint {
		margin: 0.25rem 0 0.5rem;
		font-size: 0.85rem;
		color: var(--ink-2);
	}
	.pt {
		fill: var(--series-1);
		stroke: var(--surface);
		stroke-width: 1;
	}
	.pt.out {
		fill: none;
		stroke: var(--ink-2);
		stroke-width: 1.5;
	}
	.tag {
		font-size: 0.75rem;
		fill: var(--ink-2);
	}
	.square {
		fill: color-mix(in srgb, var(--series-3) 12%, transparent);
		stroke: color-mix(in srgb, var(--series-3) 45%, transparent);
		stroke-width: 1;
	}
	.square.model {
		fill: color-mix(in srgb, var(--series-2) 12%, transparent);
		stroke: color-mix(in srgb, var(--series-2) 45%, transparent);
	}
	.readout {
		background: var(--surface-2);
		border-radius: 8px;
		padding: 0.8rem 1rem;
		display: grid;
		gap: 0.5rem;
	}
	.eq {
		font-weight: 700;
		margin: 0.25rem 0 0;
	}
	.note {
		font-size: 0.85rem;
		color: var(--ink-2);
		margin: 0;
	}
	@media (max-width: 720px) {
		.main {
			grid-template-columns: minmax(0, 1fr);
		}
	}
</style>

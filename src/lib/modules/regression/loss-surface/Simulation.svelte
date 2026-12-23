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
	import { gradientDescentRaw, maxStableLearningRate } from '#lib/ml/features.ts';
	import { apartments, RENT_DOMAIN, SIZE_DOMAIN } from '#lib/data/apartments.ts';
	import Chart from '#lib/viz/Chart.svelte';
	import AxisX from '#lib/viz/AxisX.svelte';
	import AxisY from '#lib/viz/AxisY.svelte';
	import Line from '#lib/viz/Line.svelte';
	import LossSurface from '#lib/viz/LossSurface.svelte';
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
	const STEPS = 40;
	/** Raw descent crawls along the valley, so it gets more steps (and faster playback). */
	const STEPS_RAW = 200;
	/** The raw learning-rate slider is in units of 10⁻⁵. */
	const RAW_UNIT = 1e-5;

	const text = {
		en: {
			hint: 'Click the map, or focus the green dot and use the arrow keys (Shift for bigger steps).',
			hintAlgo: 'Click the map to move the starting point.',
			mapAxisX: 'Slope (€ per m²)',
			mapAxisY: 'Intercept (€)',
			map: 'Contour map of the mean squared error for every combination of slope and intercept. Darker means lower error. Your pick is a green dot; in Algorithm mode the descent path and the lowest point are added.',
			pick: 'Your point: slope {a} € per m², intercept {b} €',
			xAxis: 'Living area (m²)',
			yAxis: 'Rent per month (€)',
			chart:
				'Scatter plot of apartment size against rent, with the line that belongs to the picked point and, in Algorithm mode, the current line of the descent.',
			legData: 'apartments',
			legYours: 'your line',
			legModel: 'algorithm',
			legMin: 'lowest point',
			lr: 'Learning rate',
			loss: 'MSE per step',
			lossChart: 'Line chart of the mean squared error after each gradient-descent step.',
			stepAxis: 'step',
			equation: 'rent ≈ {b} + {m} · size',
			rmse: 'A typical miss (√MSE) is about {r} €.',
			restart: 'Start again from your point',
			exScaled: 'Standardised size',
			exRaw: 'Raw size (m²)',
			scenarioScaled:
				'Gradient descent first rescales the size to mean 0 and standard deviation 1, then steps. The path is drawn back on the slope–intercept map.',
			scenarioRaw:
				'Gradient descent steps directly in slope and intercept, with the size in m² as it is. Same data, same map, same starting point.',
			lrRaw: 'Learning rate (× 10⁻⁵)',
			maxLr:
				'Largest learning rate that does not blow up: {m} × 10⁻⁵. It is set by the steep slope direction; the flat intercept direction would allow about {r} times more.',
			moved: 'After {n} steps the intercept has moved by {d} € (it needs to move by {t} €).'
		},
		de: {
			hint: 'Klick auf die Karte oder fokussiere den grünen Punkt und nutze die Pfeiltasten (mit Umschalt für größere Schritte).',
			hintAlgo: 'Klick auf die Karte, um den Startpunkt zu verschieben.',
			mapAxisX: 'Steigung (€ pro m²)',
			mapAxisY: 'Achsenabschnitt (€)',
			map: 'Höhenlinienkarte des mittleren quadratischen Fehlers für jede Kombination aus Steigung und Achsenabschnitt. Dunkler heißt weniger Fehler. Deine Wahl ist ein grüner Punkt; im Modus Algorithmus kommen der Abstiegspfad und der tiefste Punkt dazu.',
			pick: 'Dein Punkt: Steigung {a} € pro m², Achsenabschnitt {b} €',
			xAxis: 'Wohnfläche (m²)',
			yAxis: 'Miete pro Monat (€)',
			chart:
				'Streudiagramm von Wohnfläche gegen Miete mit der Geraden zum gewählten Punkt und im Modus Algorithmus der aktuellen Geraden des Abstiegs.',
			legData: 'Wohnungen',
			legYours: 'deine Gerade',
			legModel: 'Algorithmus',
			legMin: 'tiefster Punkt',
			lr: 'Lernrate',
			loss: 'MSE pro Schritt',
			lossChart:
				'Liniendiagramm des mittleren quadratischen Fehlers nach jedem Schritt des Gradientenabstiegs.',
			stepAxis: 'Schritt',
			equation: 'Miete ≈ {b} + {m} · Fläche',
			rmse: 'Ein typischer Fehler (√MSE) liegt bei etwa {r} €.',
			restart: 'Neu von deinem Punkt starten',
			exScaled: 'Standardisierte Fläche',
			exRaw: 'Fläche in m² (roh)',
			scenarioScaled:
				'Der Gradientenabstieg skaliert die Fläche zuerst auf Mittelwert 0 und Standardabweichung 1 und geht dann seine Schritte. Der Pfad wird auf die Karte aus Steigung und Achsenabschnitt zurückgerechnet.',
			scenarioRaw:
				'Der Gradientenabstieg geht seine Schritte direkt in Steigung und Achsenabschnitt, mit der Fläche in m², wie sie ist. Gleiche Daten, gleiche Karte, gleicher Startpunkt.',
			lrRaw: 'Lernrate (× 10⁻⁵)',
			maxLr:
				'Größte Lernrate, die nicht explodiert: {m} × 10⁻⁵. Sie wird von der steilen Richtung der Steigung bestimmt; die flache Richtung des Achsenabschnitts würde etwa das {r}-Fache erlauben.',
			moved:
				'Nach {n} Schritten hat sich der Achsenabschnitt um {d} € bewegt (er müsste sich um {t} € bewegen).'
		}
	};

	const lang = $derived(currentLang());
	const L = $derived(text[lang]);
	const fill = (s: string, vars: Record<string, string | number>) =>
		s.replace(/\{(\w+)\}/g, (_, k) => String(vars[k]));

	const data = apartments();
	const xs = data.map((d) => d.size);
	const ys = data.map((d) => d.rent);
	const ols = fitOls(xs, ys);
	const bestMse = mse(ols, xs, ys);

	let mode = $state<'manual' | 'model'>('manual');
	let slope = $state(START.slope);
	let intercept = $state(START.intercept);
	let learningRate = $state(0.1);
	type Example = 'scaled' | 'raw';
	let example = $state<Example>('scaled');
	/** Raw learning rate in units of RAW_UNIT; the default is just below the stable limit. */
	const maxRaw = maxStableLearningRate(xs.map((x) => [x])) / RAW_UNIT;
	/** The two curvatures of the MSE: 2 and 2·mean(x²) on the diagonal; their ratio of extremes. */
	const curvatureRatio = (() => {
		const n = xs.length;
		const sx = xs.reduce((s, x) => s + x, 0) / n;
		const sxx = xs.reduce((s, x) => s + x * x, 0) / n;
		// eigenvalues of [[1, sx], [sx, sxx]]
		const tr = 1 + sxx;
		const det = sxx - sx * sx;
		const disc = Math.sqrt((tr * tr) / 4 - det);
		return (tr / 2 + disc) / (tr / 2 - disc);
	})();
	const RAW_DEFAULT = 13;
	let lrRaw = $state(RAW_DEFAULT);
	let path = $state<LineParams[]>([]);
	const stepper = new Stepper({ interval: 70 });

	const yours = $derived<LineParams>({ slope, intercept });
	const yourMse = $derived(mse(yours, xs, ys));
	const modelLine = $derived(path.length ? path[stepper.index] : null);
	const modelMse = $derived(modelLine ? mse(modelLine, xs, ys) : null);
	const losses = $derived(path.map((l) => mse(l, xs, ys)));
	const trail = $derived(
		path.slice(0, stepper.index + 1).map((l) => ({ a: l.slope, b: l.intercept }))
	);

	const clamp = (v: number, [lo, hi]: readonly [number, number]) => Math.min(hi, Math.max(lo, v));

	$effect(() => () => stepper.pause());

	function pick(p: { a: number; b: number }) {
		slope = Number(clamp(p.a, SLOPE_RANGE).toFixed(2));
		intercept = Number(clamp(p.b, INTERCEPT_RANGE).toFixed(0));
		// A new starting point makes the old descent obsolete.
		stepper.pause();
		path = [];
		stepper.load(0, { play: false });
	}

	function clearFit() {
		stepper.pause();
		path = [];
		stepper.load(0, { play: false });
	}
	function setExample(next: Example) {
		if (next === example) return;
		example = next;
		clearFit();
	}

	function runFit() {
		if (example === 'raw') {
			path = gradientDescentRaw(
				xs.map((x) => [x]),
				ys,
				{ weights: [yours.slope], intercept: yours.intercept },
				{ learningRate: lrRaw * RAW_UNIT, steps: STEPS_RAW }
			).map((m) => ({ slope: m.weights[0], intercept: m.intercept }));
			stepper.interval = 25;
		} else {
			path = gradientDescent(xs, ys, yours, { learningRate, steps: STEPS });
			stepper.interval = 70;
		}
		stepper.load(path.length);
	}

	function reset() {
		stepper.pause();
		slope = START.slope;
		intercept = START.intercept;
		path = [];
		stepper.load(0, { play: false });
		learningRate = 0.1;
		lrRaw = RAW_DEFAULT;
	}

	/** Clip y = intercept + slope·x over the x domain to the y domain. */
	function segment(l: LineParams): { x: number; y: number }[] {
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
	const chartHeight = $derived(Math.round(Math.min(Math.max(boxWidth * 0.8, 280), 400)));

	const exampleOptions = $derived([
		{ value: 'scaled' as const, label: L.exScaled },
		{ value: 'raw' as const, label: L.exRaw }
	]);
	const modeOptions = $derived([
		{ value: 'manual' as const, label: t(lang, 'fit.manual') },
		{ value: 'model' as const, label: t(lang, 'fit.model') }
	]);
	const legendItems = $derived([
		{ label: L.legData, color: 'var(--series-1)', kind: 'dot' as const },
		{ label: L.legYours, color: 'var(--series-3)', dashed: mode === 'model' },
		...(modelLine ? [{ label: L.legModel, color: 'var(--series-2)' }] : []),
		...(mode === 'model'
			? [{ label: L.legMin, color: 'var(--series-2)', kind: 'dot' as const }]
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
		<p class="note scenario">{example === 'raw' ? L.scenarioRaw : L.scenarioScaled}</p>
	</div>
	<div class="field">
		<span class="label">{t(lang, 'fit.mode')}</span>
		<SegmentedControl label={t(lang, 'fit.mode')} options={modeOptions} bind:value={mode} />
	</div>

	{#if mode === 'model'}
		<div class="controls">
			{#if example === 'raw'}
				<Slider
					label={L.lrRaw}
					bind:value={lrRaw}
					min={0.5}
					max={15}
					step={0.1}
					format={(v) => fmt(lang, v, 1)}
				/>
			{:else}
				<Slider
					label={L.lr}
					bind:value={learningRate}
					min={0.01}
					max={1.1}
					step={0.01}
					format={(v) => fmt(lang, v, 2)}
				/>
			{/if}
			<div class="buttons">
				<Button variant="primary" onclick={runFit}
					>{path.length ? L.restart : t(lang, 'fit.run')}</Button
				>
			</div>
		</div>
		<PlayControls {stepper} />
		{#if example === 'raw'}
			<p class="note">
				{fill(L.maxLr, {
					m: fmt(lang, maxRaw, 1),
					r: fmt(lang, Math.round(curvatureRatio / 100) * 100, 0)
				})}
			</p>
		{/if}
	{/if}
	<div class="buttons">
		<Button onclick={reset}>{t(lang, 'controls.reset')}</Button>
	</div>

	<div class="main">
		<div class="plot" bind:clientWidth={boxWidth}>
			<Chart
				label={L.map}
				height={chartHeight}
				margin={{ top: 12, right: 12, bottom: 44, left: 68 }}
			>
				{#snippet children({ innerWidth, innerHeight })}
					{@const x = scaleLinear().domain(SLOPE_RANGE).range([0, innerWidth])}
					{@const y = scaleLinear().domain(INTERCEPT_RANGE).range([innerHeight, 0])}
					<LossSurface
						loss={(a, b) => mse({ slope: a, intercept: b }, xs, ys)}
						xScale={x}
						yScale={y}
						{innerWidth}
						{innerHeight}
						path={mode === 'model' ? trail : []}
						current={{ a: slope, b: intercept }}
						onpick={pick}
						describe={(p) => fill(L.pick, { a: fmt(lang, p.a, 1), b: fmt(lang, p.b, 0) })}
					/>
					<AxisX scale={x} {innerHeight} label={L.mapAxisX} ticks={6} />
					<AxisY scale={y} {innerWidth} label={L.mapAxisY} grid={false} format={fmtNum} />
					{#if mode === 'model'}
						<circle
							class="min"
							cx={x(ols.slope)}
							cy={y(ols.intercept)}
							r="6"
							pointer-events="none"
						/>
					{/if}
				{/snippet}
			</Chart>
			<p class="hint">{mode === 'manual' ? L.hint : L.hintAlgo}</p>
		</div>

		<div class="plot">
			<Chart
				label={L.chart}
				height={chartHeight}
				margin={{ top: 12, right: 12, bottom: 44, left: 68 }}
			>
				{#snippet children({ innerWidth, innerHeight })}
					{@const x = scaleLinear().domain(SIZE_DOMAIN).range([0, innerWidth])}
					{@const y = scaleLinear().domain(RENT_DOMAIN).range([innerHeight, 0])}
					<AxisY scale={y} {innerWidth} label={L.yAxis} grid format={fmtNum} />
					<AxisX scale={x} {innerHeight} label={L.xAxis} ticks={6} format={fmtNum} />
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
						<circle class="pt" cx={x(d.size)} cy={y(d.rent)} r="4.5" />
					{/each}
				{/snippet}
			</Chart>
			<Legend items={legendItems} />
		</div>
	</div>

	<div class="readout">
		<div class="score">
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
			<p class="note">
				{fill(L.rmse, {
					r: fmtMse(Math.sqrt(mode === 'model' && modelMse !== null ? modelMse : yourMse))
				})}
			</p>
		</div>
		{#if mode === 'model' && path.length}
			<div>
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
				{#if example === 'raw' && modelLine}
					<p class="note">
						{fill(L.moved, {
							n: stepper.index,
							d: fmt(lang, Math.abs(modelLine.intercept - yours.intercept), 0),
							t: fmt(lang, Math.abs(ols.intercept - yours.intercept), 0)
						})}
					</p>
				{/if}
			</div>
		{/if}
	</div>
</div>

<PythonPanel
	code={python({
		sizes: xs,
		rents: ys,
		slope,
		intercept,
		learningRate: example === 'raw' ? lrRaw * RAW_UNIT : learningRate,
		raw: example === 'raw'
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
		grid-template-columns: repeat(2, minmax(0, 1fr));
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
	.min {
		fill: var(--series-2);
		stroke: var(--surface);
		stroke-width: 2;
	}
	.readout {
		background: var(--surface-2);
		border-radius: 8px;
		padding: 0.8rem 1rem;
		display: grid;
		grid-template-columns: repeat(auto-fit, minmax(240px, 1fr));
		gap: 0.75rem 1.5rem;
		align-items: start;
	}
	.score {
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

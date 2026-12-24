<script lang="ts">
	import { scaleLinear } from 'd3';
	import { currentLang, fmt, t } from '#lib/i18n/index.ts';
	import {
		etsForecast,
		etsHeuristicInit,
		etsHeuristicInitSm,
		etsRun,
		fitEts,
		type EtsInit,
		type EtsParams
	} from '#lib/ml/ets.ts';
	import { mae } from '#lib/ml/timeseries.ts';
	import { BIKE_TEST_MONTHS, bikeRentals, bikeRentalsGrowing } from '#lib/data/series.ts';
	import Chart from '#lib/viz/Chart.svelte';
	import AxisX from '#lib/viz/AxisX.svelte';
	import AxisY from '#lib/viz/AxisY.svelte';
	import Line from '#lib/viz/Line.svelte';
	import Legend from '#lib/viz/Legend.svelte';
	import Slider from '#lib/ui/Slider.svelte';
	import Button from '#lib/ui/Button.svelte';
	import SegmentedControl from '#lib/ui/SegmentedControl.svelte';
	import Scoreboard from '#lib/ui/Scoreboard.svelte';
	import PlayControls from '#lib/ui/PlayControls.svelte';
	import { Stepper } from '#lib/ui/stepper.svelte.ts';
	import PythonPanel from '#lib/python/PythonPanel.svelte';
	import { python } from './python.ts';

	type Model = 'ses' | 'holt' | 'hw' | 'hwm';
	const MODELS: Record<Model, { trend: boolean; seasonal: boolean; mul?: boolean }> = {
		ses: { trend: false, seasonal: false },
		holt: { trend: true, seasonal: false },
		hw: { trend: true, seasonal: true },
		hwm: { trend: true, seasonal: true, mul: true }
	};
	const PERIOD = 12;
	const SWEEP_STEPS = 50;
	const WEIGHTS_SHOWN = 12;
	const JULY = 6;

	type Example = 'steady' | 'growing';
	interface World {
		y: number[];
		models: Model[];
		yDomain: readonly [number, number];
		/** Start states for a model: simple ones from the first years, or statsmodels' heuristic. */
		init: (train: number[], model: Model) => EtsInit;
	}
	const worlds: Record<Example, World> = {
		steady: {
			y: bikeRentals.map((d) => d.y),
			models: ['ses', 'holt', 'hw'],
			yDomain: [0, 100],
			init: (train, m) =>
				etsHeuristicInit(train, {
					trend: MODELS[m].trend,
					period: MODELS[m].seasonal ? PERIOD : 0
				})
		},
		growing: {
			y: bikeRentalsGrowing.map((d) => d.y),
			models: ['hw', 'hwm'],
			yDomain: [0, 110],
			init: (train, m) =>
				etsHeuristicInitSm(train, {
					trend: true,
					period: PERIOD,
					seasonType: MODELS[m].mul ? 'mul' : 'add'
				})
		}
	};

	const text = {
		en: {
			model: 'Model',
			ses: 'SES',
			holt: 'Holt',
			hw: 'Holt-Winters',
			hwAdd: 'Holt-Winters +',
			hwMul: 'Holt-Winters ×',
			exSteady: 'Steady growth',
			exGrowing: 'Growing season',
			scenarioSteady:
				'A city scheme that grows steadily: the summer swing stays the same size every year.',
			scenarioGrowing:
				'A scheme that expands into new districts: rentals grow about fivefold, and the summer swing grows with them.',
			julyAdd:
				'July in the season at the end of 2023: {a} thousand (yours), {b} thousand (fitted).',
			julyMul: 'July in the season at the end of 2023: {a} (yours), {b} (fitted).',
			alpha: 'α (level)',
			beta: 'β (trend)',
			gamma: 'γ (season)',
			chart:
				'Line chart of monthly bike rentals from 2017 to 2024 with the one-step-ahead fitted line and the 12-month forecast for 2024, which is the test window.',
			xAxis: 'Month (ticks mark January)',
			yAxis: 'Rentals (thousands)',
			legTrain: 'training data',
			legTest: '2024 (test)',
			legYours: 'your fit and forecast',
			legModel: 'algorithm',
			test: 'test',
			weights: 'Weight of each past month in the level, α(1−α)^k',
			weightsChart:
				'Bar chart of the weights the smoothed level gives to the last twelve months, newest on the left.',
			ago: 'months ago',
			sseChart: 'Line chart of the training error SSE for every value of α between 0 and 1.',
			sseNote: 'SSE over α, with β and γ at their fitted values',
			metric: 'SSE (training, lower is better)',
			maeNote: 'Test MAE for 2024: {a} thousand (yours), {b} thousand (fitted).',
			maeNoteStep: 'Test MAE for 2024: {a} thousand (this step), {b} thousand (fitted).',
			fitted: 'Fitted weights: {p}',
			stepAlpha: 'Sweep: α = {a}',
			restart: 'Sweep again',
			hint: 'Move the sliders; the line shows what the model predicts one month ahead.'
		},
		de: {
			model: 'Modell',
			ses: 'SES',
			holt: 'Holt',
			hw: 'Holt-Winters',
			hwAdd: 'Holt-Winters +',
			hwMul: 'Holt-Winters ×',
			exSteady: 'Stetiges Wachstum',
			exGrowing: 'Wachsendes Muster',
			scenarioSteady:
				'Ein städtisches Verleihsystem, das stetig wächst: Der Sommerausschlag ist jedes Jahr gleich groß.',
			scenarioGrowing:
				'Ein System, das in neue Stadtteile expandiert: Die Ausleihen wachsen etwa auf das Fünffache, und der Sommerausschlag wächst mit.',
			julyAdd:
				'Juli im Jahresmuster am Ende von 2023: {a} Tausend (deins), {b} Tausend (angepasst).',
			julyMul: 'Juli im Jahresmuster am Ende von 2023: {a} (deins), {b} (angepasst).',
			alpha: 'α (Niveau)',
			beta: 'β (Trend)',
			gamma: 'γ (Saison)',
			chart:
				'Liniendiagramm der monatlichen Fahrradausleihen von 2017 bis 2024 mit der Ein-Schritt-Anpassung und der 12-Monats-Prognose für 2024, das Testfenster ist.',
			xAxis: 'Monat (Markierungen = Januar)',
			yAxis: 'Ausleihen (Tausend)',
			legTrain: 'Trainingsdaten',
			legTest: '2024 (Test)',
			legYours: 'deine Anpassung und Prognose',
			legModel: 'Algorithmus',
			test: 'Test',
			weights: 'Gewicht jedes früheren Monats im Niveau, α(1−α)^k',
			weightsChart:
				'Balkendiagramm der Gewichte, die das geglättete Niveau den letzten zwölf Monaten gibt, der neueste links.',
			ago: 'Monate zurück',
			sseChart: 'Liniendiagramm des Trainingsfehlers SSE für jeden Wert von α zwischen 0 und 1.',
			sseNote: 'SSE über α, mit β und γ bei ihren angepassten Werten',
			metric: 'SSE (Training, kleiner ist besser)',
			maeNote: 'Test-MAE für 2024: {a} Tausend (deins), {b} Tausend (angepasst).',
			maeNoteStep: 'Test-MAE für 2024: {a} Tausend (dieser Schritt), {b} Tausend (angepasst).',
			fitted: 'Angepasste Gewichte: {p}',
			stepAlpha: 'Durchlauf: α = {a}',
			restart: 'Noch einmal durchlaufen',
			hint: 'Beweg die Regler; die Linie zeigt, was das Modell einen Monat im Voraus vorhersagt.'
		}
	};

	const lang = $derived(currentLang());
	const L = $derived(text[lang]);
	const fill = (s: string, vars: Record<string, string | number>) =>
		s.replace(/\{(\w+)\}/g, (_, k) => String(vars[k]));

	let example = $state<Example>('steady');
	const W = $derived(worlds[example]);
	const y = $derived(W.y);
	const train = $derived(y.slice(0, y.length - BIKE_TEST_MONTHS));
	const test = $derived(y.slice(y.length - BIKE_TEST_MONTHS));
	const nTrain = $derived(train.length);

	let model = $state<Model>('ses');
	let mode = $state<'manual' | 'model'>('manual');
	let alpha = $state(0.3);
	let beta = $state(0.1);
	let gamma = $state(0.1);
	/** The model for which the sweep was started; the sweep is only shown while it matches. */
	let playedModel = $state<Model | null>(null);
	const played = $derived(playedModel === model);
	const stepper = new Stepper({ interval: 90 });

	const spec = $derived(MODELS[model]);
	const init = $derived(W.init(train, model));

	function evaluate(p: EtsParams) {
		const run = etsRun(train, p, init);
		const forecast = etsForecast(run, BIKE_TEST_MONTHS);
		return { p, run, forecast, mae: mae(test, forecast) };
	}
	type Result = ReturnType<typeof evaluate>;

	const yours = $derived(
		evaluate({
			alpha,
			beta: spec.trend ? beta : undefined,
			gamma: spec.seasonal ? gamma : undefined
		})
	);
	const best = $derived.by(() => {
		const f = fitEts(train, init, spec);
		return evaluate({ alpha: f.alpha, beta: f.beta, gamma: f.gamma });
	});
	/** α from 0 to 1 with β and γ held at their fitted values; the last stepper state is the optimum. */
	const sweep = $derived(
		Array.from({ length: SWEEP_STEPS + 1 }, (_, i) =>
			evaluate({ ...best.p, alpha: i / SWEEP_STEPS })
		)
	);
	const sseCurve = $derived(sweep.map((s, i) => ({ x: i / SWEEP_STEPS, y: s.run.sse })));
	const sweepActive = $derived(mode === 'model' && played && stepper.index <= SWEEP_STEPS);
	const current = $derived<Result>(
		mode === 'manual' ? yours : sweepActive ? sweep[stepper.index] : best
	);

	$effect(() => {
		void model;
		void example;
		stepper.pause();
	});
	$effect(() => () => stepper.pause());

	function runSweep() {
		playedModel = model;
		stepper.load(SWEEP_STEPS + 2);
	}
	function reset() {
		stepper.pause();
		playedModel = null;
		stepper.load(0, { play: false });
		alpha = 0.3;
		beta = 0.1;
		gamma = 0.1;
	}
	function setExample(next: Example) {
		if (next === example) return;
		example = next;
		model = worlds[next].models[0];
		reset();
	}

	let boxWidth = $state(0);
	const chartHeight = $derived(Math.round(Math.min(Math.max(boxWidth * 0.6, 260), 380)));

	const modeOptions = $derived([
		{ value: 'manual' as const, label: t(lang, 'fit.manual') },
		{ value: 'model' as const, label: t(lang, 'fit.model') }
	]);
	const modelLabels = $derived<Record<Model, string>>(
		example === 'steady'
			? { ses: L.ses, holt: L.holt, hw: L.hw, hwm: L.hwMul }
			: { ses: L.ses, holt: L.holt, hw: L.hwAdd, hwm: L.hwMul }
	);
	const modelOptions = $derived(W.models.map((m) => ({ value: m, label: modelLabels[m] })));
	const exampleOptions = $derived([
		{ value: 'steady' as const, label: L.exSteady },
		{ value: 'growing' as const, label: L.exGrowing }
	]);
	const algo = $derived(mode === 'model');
	const legendItems = $derived([
		{ label: L.legTrain, color: 'var(--series-1)', kind: 'dot' as const },
		{ label: L.legTest, color: 'var(--series-1)', kind: 'dot' as const },
		{ label: L.legYours, color: 'var(--series-3)', dashed: algo },
		...(algo ? [{ label: L.legModel, color: 'var(--series-2)' }] : [])
	]);

	const xDomain = $derived([0, y.length - 1] as const);
	const januaries = $derived(Array.from({ length: y.length / 12 }, (_, i) => i * 12));
	const fmtSse = (v: number) => fmt(lang, v, 0);
	const fmtP = (v: number) => fmt(lang, v, 2);
	const fitPoints = (r: Result) => r.run.fitted.map((v, i) => ({ x: i, y: v }));
	const fcPoints = (r: Result) => r.forecast.map((v, i) => ({ x: nTrain + i, y: v }));
	const weights = $derived(
		Array.from({ length: WEIGHTS_SHOWN }, (_, k) => ({
			k,
			w: current.p.alpha * (1 - current.p.alpha) ** k
		}))
	);
	const paramText = $derived(
		[
			`α = ${fmtP(best.p.alpha)}`,
			...(spec.trend ? [`β = ${fmtP(best.p.beta ?? 0)}`] : []),
			...(spec.seasonal ? [`γ = ${fmtP(best.p.gamma ?? 0)}`] : [])
		].join(', ')
	);
	const shownMae = $derived(sweepActive ? current.mae : yours.mae);
	/** July's seasonal state after the last training month (the one the forecast repeats). */
	const julyOf = (r: Result) => r.run.last.seasonal[(JULY - (nTrain % PERIOD) + PERIOD) % PERIOD];
	const fmtJuly = (v: number) => {
		const d = spec.mul ? (v - 1) * 100 : v;
		return `${d >= 0 ? '+' : '−'}${fmt(lang, Math.abs(d), spec.mul ? 0 : 1)}${spec.mul ? ' %' : ''}`;
	};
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
		<p class="note scenario">{example === 'growing' ? L.scenarioGrowing : L.scenarioSteady}</p>
	</div>
	<div class="top">
		<div class="field">
			<span class="label">{L.model}</span>
			<SegmentedControl label={L.model} options={modelOptions} bind:value={model} />
		</div>
		<div class="field">
			<span class="label">{t(lang, 'fit.mode')}</span>
			<SegmentedControl label={t(lang, 'fit.mode')} options={modeOptions} bind:value={mode} />
		</div>
	</div>

	{#if mode === 'manual'}
		<div class="controls">
			<Slider
				label={L.alpha}
				bind:value={alpha}
				min={0}
				max={1}
				step={0.01}
				format={(v) => fmt(lang, v, 2)}
			/>
			{#if spec.trend}
				<Slider
					label={L.beta}
					bind:value={beta}
					min={0}
					max={1}
					step={0.01}
					format={(v) => fmt(lang, v, 2)}
				/>
			{/if}
			{#if spec.seasonal}
				<Slider
					label={L.gamma}
					bind:value={gamma}
					min={0}
					max={1}
					step={0.01}
					format={(v) => fmt(lang, v, 2)}
				/>
			{/if}
		</div>
	{/if}
	<div class="buttons">
		{#if mode === 'model'}
			<Button variant="primary" onclick={runSweep}>{played ? L.restart : t(lang, 'fit.run')}</Button
			>
		{/if}
		<Button onclick={reset}>{t(lang, 'controls.reset')}</Button>
	</div>
	{#if mode === 'model'}<PlayControls {stepper} />{/if}

	<div class="main">
		<div class="plot" bind:clientWidth={boxWidth}>
			<Chart label={L.chart} height={chartHeight}>
				{#snippet children({ innerWidth, innerHeight })}
					{@const x = scaleLinear().domain(xDomain).range([0, innerWidth])}
					{@const sy = scaleLinear().domain(W.yDomain).range([innerHeight, 0])}
					<rect
						class="testwin"
						x={x(nTrain - 0.5)}
						y="0"
						width={Math.max(0, x(y.length - 0.5) - x(nTrain - 0.5))}
						height={innerHeight}
					/>
					<text class="testlabel" x={x(nTrain - 0.5) + 4} y="12">{L.test}</text>
					<AxisY scale={sy} {innerWidth} label={L.yAxis} grid />
					<AxisX
						scale={x}
						{innerHeight}
						tickValues={januaries}
						format={(v) => String(2017 + v / 12)}
						label={L.xAxis}
					/>
					<Line
						points={fitPoints(yours)}
						xScale={x}
						yScale={sy}
						color="var(--series-3)"
						dashed={algo}
						width={2}
					/>
					<Line
						points={fcPoints(yours)}
						xScale={x}
						yScale={sy}
						color="var(--series-3)"
						dashed
						width={2.5}
					/>
					{#if algo}
						<Line
							points={fitPoints(current)}
							xScale={x}
							yScale={sy}
							color="var(--series-2)"
							width={2}
						/>
						<Line
							points={fcPoints(current)}
							xScale={x}
							yScale={sy}
							color="var(--series-2)"
							dashed
							width={2.5}
						/>
					{/if}
					{#each y as v, i (i)}
						<circle class="pt" class:test={i >= nTrain} cx={x(i)} cy={sy(v)} r="3" />
					{/each}
				{/snippet}
			</Chart>
			{#if mode === 'manual'}<p class="hint">{L.hint}</p>{/if}
			<Legend items={legendItems} />
		</div>

		<div class="readout">
			<Scoreboard
				metric={L.metric}
				yoursLabel={sweepActive ? t(lang, 'fit.current') : undefined}
				yoursColor={sweepActive ? 'var(--series-2)' : undefined}
				yours={sweepActive ? current.run.sse : yours.run.sse}
				best={best.run.sse}
				format={fmtSse}
			/>
			<p class="note tabular">
				{fill(sweepActive ? L.maeNoteStep : L.maeNote, {
					a: fmt(lang, shownMae, 1),
					b: fmt(lang, best.mae, 1)
				})}
			</p>
			<p class="eq tabular">{fill(L.fitted, { p: paramText })}</p>
			{#if example === 'growing'}
				<p class="note tabular">
					{fill(spec.mul ? L.julyMul : L.julyAdd, {
						a: fmtJuly(julyOf(yours)),
						b: fmtJuly(julyOf(best))
					})}
				</p>
			{/if}
			{#if sweepActive}
				<p class="note tabular">{fill(L.stepAlpha, { a: fmtP(current.p.alpha) })}</p>
			{/if}

			{#if algo}
				<Chart label={L.sseChart} height={160} margin={{ top: 8, right: 12, bottom: 34, left: 52 }}>
					{#snippet children({ innerWidth, innerHeight })}
						{@const sx = scaleLinear().domain([0, 1]).range([0, innerWidth])}
						{@const top = Math.min(Math.max(...sseCurve.map((p) => p.y)), best.run.sse * 6)}
						{@const sy = scaleLinear().domain([0, top]).range([innerHeight, 0]).clamp(true)}
						<AxisY scale={sy} {innerWidth} ticks={3} format={fmtSse} />
						<AxisX scale={sx} {innerHeight} ticks={5} label="α" format={(v) => fmt(lang, v, 1)} />
						<Line points={sseCurve} xScale={sx} yScale={sy} color="var(--axis)" width={2} />
						{#if played}
							<Line
								points={sseCurve.slice(0, Math.min(stepper.index, SWEEP_STEPS) + 1)}
								xScale={sx}
								yScale={sy}
								color="var(--series-2)"
								width={2.5}
							/>
							<circle
								class="mark"
								class:final={!sweepActive}
								cx={sx(current.p.alpha)}
								cy={sy(current.run.sse)}
								r={sweepActive ? 4.5 : 6}
							/>
						{/if}
					{/snippet}
				</Chart>
				<p class="note">{L.sseNote}</p>
			{/if}

			<Chart
				label={L.weightsChart}
				height={130}
				margin={{ top: 8, right: 12, bottom: 34, left: 52 }}
			>
				{#snippet children({ innerWidth, innerHeight })}
					{@const wx = scaleLinear()
						.domain([-0.5, WEIGHTS_SHOWN - 0.5])
						.range([0, innerWidth])}
					{@const wy = scaleLinear().domain([0, 1]).range([innerHeight, 0])}
					{@const bw = (innerWidth / WEIGHTS_SHOWN) * 0.78}
					<AxisY scale={wy} {innerWidth} ticks={2} format={(v) => fmt(lang, v, 1)} />
					<AxisX scale={wx} {innerHeight} tickValues={[0, 3, 6, 9, 11]} label={L.ago} />
					{#each weights as d (d.k)}
						<rect
							class="bar"
							class:algo
							x={wx(d.k) - bw / 2}
							y={wy(d.w)}
							width={bw}
							height={innerHeight - wy(d.w)}
						/>
					{/each}
				{/snippet}
			</Chart>
			<p class="note">{L.weights}</p>
		</div>
	</div>
</div>

<PythonPanel
	code={python({
		y,
		test: BIKE_TEST_MONTHS,
		example,
		model,
		alpha,
		beta,
		gamma,
		init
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
		gap: 0.75rem 1.5rem;
		align-items: end;
	}
	.scenario {
		flex: 1 1 240px;
	}
	.controls {
		display: grid;
		grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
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
	.pt.test {
		fill: var(--surface);
		stroke: var(--series-1);
		stroke-width: 1.5;
	}
	.testwin {
		fill: var(--surface-2);
	}
	.testlabel {
		fill: var(--ink-2);
		font-size: 12px;
	}
	.bar {
		fill: var(--series-3);
	}
	.bar.algo {
		fill: var(--series-2);
	}
	.mark {
		fill: var(--series-2);
		stroke: var(--surface);
		stroke-width: 1.5;
	}
	.mark.final {
		stroke: var(--ink);
		stroke-width: 2;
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

<script lang="ts">
	import { scaleLinear } from 'd3';
	import { currentLang, fmt, t } from '#lib/i18n/index.ts';
	import {
		centreSoftmax,
		fitSoftmax,
		gradientDescentSoftmax,
		logLossSoftmax,
		predictLabelSoftmax,
		predictProbaSoftmax,
		softmaxFromCentres,
		type SoftmaxModel
	} from '#lib/ml/softmax.ts';
	import { accuracy, pointsToXY } from '#lib/ml/metrics.ts';
	import { leaves3, LENGTH_DOMAIN, WIDTH_DOMAIN } from '#lib/data/classes.ts';
	import Chart from '#lib/viz/Chart.svelte';
	import AxisX from '#lib/viz/AxisX.svelte';
	import AxisY from '#lib/viz/AxisY.svelte';
	import Line from '#lib/viz/Line.svelte';
	import DecisionRegion from '#lib/viz/DecisionRegion.svelte';
	import DraggablePoints, { type Point } from '#lib/viz/DraggablePoints.svelte';
	import Legend from '#lib/viz/Legend.svelte';
	import Slider from '#lib/ui/Slider.svelte';
	import Button from '#lib/ui/Button.svelte';
	import SegmentedControl from '#lib/ui/SegmentedControl.svelte';
	import Scoreboard from '#lib/ui/Scoreboard.svelte';
	import PlayControls from '#lib/ui/PlayControls.svelte';
	import { Stepper } from '#lib/ui/stepper.svelte.ts';
	import { pythonThree } from './python.ts';

	let { code = $bindable('') }: { code?: string } = $props();

	const START_CENTRES: Point[] = [
		{ x: 2.5, y: 5 },
		{ x: 7.5, y: 2 },
		{ x: 6, y: 6.5 }
	];
	const START_STEEPNESS = 1;
	const STEPS = 150;
	const CLASS_COLORS = ['var(--series-1)', 'var(--series-2)', 'var(--series-3)'];

	const text = {
		en: {
			steep: 'Steepness',
			hint: 'Drag the three centres. Every point belongs to the class of its nearest centre; the boundaries lie halfway between two centres.',
			xAxis: 'Leaf length (cm)',
			yAxis: 'Leaf width (cm)',
			chart:
				'Scatter plot of leaf length against leaf width for three plant varieties, shaded by the most probable variety, with the decision boundaries between them.',
			centre: 'Centre of variety {c} at length {x} cm, width {y} cm',
			classes: ['A', 'B', 'C'],
			variety: 'variety {c}',
			legWrong: 'wrong region',
			legBoundary: 'boundary',
			lr: 'Learning rate',
			restart: 'Start again from your model',
			logLoss: 'Mean log loss',
			acc: 'Accuracy',
			lossChart: 'Line chart of the mean log loss after each gradient-descent step.',
			loss: 'Log loss per step',
			stepAxis: 'step',
			scoresTitle: 'One score per variety',
			scoresTable:
				'Intercept and weights of the three scores; softmax turns the scores into probabilities.',
			cls: 'variety',
			b: 'b',
			w1: 'w · length',
			w2: 'w · width',
			centred:
				'Shown centred: adding the same number to all three scores changes no probability, so the columns sum to 0.',
			wrong: '{n} of {total} leaves lie in the wrong region.',
			shading: 'The shading shows the most probable variety, stronger where the model is surer.'
		},
		de: {
			steep: 'Steilheit',
			hint: 'Zieh die drei Zentren. Jeder Punkt gehört zur Sorte des nächsten Zentrums; die Grenzen liegen jeweils in der Mitte zwischen zwei Zentren.',
			xAxis: 'Blattlänge (cm)',
			yAxis: 'Blattbreite (cm)',
			chart:
				'Streudiagramm von Blattlänge gegen Blattbreite für drei Pflanzensorten, eingefärbt nach der wahrscheinlichsten Sorte, mit den Entscheidungsgrenzen zwischen ihnen.',
			centre: 'Zentrum von Sorte {c} bei Länge {x} cm, Breite {y} cm',
			classes: ['A', 'B', 'C'],
			variety: 'Sorte {c}',
			legWrong: 'im falschen Bereich',
			legBoundary: 'Grenze',
			lr: 'Lernrate',
			restart: 'Neu von deinem Modell starten',
			logLoss: 'Mittlerer Log-Loss',
			acc: 'Genauigkeit',
			lossChart: 'Liniendiagramm des mittleren Log-Loss nach jedem Schritt des Gradientenabstiegs.',
			loss: 'Log-Loss pro Schritt',
			stepAxis: 'Schritt',
			scoresTitle: 'Ein Score pro Sorte',
			scoresTable:
				'Achsenabschnitt und Gewichte der drei Scores; Softmax macht aus den Scores Wahrscheinlichkeiten.',
			cls: 'Sorte',
			b: 'b',
			w1: 'w · Länge',
			w2: 'w · Breite',
			centred:
				'Zentriert gezeigt: Dieselbe Zahl zu allen drei Scores zu addieren ändert keine Wahrscheinlichkeit, deshalb summiert sich jede Spalte zu 0.',
			wrong: '{n} von {total} Blättern liegen im falschen Bereich.',
			shading:
				'Die Färbung zeigt die wahrscheinlichste Sorte, kräftiger, wo das Modell sicherer ist.'
		}
	};

	const lang = $derived(currentLang());
	const L = $derived(text[lang]);
	const fill = (s: string, vars: Record<string, string | number>) =>
		s.replace(/\{(\w+)\}/g, (_, k) => String(vars[k]));

	const data = leaves3();
	const { X, y } = pointsToXY(data);
	const best = fitSoftmax(X, y);
	const bestLoss = logLossSoftmax(best, X, y);
	const accOf = (m: SoftmaxModel) =>
		accuracy(
			y,
			X.map((r) => predictLabelSoftmax(m, r))
		);
	const bestAcc = accOf(best);

	let mode = $state<'manual' | 'model'>('manual');
	let centres = $state<Point[]>(START_CENTRES.map((p) => ({ ...p })));
	let steepness = $state(START_STEEPNESS);
	let learningRate = $state(1);
	let path = $state<SoftmaxModel[]>([]);
	const stepper = new Stepper({ interval: 40 });

	const yours = $derived(
		softmaxFromCentres(
			centres.map((c) => [c.x, c.y]),
			steepness
		)
	);
	const modelNow = $derived(path.length ? path[stepper.index] : null);
	const losses = $derived(path.map((m) => logLossSoftmax(m, X, y)));
	const showingModel = $derived(mode === 'model' && modelNow !== null);
	const shown = $derived(showingModel && modelNow ? modelNow : yours);
	const shownLoss = $derived(logLossSoftmax(shown, X, y));
	const shownAcc = $derived(accOf(shown));
	const shownCentred = $derived(centreSoftmax(shown));
	const wrongCount = $derived(X.filter((r, i) => predictLabelSoftmax(shown, r) !== y[i]).length);

	function setCentre(k: number, p: Point) {
		centres = centres.map((c, j) => (j === k ? p : c));
	}

	$effect(() => {
		code = pythonThree({ leaves: data, model: yours });
	});
	$effect(() => () => stepper.pause());

	function runFit() {
		path = gradientDescentSoftmax(X, y, yours, { learningRate, steps: STEPS });
		stepper.load(path.length);
	}

	function reset() {
		stepper.pause();
		centres = START_CENTRES.map((p) => ({ ...p }));
		steepness = START_STEEPNESS;
		path = [];
		stepper.load(0, { play: false });
		learningRate = 1;
	}

	let boxWidth = $state(0);
	const chartHeight = $derived(Math.round(Math.min(Math.max(boxWidth * 0.75, 300), 440)));

	const modeOptions = $derived([
		{ value: 'manual' as const, label: t(lang, 'fit.manual') },
		{ value: 'model' as const, label: t(lang, 'fit.model') }
	]);
	const legendItems = $derived([
		...L.classes.map((c, k) => ({
			label: fill(L.variety, { c }),
			color: CLASS_COLORS[k],
			kind: 'dot' as const
		})),
		{ label: L.legWrong, color: 'var(--ink)', kind: 'ring' as const },
		{ label: L.legBoundary, color: 'var(--ink)' }
	]);
	const fmtLoss = (v: number) => fmt(lang, v, 3);
	const fmtAcc = (v: number) => `${fmt(lang, v * 100, 0)} %`;
	const fmtCoef = (v: number) => (v < 0 ? '−' : '') + fmt(lang, Math.abs(v), 2);
</script>

<div class="field">
	<span class="label">{t(lang, 'fit.mode')}</span>
	<SegmentedControl label={t(lang, 'fit.mode')} options={modeOptions} bind:value={mode} />
</div>

{#if mode === 'manual'}
	<div class="controls">
		<Slider
			label={L.steep}
			bind:value={steepness}
			min={0.1}
			max={4}
			step={0.1}
			format={(v) => fmt(lang, v, 1)}
		/>
	</div>
{:else}
	<div class="controls">
		<Slider
			label={L.lr}
			bind:value={learningRate}
			min={0.1}
			max={3}
			step={0.1}
			format={(v) => fmt(lang, v, 1)}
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
				{@const x = scaleLinear().domain(LENGTH_DOMAIN).range([0, innerWidth])}
				{@const yS = scaleLinear().domain(WIDTH_DOMAIN).range([innerHeight, 0])}
				<DecisionRegion
					probabilities={(px, py) => predictProbaSoftmax(shown, [px, py])}
					xScale={x}
					yScale={yS}
					{innerWidth}
					{innerHeight}
					cells={90}
					maxOpacity={0.3}
				/>
				<AxisY scale={yS} {innerWidth} label={L.yAxis} grid ticks={5} />
				<AxisX scale={x} {innerHeight} label={L.xAxis} ticks={6} />
				{#each data as d, i (i)}
					{#if predictLabelSoftmax(shown, [d.x1, d.x2]) !== d.label}
						<circle class="wrong" cx={x(d.x1)} cy={yS(d.x2)} r="8.5" />
					{/if}
					<circle class="pt" cx={x(d.x1)} cy={yS(d.x2)} r="4.5" fill={CLASS_COLORS[d.label]} />
				{/each}
				{#if mode === 'manual'}
					{#each centres as c, k (k)}
						<g class="centre-label" aria-hidden="true">
							<text x={x(c.x) + 12} y={yS(c.y) - 10}>{L.classes[k]}</text>
						</g>
						<DraggablePoints
							bind:points={() => [c], (p) => setCentre(k, p[0])}
							xScale={x}
							yScale={yS}
							{innerWidth}
							{innerHeight}
							stepX={0.05}
							stepY={0.05}
							radius={9}
							color={CLASS_COLORS[k]}
							describe={(p) =>
								fill(L.centre, { c: L.classes[k], x: fmt(lang, p.x, 1), y: fmt(lang, p.y, 1) })}
						/>
					{/each}
				{/if}
			{/snippet}
		</Chart>
		{#if mode === 'manual'}<p class="hint">{L.hint}</p>{/if}
		<Legend items={legendItems} />
	</div>

	<div class="readout">
		<Scoreboard
			metric={L.logLoss}
			yoursLabel={showingModel ? t(lang, 'fit.current') : undefined}
			yoursColor={showingModel ? 'var(--series-2)' : undefined}
			yours={shownLoss}
			best={bestLoss}
			format={fmtLoss}
		/>
		<Scoreboard
			metric={L.acc}
			yoursLabel={showingModel ? t(lang, 'fit.current') : undefined}
			yoursColor={showingModel ? 'var(--series-2)' : undefined}
			yours={shownAcc}
			best={bestAcc}
			format={fmtAcc}
			higherIsBetter
		/>
		<p class="note">{fill(L.wrong, { n: wrongCount, total: data.length })}</p>
		<p class="note">{L.scoresTitle}</p>
		<table class="scores tabular">
			<caption class="visually-hidden">{L.scoresTable}</caption>
			<thead>
				<tr
					><th scope="col">{L.cls}</th><th scope="col">{L.b}</th><th scope="col">{L.w1}</th><th
						scope="col">{L.w2}</th
					></tr
				>
			</thead>
			<tbody>
				{#each L.classes as c, k (k)}
					<tr>
						<th scope="row">{c}</th>
						<td>{fmtCoef(shownCentred.intercepts[k])}</td>
						<td>{fmtCoef(shownCentred.weights[k][0])}</td>
						<td>{fmtCoef(shownCentred.weights[k][1])}</td>
					</tr>
				{/each}
			</tbody>
		</table>
		<p class="note">{L.centred}</p>
		<p class="note">{L.shading}</p>
		{#if mode === 'model' && path.length}
			<Chart label={L.lossChart} height={150} margin={{ top: 8, right: 8, bottom: 30, left: 52 }}>
				{#snippet children({ innerWidth, innerHeight })}
					{@const top = Math.min(Math.max(...losses), bestLoss * 4)}
					{@const sx = scaleLinear()
						.domain([0, path.length - 1])
						.range([0, innerWidth])}
					{@const sy = scaleLinear()
						.domain([bestLoss * 0.9, top])
						.range([innerHeight, 0])
						.clamp(true)}
					<AxisY scale={sy} {innerWidth} ticks={3} format={fmtLoss} />
					<AxisX scale={sx} {innerHeight} ticks={4} label={L.stepAxis} />
					<Line
						points={losses.slice(0, stepper.index + 1).map((v, i) => ({ x: i, y: v }))}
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

<style>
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
		stroke: var(--surface);
		stroke-width: 1;
	}
	.wrong {
		fill: none;
		stroke: var(--ink);
		stroke-width: 1.5;
	}
	.centre-label text {
		fill: var(--ink);
		font-size: 13px;
		font-weight: 700;
		pointer-events: none;
	}
	.readout {
		background: var(--surface-2);
		border-radius: 8px;
		padding: 0.8rem 1rem;
		display: grid;
		gap: 0.5rem;
	}
	.note {
		font-size: 0.85rem;
		color: var(--ink-2);
		margin: 0;
	}
	.scores {
		border-collapse: collapse;
		font-size: 0.85rem;
	}
	.scores th,
	.scores td {
		padding: 0.15rem 0.5rem;
		text-align: right;
	}
	.scores th:first-child {
		text-align: left;
	}
	.scores thead th {
		color: var(--ink-2);
		font-weight: 600;
		border-bottom: 1px solid var(--axis);
	}
	@media (max-width: 720px) {
		.main {
			grid-template-columns: minmax(0, 1fr);
		}
	}
</style>

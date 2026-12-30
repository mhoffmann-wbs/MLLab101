<!--
	Regression baseline: one constant rent for every apartment. You drag a flat line; the algorithm
	"fits" DummyRegressor by averaging the rents one apartment at a time (mean for MSE, median for
	MAE). The linear model can be switched in to read R² as a comparison with the mean.
-->
<script lang="ts">
	import { scaleLinear } from 'd3';
	import { currentLang, fmt, t } from '#lib/i18n/index.ts';
	import {
		bestConstant,
		constantLoss,
		r2Of,
		runningConstant,
		type ConstantLoss
	} from '#lib/ml/baseline.ts';
	import { fitOls, mse, predict } from '#lib/ml/linreg.ts';
	import { apartments, RENT_DOMAIN, SIZE_DOMAIN } from '#lib/data/apartments.ts';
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
	import { pythonRegression } from './python.ts';

	const START = 900;
	const C_RANGE = [400, 1800] as const;
	const HANDLE_X = 75;

	const text = {
		en: {
			pythonLabel: 'Python code: regression baseline',
			metric: 'Score',
			constant: 'Your constant rent (€)',
			linear: 'Linear model (rent ~ size)',
			show: 'show',
			hide: 'hide',
			hint: 'Drag the round handle up or down, or use the slider. Every apartment gets the same prediction.',
			xAxis: 'Living area (m²)',
			yAxis: 'Rent per month (€)',
			chart:
				'Scatter plot of apartment size against rent, with your flat line, its errors, the baseline of the algorithm and optionally the linear model.',
			handle: 'Your constant: {y} €',
			legData: 'apartments',
			legYours: 'your constant',
			legModel: 'baseline (algorithm)',
			legLinear: 'linear model',
			legSquares: 'squared errors',
			legSticks: 'absolute errors',
			curve: '{m} for every constant',
			curveChart:
				'Line chart of the score against the constant: a parabola for MSE, a kinked curve for MAE, with your constant and the best one marked.',
			cAxis: 'constant (€)',
			counted: 'Apartments counted: {k} of {n}. {what} of their rents: {c} €.',
			mean: 'Mean',
			median: 'Median',
			done: 'DummyRegressor(strategy="{s}") predicts {c} € for every apartment, whatever its size.',
			r2Yours: 'R² of your constant: {r}',
			r2Linear: 'R² of the linear model: 1 − {a} / {b} = {r}',
			r2Note:
				'A constant never scores above 0. The mean scores exactly 0: R² measures how much better than the mean a model is.',
			typical: 'A typical miss is {r} €.',
			bestLabel: 'Best constant',
			scenario: '30 apartments: living area and monthly rent. The baseline ignores the size.'
		},
		de: {
			pythonLabel: 'Python-Code: Baseline für die Regression',
			metric: 'Bewertung',
			constant: 'Deine konstante Miete (€)',
			linear: 'Lineares Modell (Miete ~ Fläche)',
			show: 'zeigen',
			hide: 'ausblenden',
			hint: 'Zieh den runden Griff nach oben oder unten oder nutze den Regler. Jede Wohnung bekommt dieselbe Vorhersage.',
			xAxis: 'Wohnfläche (m²)',
			yAxis: 'Miete pro Monat (€)',
			chart:
				'Streudiagramm von Wohnfläche gegen Miete mit deiner waagerechten Geraden, ihren Fehlern, der Baseline des Algorithmus und wahlweise dem linearen Modell.',
			handle: 'Deine Konstante: {y} €',
			legData: 'Wohnungen',
			legYours: 'deine Konstante',
			legModel: 'Baseline (Algorithmus)',
			legLinear: 'lineares Modell',
			legSquares: 'quadrierte Fehler',
			legSticks: 'absolute Fehler',
			curve: '{m} für jede Konstante',
			curveChart:
				'Liniendiagramm der Bewertung gegen die Konstante: eine Parabel für den MSE, eine geknickte Kurve für den MAE, mit deiner und der besten Konstante markiert.',
			cAxis: 'Konstante (€)',
			counted: 'Gezählte Wohnungen: {k} von {n}. {what} ihrer Mieten: {c} €.',
			mean: 'Mittelwert',
			median: 'Median',
			done: 'DummyRegressor(strategy="{s}") sagt für jede Wohnung {c} € voraus, egal wie groß sie ist.',
			r2Yours: 'R² deiner Konstante: {r}',
			r2Linear: 'R² des linearen Modells: 1 − {a} / {b} = {r}',
			r2Note:
				'Eine Konstante kommt nie über 0. Der Mittelwert erreicht genau 0: R² misst, um wie viel besser als der Mittelwert ein Modell ist.',
			typical: 'Ein typischer Fehler liegt bei {r} €.',
			bestLabel: 'Beste Konstante',
			scenario: '30 Wohnungen: Wohnfläche und Monatsmiete. Die Baseline ignoriert die Fläche.'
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
	const linPreds = xs.map((x) => predict(ols, x));
	const sseRatio = {
		model: mse(ols, xs, ys),
		base: constantLoss(bestConstant(ys, 'mse'), ys, 'mse')
	};
	const r2Linear = r2Of(ys, linPreds);

	let mode = $state<'manual' | 'model'>('manual');
	let metric = $state<ConstantLoss>('mse');
	let constant = $state(START);
	let linear = $state<'on' | 'off'>('off');
	let path = $state<number[]>([]);
	const stepper = new Stepper({ interval: 120 });
	$effect(() => () => stepper.pause());

	const best = $derived(bestConstant(ys, metric));
	const yourLoss = $derived(constantLoss(constant, ys, metric));
	const bestLoss = $derived(constantLoss(best, ys, metric));
	const algC = $derived(mode === 'model' && path.length ? path[stepper.index] : null);
	const algLoss = $derived(algC === null ? null : constantLoss(algC, ys, metric));
	const counted = $derived(algC === null ? data.length : stepper.index + 1);
	const finished = $derived(algC !== null && stepper.index === path.length - 1);
	const shown = $derived(algC ?? constant);
	const yourR2 = $derived(r2Of(ys, new Array(ys.length).fill(constant)));

	function clearFit() {
		stepper.pause();
		path = [];
		stepper.load(0, { play: false });
	}
	function setMetric(next: ConstantLoss) {
		if (next === metric) return;
		metric = next;
		clearFit();
	}
	function runFit() {
		path = runningConstant(ys, metric);
		stepper.load(path.length);
	}
	function reset() {
		clearFit();
		constant = START;
		linear = 'off';
	}

	const clamp = (v: number, [lo, hi]: readonly [number, number]) => Math.min(hi, Math.max(lo, v));
	const handles = $derived<Point[]>([{ x: HANDLE_X, y: constant }]);
	function setHandles(next: Point[]) {
		constant = Math.round(clamp(next[0].y, C_RANGE) / 5) * 5;
	}

	// The score as a function of the constant, for the small chart
	const curveCs = Array.from({ length: 141 }, (_, i) => C_RANGE[0] + i * 10);
	const curve = $derived(
		[...curveCs, best].sort((a, b) => a - b).map((c) => ({ x: c, y: constantLoss(c, ys, metric) }))
	);
	const curveMax = $derived(Math.max(...curve.map((p) => p.y)));

	let boxWidth = $state(0);
	const chartHeight = $derived(Math.round(Math.min(Math.max(boxWidth * 0.75, 300), 440)));

	const metricName = $derived(metric === 'mse' ? 'MSE' : 'MAE');
	const modeOptions = $derived([
		{ value: 'manual' as const, label: t(lang, 'fit.manual') },
		{ value: 'model' as const, label: t(lang, 'fit.model') }
	]);
	const metricOptions = [
		{ value: 'mse' as const, label: 'MSE' },
		{ value: 'mae' as const, label: 'MAE' }
	];
	const linearOptions = $derived([
		{ value: 'off' as const, label: L.hide },
		{ value: 'on' as const, label: L.show }
	]);
	const legendItems = $derived([
		{ label: L.legData, color: 'var(--series-1)', kind: 'dot' as const },
		{ label: L.legYours, color: 'var(--series-3)', dashed: mode === 'model' },
		...(algC !== null ? [{ label: L.legModel, color: 'var(--series-2)' }] : []),
		...(linear === 'on' ? [{ label: L.legLinear, color: 'var(--series-7)', dashed: true }] : []),
		{
			label: metric === 'mse' ? L.legSquares : L.legSticks,
			color: algC !== null ? 'var(--series-2)' : 'var(--series-3)',
			kind: 'swatch' as const,
			opacity: 0.4
		}
	]);
	const fmtLoss = (v: number) => fmt(lang, v, metric === 'mse' ? 0 : 1);
	const fmtEuro = (v: number) => fmt(lang, v, Number.isInteger(v) ? 0 : 1);
	const fmtNum = (v: number) => v.toLocaleString(lang);
</script>

<div class="panel sim">
	<p class="note">{L.scenario}</p>
	<div class="row">
		<div class="field">
			<span class="label">{t(lang, 'fit.mode')}</span>
			<SegmentedControl label={t(lang, 'fit.mode')} options={modeOptions} bind:value={mode} />
		</div>
		<div class="field">
			<span class="label">{L.metric}</span>
			<SegmentedControl
				label={L.metric}
				options={metricOptions}
				bind:value={() => metric, setMetric}
			/>
		</div>
		<div class="field">
			<span class="label">{L.linear}</span>
			<SegmentedControl label={L.linear} options={linearOptions} bind:value={linear} />
		</div>
	</div>

	{#if mode === 'manual'}
		<div class="controls">
			<Slider
				label={L.constant}
				bind:value={constant}
				min={C_RANGE[0]}
				max={C_RANGE[1]}
				step={5}
				format={(v) => fmt(lang, v, 0)}
			/>
		</div>
	{:else}
		<div class="buttons">
			<Button variant="primary" onclick={runFit}>{t(lang, 'fit.run')}</Button>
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
					{#each data.slice(0, counted) as d, i (i)}
						{@const side = Math.abs(y(d.rent) - y(shown))}
						{#if metric === 'mse'}
							<rect
								class="err"
								class:model={algC !== null}
								x={x(d.size) <= innerWidth - side ? x(d.size) : x(d.size) - side}
								y={Math.min(y(d.rent), y(shown))}
								width={side}
								height={side}
							/>
						{:else}
							<line
								class="stick"
								class:model={algC !== null}
								x1={x(d.size)}
								x2={x(d.size)}
								y1={y(d.rent)}
								y2={y(shown)}
							/>
						{/if}
					{/each}
					{#if linear === 'on'}
						<Line
							points={SIZE_DOMAIN.map((s) => ({ x: s, y: predict(ols, s) }))}
							xScale={x}
							yScale={y}
							color="var(--series-7)"
							dashed
							width={2}
						/>
					{/if}
					<Line
						points={SIZE_DOMAIN.map((s) => ({ x: s, y: constant }))}
						xScale={x}
						yScale={y}
						color="var(--series-3)"
						dashed={mode === 'model'}
						width={2.5}
					/>
					{#if algC !== null}
						<Line
							points={SIZE_DOMAIN.map((s) => ({ x: s, y: algC }))}
							xScale={x}
							yScale={y}
							color="var(--series-2)"
							width={2.5}
						/>
					{/if}
					{#each data as d, i (i)}
						<circle class="pt" class:waiting={i >= counted} cx={x(d.size)} cy={y(d.rent)} r="4.5" />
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
							describe={(p) => fill(L.handle, { y: fmt(lang, p.y, 0) })}
						/>
					{/if}
				{/snippet}
			</Chart>
			{#if mode === 'manual'}<p class="hint">{L.hint}</p>{/if}
			<Legend items={legendItems} />
		</div>

		<div class="readout">
			<Scoreboard
				metric={metricName}
				yoursLabel={algC !== null ? t(lang, 'fit.current') : undefined}
				yoursColor={algC !== null ? 'var(--series-2)' : undefined}
				yours={algLoss ?? yourLoss}
				best={bestLoss}
				bestLabel={L.bestLabel}
				format={fmtLoss}
			/>
			{#if algC !== null}
				<p class="note">
					{fill(L.counted, {
						k: counted,
						n: data.length,
						what: metric === 'mse' ? L.mean : L.median,
						c: fmtEuro(algC)
					})}
				</p>
				{#if finished}
					<p class="eq">
						{fill(L.done, {
							s: metric === 'mse' ? 'mean' : 'median',
							c: fmtEuro(algC)
						})}
					</p>
				{/if}
			{:else}
				<p class="note">
					{fill(L.typical, {
						r: fmt(lang, metric === 'mse' ? Math.sqrt(yourLoss) : yourLoss, 0)
					})}
				</p>
			{/if}
			<p class="eq tabular">{fill(L.r2Yours, { r: fmt(lang, yourR2, 3) })}</p>
			{#if linear === 'on'}
				<p class="eq tabular">
					{fill(L.r2Linear, {
						a: fmt(lang, sseRatio.model, 0),
						b: fmt(lang, sseRatio.base, 0),
						r: fmt(lang, r2Linear, 3)
					})}
				</p>
			{/if}
			<p class="note">{L.r2Note}</p>

			<Chart label={L.curveChart} height={170} margin={{ top: 8, right: 10, bottom: 34, left: 64 }}>
				{#snippet children({ innerWidth, innerHeight })}
					{@const sx = scaleLinear().domain(C_RANGE).range([0, innerWidth])}
					{@const sy = scaleLinear().domain([0, curveMax]).range([innerHeight, 0]).nice()}
					<AxisY scale={sy} {innerWidth} ticks={3} format={(v) => fmt(lang, v, 0)} />
					<AxisX scale={sx} {innerHeight} ticks={4} label={L.cAxis} format={fmtNum} />
					<Line points={curve} xScale={sx} yScale={sy} color="var(--ink-2)" width={1.5} />
					<circle class="mark best" cx={sx(best)} cy={sy(bestLoss)} r="5" />
					<circle class="mark yours" cx={sx(constant)} cy={sy(yourLoss)} r="5" />
					{#if algC !== null && algLoss !== null}
						<circle class="mark alg" cx={sx(clamp(algC, C_RANGE))} cy={sy(algLoss)} r="5" />
					{/if}
				{/snippet}
			</Chart>
			<p class="note">{fill(L.curve, { m: metricName })}</p>
		</div>
	</div>
</div>

<PythonPanel
	code={pythonRegression({
		sizes: xs,
		rents: ys,
		constant,
		metric,
		linear: linear === 'on'
	})}
	label={L.pythonLabel}
/>

<style>
	.sim {
		margin: 1.5rem 0;
		display: grid;
		gap: 1rem;
	}
	.row {
		display: flex;
		flex-wrap: wrap;
		gap: 0.75rem 1.5rem;
		align-items: end;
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
		transition: opacity 0.15s;
	}
	.pt.waiting {
		opacity: 0.25;
	}
	.err {
		fill: color-mix(in srgb, var(--series-3) 12%, transparent);
		stroke: color-mix(in srgb, var(--series-3) 45%, transparent);
		stroke-width: 1;
	}
	.err.model {
		fill: color-mix(in srgb, var(--series-2) 12%, transparent);
		stroke: color-mix(in srgb, var(--series-2) 45%, transparent);
	}
	.stick {
		stroke: color-mix(in srgb, var(--series-3) 70%, transparent);
		stroke-width: 2;
	}
	.stick.model {
		stroke: color-mix(in srgb, var(--series-2) 70%, transparent);
	}
	.mark {
		stroke: var(--surface);
		stroke-width: 1.5;
	}
	.mark.best {
		fill: var(--ink-2);
	}
	.mark.yours {
		fill: var(--series-3);
	}
	.mark.alg {
		fill: var(--series-2);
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
		margin: 0;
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

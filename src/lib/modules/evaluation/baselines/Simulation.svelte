<!--
	Regression baseline: one constant for every row. You drag a flat line; the algorithm "fits"
	DummyRegressor by averaging the targets one row at a time (mean for MSE, median for MAE). The
	linear model can be switched in to read R² as a comparison with the mean. Two examples: rents
	(the default, all rows) and delivery times (a skewed target, fitted on 30 training rows and
	scored on the training or the 10 test rows).
-->
<script lang="ts">
	import { scaleLinear } from 'd3';
	import { currentLang, fmt, t } from '#lib/i18n/index.ts';
	import {
		bestConstant,
		constantLoss,
		constantMse,
		r2Of,
		runningConstant,
		type ConstantLoss
	} from '#lib/ml/baseline.ts';
	import { meanOf } from '#lib/ml/evaluation.ts';
	import { fitOls, predict } from '#lib/ml/linreg.ts';
	import { apartments, RENT_DOMAIN, SIZE_DOMAIN } from '#lib/data/apartments.ts';
	import {
		DELIVERY_DISTANCE_DOMAIN,
		DELIVERY_TIME_DOMAIN,
		DELIVERY_TRAIN,
		deliveries
	} from '#lib/data/deliveries.ts';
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
	import { pythonDeliveries, pythonRegression } from './python.ts';

	type Example = 'rents' | 'deliveries';
	type Split = 'train' | 'test';

	interface Row {
		x: number;
		y: number;
		test: boolean;
	}
	interface Dataset {
		rows: Row[];
		xDomain: [number, number];
		yDomain: [number, number];
		cRange: [number, number];
		start: number;
		step: number;
		handleX: number;
		/** Decimals of the MSE and the MAE in the readouts. */
		decimals: { mse: number; mae: number };
		xTicks: number;
	}

	const RENTS: Dataset = {
		rows: apartments().map((d) => ({ x: d.size, y: d.rent, test: false })),
		xDomain: SIZE_DOMAIN,
		yDomain: RENT_DOMAIN,
		cRange: [400, 1800],
		start: 900,
		step: 5,
		handleX: 75,
		decimals: { mse: 0, mae: 1 },
		xTicks: 6
	};
	const DELIVERIES: Dataset = {
		rows: deliveries().map((d, i) => ({ x: d.distance, y: d.time, test: i >= DELIVERY_TRAIN })),
		xDomain: DELIVERY_DISTANCE_DOMAIN,
		yDomain: DELIVERY_TIME_DOMAIN,
		cRange: [0, 110],
		start: 60,
		step: 1,
		handleX: 4.2,
		decimals: { mse: 1, mae: 2 },
		xTicks: 8
	};

	const text = {
		en: {
			pythonLabel: 'Python code: regression baseline',
			metric: 'Score',
			scoredOn: 'Scored on',
			trainRows: 'training rows',
			testRows: 'test rows',
			show: 'show',
			hide: 'hide',
			exRents: 'Rents',
			exDeliveries: 'Delivery times',
			legYours: 'your constant',
			legModel: 'baseline (algorithm)',
			legLinear: 'linear model',
			legSquares: 'squared errors',
			legSticks: 'absolute errors',
			curve: '{m} for every constant',
			curveTest:
				'{m} on the test rows for every constant. Grey: the best constant for these rows. Orange: the baseline fitted on the training rows.',
			curveChart:
				'Line chart of the score against the constant: a parabola for MSE, a kinked curve for MAE, with your constant and the best one marked.',
			mean: 'Mean',
			median: 'Median',
			r2Yours: 'R² of your constant: {r}',
			r2Fitted: 'R² of the baseline ({what} of the training rows): {r}',
			meanWord: 'mean',
			medianWord: 'median',
			r2Linear: 'R² of the linear model: 1 − {a} / {b} = {r}',
			r2Note:
				'A constant never scores above 0. The mean scores exactly 0: R² measures how much better than the mean a model is.',
			r2NoteTest:
				'On the test rows, R² compares with the mean of the test rows, which no model can know in advance. A constant from the training rows misses it, so its R² falls below 0.',
			bestLabel: 'Best constant',
			fittedLabel: 'Baseline (fitted on training rows)',
			rents: {
				scenario: '30 apartments: living area and monthly rent. The baseline ignores the size.',
				constant: 'Your constant rent (€)',
				linear: 'Linear model (rent ~ size)',
				hint: 'Drag the round handle up or down, or use the slider. Every apartment gets the same prediction.',
				xAxis: 'Living area (m²)',
				yAxis: 'Rent per month (€)',
				chart:
					'Scatter plot of apartment size against rent, with your flat line, its errors, the baseline of the algorithm and optionally the linear model.',
				handle: 'Your constant: {y} €',
				legData: 'apartments',
				legTest: '',
				cAxis: 'constant (€)',
				counted: 'Apartments counted: {k} of {n}. {what} of their rents: {c} €.',
				done: 'DummyRegressor(strategy="{s}") predicts {c} € for every apartment, whatever its size.',
				typical: 'A typical miss is {r} €.'
			},
			deliveries: {
				scenario:
					'40 deliveries: distance and delivery time. A few got stuck in traffic. The baseline is fitted on the 30 training rows (filled) and tested on the 10 test rows (hollow).',
				constant: 'Your constant delivery time (min)',
				linear: 'Linear model (time ~ distance)',
				hint: 'Drag the round handle up or down, or use the slider. Every delivery gets the same prediction.',
				xAxis: 'Distance (km)',
				yAxis: 'Delivery time (min)',
				chart:
					'Scatter plot of distance against delivery time, training rows filled and test rows hollow, with your flat line, its errors on the scored rows, the baseline of the algorithm and optionally the linear model.',
				handle: 'Your constant: {y} min',
				legData: 'training rows',
				legTest: 'test rows',
				cAxis: 'constant (min)',
				counted: 'Training rows counted: {k} of {n}. {what} of their delivery times: {c} min.',
				done: 'DummyRegressor(strategy="{s}") predicts {c} min for every delivery, whatever its distance.',
				typical: 'A typical miss is {r} min.'
			}
		},
		de: {
			pythonLabel: 'Python-Code: Baseline für die Regression',
			metric: 'Bewertung',
			scoredOn: 'Bewertet auf',
			trainRows: 'Trainingszeilen',
			testRows: 'Testzeilen',
			show: 'zeigen',
			hide: 'ausblenden',
			exRents: 'Mieten',
			exDeliveries: 'Lieferzeiten',
			legYours: 'deine Konstante',
			legModel: 'Baseline (Algorithmus)',
			legLinear: 'lineares Modell',
			legSquares: 'quadrierte Fehler',
			legSticks: 'absolute Fehler',
			curve: '{m} für jede Konstante',
			curveTest:
				'{m} auf den Testzeilen für jede Konstante. Grau: die beste Konstante für diese Zeilen. Orange: die Baseline, angepasst auf den Trainingszeilen.',
			curveChart:
				'Liniendiagramm der Bewertung gegen die Konstante: eine Parabel für den MSE, eine geknickte Kurve für den MAE, mit deiner und der besten Konstante markiert.',
			mean: 'Mittelwert',
			median: 'Median',
			r2Yours: 'R² deiner Konstante: {r}',
			r2Fitted: 'R² der Baseline ({what} der Trainingszeilen): {r}',
			meanWord: 'Mittelwert',
			medianWord: 'Median',
			r2Linear: 'R² des linearen Modells: 1 − {a} / {b} = {r}',
			r2Note:
				'Eine Konstante kommt nie über 0. Der Mittelwert erreicht genau 0: R² misst, um wie viel besser als der Mittelwert ein Modell ist.',
			r2NoteTest:
				'Auf den Testzeilen vergleicht R² mit dem Mittelwert der Testzeilen, den kein Modell vorher kennen kann. Eine Konstante aus den Trainingszeilen verfehlt ihn, darum fällt ihr R² unter 0.',
			bestLabel: 'Beste Konstante',
			fittedLabel: 'Baseline (auf Trainingszeilen angepasst)',
			rents: {
				scenario: '30 Wohnungen: Wohnfläche und Monatsmiete. Die Baseline ignoriert die Fläche.',
				constant: 'Deine konstante Miete (€)',
				linear: 'Lineares Modell (Miete ~ Fläche)',
				hint: 'Zieh den runden Griff nach oben oder unten oder nutze den Regler. Jede Wohnung bekommt dieselbe Vorhersage.',
				xAxis: 'Wohnfläche (m²)',
				yAxis: 'Miete pro Monat (€)',
				chart:
					'Streudiagramm von Wohnfläche gegen Miete mit deiner waagerechten Geraden, ihren Fehlern, der Baseline des Algorithmus und wahlweise dem linearen Modell.',
				handle: 'Deine Konstante: {y} €',
				legData: 'Wohnungen',
				legTest: '',
				cAxis: 'Konstante (€)',
				counted: 'Gezählte Wohnungen: {k} von {n}. {what} ihrer Mieten: {c} €.',
				done: 'DummyRegressor(strategy="{s}") sagt für jede Wohnung {c} € voraus, egal wie groß sie ist.',
				typical: 'Ein typischer Fehler liegt bei {r} €.'
			},
			deliveries: {
				scenario:
					'40 Lieferungen: Entfernung und Lieferzeit. Ein paar sind im Stau stecken geblieben. Die Baseline wird auf den 30 Trainingszeilen (gefüllt) angepasst und auf den 10 Testzeilen (hohl) geprüft.',
				constant: 'Deine konstante Lieferzeit (min)',
				linear: 'Lineares Modell (Zeit ~ Entfernung)',
				hint: 'Zieh den runden Griff nach oben oder unten oder nutze den Regler. Jede Lieferung bekommt dieselbe Vorhersage.',
				xAxis: 'Entfernung (km)',
				yAxis: 'Lieferzeit (min)',
				chart:
					'Streudiagramm von Entfernung gegen Lieferzeit, Trainingszeilen gefüllt und Testzeilen hohl, mit deiner waagerechten Geraden, ihren Fehlern auf den bewerteten Zeilen, der Baseline des Algorithmus und wahlweise dem linearen Modell.',
				handle: 'Deine Konstante: {y} min',
				legData: 'Trainingszeilen',
				legTest: 'Testzeilen',
				cAxis: 'Konstante (min)',
				counted: 'Gezählte Trainingszeilen: {k} von {n}. {what} ihrer Lieferzeiten: {c} min.',
				done: 'DummyRegressor(strategy="{s}") sagt für jede Lieferung {c} min voraus, egal wie weit sie geht.',
				typical: 'Ein typischer Fehler liegt bei {r} min.'
			}
		}
	};

	const lang = $derived(currentLang());
	const L = $derived(text[lang]);
	const fill = (s: string, vars: Record<string, string | number>) =>
		s.replace(/\{(\w+)\}/g, (_, k) => String(vars[k]));

	let example = $state<Example>('rents');
	let split = $state<Split>('train');
	let mode = $state<'manual' | 'model'>('manual');
	let metric = $state<ConstantLoss>('mse');
	let constant = $state(RENTS.start);
	let linear = $state<'on' | 'off'>('off');
	let path = $state<number[]>([]);
	const stepper = new Stepper({ interval: 120 });
	$effect(() => () => stepper.pause());

	const ds = $derived(example === 'rents' ? RENTS : DELIVERIES);
	const E = $derived(L[example]);
	const onTest = $derived(example === 'deliveries' && split === 'test');
	const trainRows = $derived(ds.rows.filter((d) => !d.test));
	const trainYs = $derived(trainRows.map((d) => d.y));
	const scored = $derived(ds.rows.filter((d) => d.test === onTest));
	const scoredYs = $derived(scored.map((d) => d.y));
	// the linear model always learns from the training rows
	const ols = $derived(
		fitOls(
			trainRows.map((d) => d.x),
			trainYs
		)
	);

	/** What DummyRegressor learns from the training rows. */
	const fitted = $derived(bestConstant(trainYs, metric));
	/** The best constant for the rows being scored (on test rows: known only in hindsight). */
	const best = $derived(bestConstant(scoredYs, metric));
	const lossOf = (c: number) => constantLoss(c, scoredYs, metric);
	const yourLoss = $derived(lossOf(constant));
	const fittedLoss = $derived(lossOf(fitted));
	const bestLoss = $derived(lossOf(best));
	const algC = $derived(mode === 'model' && path.length ? path[stepper.index] : null);
	const algLoss = $derived(algC === null ? null : lossOf(algC));
	const counted = $derived(algC === null ? trainRows.length : stepper.index + 1);
	const finished = $derived(algC !== null && stepper.index === path.length - 1);
	const shown = $derived(algC ?? constant);
	const r2Const = (c: number) => r2Of(scoredYs, new Array(scoredYs.length).fill(c));
	const yourR2 = $derived(r2Const(constant));
	const fittedR2 = $derived(r2Const(fitted));
	const linPreds = $derived(scored.map((d) => predict(ols, d.x)));
	const r2Linear = $derived(r2Of(scoredYs, linPreds));
	const sseRatio = $derived({
		model: meanOf(scoredYs.map((y, i) => (y - linPreds[i]) ** 2)),
		base: constantMse(meanOf(scoredYs), scoredYs)
	});
	/** Rows whose errors are drawn: on training rows only those the algorithm has counted so far. */
	const drawn = $derived(onTest ? scored : trainRows.slice(0, counted));

	function clearFit() {
		stepper.pause();
		path = [];
		stepper.load(0, { play: false });
	}
	function setExample(next: Example) {
		if (next === example) return;
		example = next;
		clearFit();
		split = 'train';
		constant = (next === 'rents' ? RENTS : DELIVERIES).start;
		linear = 'off';
	}
	function setMetric(next: ConstantLoss) {
		if (next === metric) return;
		metric = next;
		clearFit();
	}
	function runFit() {
		path = runningConstant(trainYs, metric);
		stepper.load(path.length);
	}
	function reset() {
		clearFit();
		constant = ds.start;
		linear = 'off';
		split = 'train';
	}

	const clamp = (v: number, [lo, hi]: readonly [number, number]) => Math.min(hi, Math.max(lo, v));
	const handles = $derived<Point[]>([{ x: ds.handleX, y: constant }]);
	function setHandles(next: Point[]) {
		constant = Math.round(clamp(next[0].y, ds.cRange) / ds.step) * ds.step;
	}

	// The score as a function of the constant, for the small chart
	const curve = $derived.by(() => {
		const [lo, hi] = ds.cRange;
		const n = 140;
		const cs = Array.from({ length: n + 1 }, (_, i) => lo + ((hi - lo) * i) / n);
		return [...cs, best, fitted]
			.filter((c) => c >= lo && c <= hi)
			.sort((a, b) => a - b)
			.map((c) => ({ x: c, y: lossOf(c) }));
	});
	const curveMax = $derived(Math.max(...curve.map((p) => p.y)));

	let boxWidth = $state(0);
	const chartHeight = $derived(Math.round(Math.min(Math.max(boxWidth * 0.75, 300), 440)));

	const metricName = $derived(metric === 'mse' ? 'MSE' : 'MAE');
	const exampleOptions = $derived([
		{ value: 'rents' as const, label: L.exRents },
		{ value: 'deliveries' as const, label: L.exDeliveries }
	]);
	const splitOptions = $derived([
		{ value: 'train' as const, label: L.trainRows },
		{ value: 'test' as const, label: L.testRows }
	]);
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
		{ label: E.legData, color: 'var(--series-1)', kind: 'dot' as const },
		...(example === 'deliveries'
			? [{ label: E.legTest, color: 'var(--series-1)', kind: 'ring' as const }]
			: []),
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
	const fmtLoss = (v: number) => fmt(lang, v, ds.decimals[metric]);
	const fmtVal = (v: number) => fmt(lang, v, Number.isInteger(v) ? 0 : 1);
	const fmtNum = (v: number) => v.toLocaleString(lang);
	const python = $derived(
		example === 'rents'
			? pythonRegression({
					sizes: RENTS.rows.map((d) => d.x),
					rents: RENTS.rows.map((d) => d.y),
					constant,
					metric,
					linear: linear === 'on'
				})
			: pythonDeliveries({
					distances: DELIVERIES.rows.map((d) => d.x),
					times: DELIVERIES.rows.map((d) => d.y),
					nTrain: DELIVERY_TRAIN,
					constant,
					metric,
					linear: linear === 'on',
					split
				})
	);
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
		<p class="note scenario">{E.scenario}</p>
	</div>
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
		{#if example === 'deliveries'}
			<div class="field">
				<span class="label">{L.scoredOn}</span>
				<SegmentedControl label={L.scoredOn} options={splitOptions} bind:value={split} />
			</div>
		{/if}
		<div class="field">
			<span class="label">{E.linear}</span>
			<SegmentedControl label={E.linear} options={linearOptions} bind:value={linear} />
		</div>
	</div>

	{#if mode === 'manual'}
		<div class="controls">
			<Slider
				label={E.constant}
				bind:value={constant}
				min={ds.cRange[0]}
				max={ds.cRange[1]}
				step={ds.step}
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
			<Chart label={E.chart} height={chartHeight}>
				{#snippet children({ innerWidth, innerHeight })}
					{@const x = scaleLinear().domain(ds.xDomain).range([0, innerWidth])}
					{@const y = scaleLinear().domain(ds.yDomain).range([innerHeight, 0])}
					<AxisY scale={y} {innerWidth} label={E.yAxis} grid format={fmtNum} />
					<AxisX scale={x} {innerHeight} label={E.xAxis} ticks={ds.xTicks} format={fmtNum} />
					{#each drawn as d, i (i)}
						{@const side = Math.abs(y(d.y) - y(shown))}
						{#if metric === 'mse'}
							<rect
								class="err"
								class:model={algC !== null}
								x={x(d.x) <= innerWidth - side ? x(d.x) : x(d.x) - side}
								y={Math.min(y(d.y), y(shown))}
								width={side}
								height={side}
							/>
						{:else}
							<line
								class="stick"
								class:model={algC !== null}
								x1={x(d.x)}
								x2={x(d.x)}
								y1={y(d.y)}
								y2={y(shown)}
							/>
						{/if}
					{/each}
					{#if linear === 'on'}
						<Line
							points={ds.xDomain.map((s) => ({ x: s, y: predict(ols, s) }))}
							xScale={x}
							yScale={y}
							color="var(--series-7)"
							dashed
							width={2}
						/>
					{/if}
					<Line
						points={ds.xDomain.map((s) => ({ x: s, y: constant }))}
						xScale={x}
						yScale={y}
						color="var(--series-3)"
						dashed={mode === 'model'}
						width={2.5}
					/>
					{#if algC !== null}
						<Line
							points={ds.xDomain.map((s) => ({ x: s, y: algC }))}
							xScale={x}
							yScale={y}
							color="var(--series-2)"
							width={2.5}
						/>
					{/if}
					{#each trainRows as d, i (i)}
						<circle
							class="pt"
							class:waiting={i >= counted}
							class:faded={onTest}
							cx={x(d.x)}
							cy={y(d.y)}
							r="4.5"
						/>
					{/each}
					{#each ds.rows.filter((d) => d.test) as d, i (i)}
						<circle class="pt test" class:faded={!onTest} cx={x(d.x)} cy={y(d.y)} r="4.5" />
					{/each}
					{#if mode === 'manual'}
						<DraggablePoints
							bind:points={() => handles, setHandles}
							xScale={x}
							yScale={y}
							{innerWidth}
							{innerHeight}
							stepY={ds.step}
							radius={8}
							color="var(--series-3)"
							describe={(p) => fill(E.handle, { y: fmt(lang, p.y, 0) })}
						/>
					{/if}
				{/snippet}
			</Chart>
			{#if mode === 'manual'}<p class="hint">{E.hint}</p>{/if}
			<Legend items={legendItems} />
		</div>

		<div class="readout">
			<Scoreboard
				metric={metricName}
				yoursLabel={algC !== null ? t(lang, 'fit.current') : undefined}
				yoursColor={algC !== null ? 'var(--series-2)' : undefined}
				yours={algLoss ?? yourLoss}
				best={example === 'rents' ? bestLoss : fittedLoss}
				bestLabel={example === 'rents' ? L.bestLabel : L.fittedLabel}
				format={fmtLoss}
			/>
			{#if algC !== null}
				<p class="note">
					{fill(E.counted, {
						k: counted,
						n: trainRows.length,
						what: metric === 'mse' ? L.mean : L.median,
						c: fmtVal(algC)
					})}
				</p>
				{#if finished}
					<p class="eq">
						{fill(E.done, {
							s: metric === 'mse' ? 'mean' : 'median',
							c: fmtVal(algC)
						})}
					</p>
				{/if}
			{:else}
				<p class="note">
					{fill(E.typical, {
						r: fmt(
							lang,
							metric === 'mse' ? Math.sqrt(yourLoss) : yourLoss,
							example === 'rents' ? 0 : 1
						)
					})}
				</p>
			{/if}
			<p class="eq tabular">{fill(L.r2Yours, { r: fmt(lang, yourR2, 3) })}</p>
			{#if example === 'deliveries'}
				<p class="eq tabular">
					{fill(L.r2Fitted, {
						what: metric === 'mse' ? L.meanWord : L.medianWord,
						r: fmt(lang, fittedR2, 3)
					})}
				</p>
			{/if}
			{#if linear === 'on'}
				<p class="eq tabular">
					{fill(L.r2Linear, {
						a: fmt(lang, sseRatio.model, ds.decimals.mse),
						b: fmt(lang, sseRatio.base, ds.decimals.mse),
						r: fmt(lang, r2Linear, 3)
					})}
				</p>
			{/if}
			<p class="note">{onTest ? L.r2NoteTest : L.r2Note}</p>

			<Chart label={L.curveChart} height={170} margin={{ top: 8, right: 10, bottom: 34, left: 64 }}>
				{#snippet children({ innerWidth, innerHeight })}
					{@const sx = scaleLinear().domain(ds.cRange).range([0, innerWidth])}
					{@const sy = scaleLinear().domain([0, curveMax]).range([innerHeight, 0]).nice()}
					<AxisY scale={sy} {innerWidth} ticks={3} format={(v) => fmt(lang, v, 0)} />
					<AxisX scale={sx} {innerHeight} ticks={4} label={E.cAxis} format={fmtNum} />
					<Line points={curve} xScale={sx} yScale={sy} color="var(--ink-2)" width={1.5} />
					<circle class="mark best" cx={sx(best)} cy={sy(bestLoss)} r="5" />
					{#if onTest && algC === null}
						<circle class="mark alg" cx={sx(fitted)} cy={sy(fittedLoss)} r="5" />
					{/if}
					<circle class="mark yours" cx={sx(constant)} cy={sy(yourLoss)} r="5" />
					{#if algC !== null && algLoss !== null}
						<circle class="mark alg" cx={sx(clamp(algC, ds.cRange))} cy={sy(algLoss)} r="5" />
					{/if}
				{/snippet}
			</Chart>
			<p class="note">{fill(onTest ? L.curveTest : L.curve, { m: metricName })}</p>
		</div>
	</div>
</div>

<PythonPanel code={python} label={L.pythonLabel} />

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
		align-items: center;
	}
	.scenario {
		flex: 1 1 240px;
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
	.pt.test {
		fill: var(--surface);
		stroke: var(--series-1);
		stroke-width: 2;
	}
	.pt.faded {
		opacity: 0.35;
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

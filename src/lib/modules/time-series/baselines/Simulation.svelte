<script lang="ts">
	import { scaleLinear } from 'd3';
	import { currentLang, fmt, t } from '#lib/i18n/index.ts';
	import { baselineForecast, mae, mape, mase, rmse, type Baseline } from '#lib/ml/timeseries.ts';
	import { bikeRentals, BIKE_TEST_MONTHS } from '#lib/data/series.ts';
	import Chart from '#lib/viz/Chart.svelte';
	import AxisX from '#lib/viz/AxisX.svelte';
	import AxisY from '#lib/viz/AxisY.svelte';
	import Line from '#lib/viz/Line.svelte';
	import DraggablePoints, { type Point } from '#lib/viz/DraggablePoints.svelte';
	import Legend from '#lib/viz/Legend.svelte';
	import Button from '#lib/ui/Button.svelte';
	import SegmentedControl from '#lib/ui/SegmentedControl.svelte';
	import Scoreboard from '#lib/ui/Scoreboard.svelte';
	import PlayControls from '#lib/ui/PlayControls.svelte';
	import { Stepper } from '#lib/ui/stepper.svelte.ts';
	import PythonPanel from '#lib/python/PythonPanel.svelte';
	import { python } from './python.ts';

	const M = 12;
	/** First month index shown: the chart zooms in on the last four years. */
	const X0 = 48;
	const H = BIKE_TEST_MONTHS;
	const values = bikeRentals.map((d) => d.y);
	const N = values.length;
	const trainN = N - H;
	const train = values.slice(0, trainN);
	const test = values.slice(trainN);
	/** Month index of the first forecast month; index 0 = January 2017. */
	const T0 = trainN;
	const ORDER: Baseline[] = ['naive', 'mean', 'drift', 'seasonalNaive'];
	const forecasts = Object.fromEntries(
		ORDER.map((b) => [b, baselineForecast(train, H, b, M)])
	) as Record<Baseline, number[]>;

	const scores = (f: number[]) => ({
		mae: mae(test, f),
		rmse: rmse(test, f),
		mape: mape(test, f),
		mase: mase(test, f, train, M)
	});
	type Scores = ReturnType<typeof scores>;
	const baselineScores = Object.fromEntries(ORDER.map((b) => [b, scores(forecasts[b])])) as Record<
		Baseline,
		Scores
	>;
	const bestBaseline = ORDER.reduce((a, b) =>
		baselineScores[b].mae < baselineScores[a].mae ? b : a
	);
	const COLUMNS = ['mae', 'rmse', 'mape', 'mase'] as const;
	const bestIn = (c: (typeof COLUMNS)[number]) =>
		Math.min(...ORDER.map((b) => baselineScores[b][c]));

	// y domain from the data, rounded outwards to multiples of 10
	const Y_DOMAIN: [number, number] = [
		Math.floor((Math.min(...values) - 5) / 10) * 10,
		Math.ceil((Math.max(...values) + 5) / 10) * 10
	];

	const text = {
		en: {
			hint: 'Drag the twelve round handles to draw your forecast for 2024, or focus one and use the arrow keys.',
			chart:
				'Line chart of monthly bike rentals from 2017 to 2023 with an empty 2024 window. Your forecast, and after revealing the actual 2024 values, the baselines are drawn over it.',
			yAxis: 'Rentals per month (thousands)',
			handle: '{month} 2024: forecast {y} thousand rentals',
			legData: 'rentals',
			legActual: 'actual 2024',
			legYours: 'your forecast',
			legErrors: 'errors',
			legTest: 'test window',
			reveal: 'Reveal 2024',
			hide: 'Hide 2024',
			flat: 'Flat at last value',
			hiddenNote:
				'The 2024 values are hidden. Press “Reveal 2024” to score your forecast against what happened.',
			bestLabel: 'Best baseline ({name})',
			maeNote: 'MAE: the average miss, in thousand rentals.',
			names: {
				naive: 'Naive',
				mean: 'Mean',
				drift: 'Drift',
				seasonalNaive: 'Seasonal naive'
			},
			rules: {
				naive: 'Repeat the last value, December 2023, for every month.',
				mean: 'Predict the average of all training months, every time.',
				drift: 'Continue the straight line from the first to the last training value.',
				seasonalNaive: 'Repeat the same month of last year.'
			},
			method: 'Baseline',
			you: 'Yours',
			best: 'best in column',
			mase1:
				'MASE below 1 means the forecast is better than “same month last year” was on the training data; above 1 is worse.',
			table: 'Error of each forecast on the 2024 test window',
			tableHint: 'Bold = best of the four baselines in that column.',
			legBase: 'baseline'
		},
		de: {
			hint: 'Zieh die zwölf runden Griffe, um deine Prognose für 2024 zu zeichnen, oder fokussiere einen und nutze die Pfeiltasten.',
			chart:
				'Liniendiagramm der monatlichen Fahrradausleihen von 2017 bis 2023 mit einem leeren Fenster für 2024. Darüber werden deine Prognose und, nach dem Aufdecken der echten Werte von 2024, die einfachen Prognosen gezeichnet.',
			yAxis: 'Ausleihen pro Monat (Tausend)',
			handle: '{month} 2024: Prognose {y} Tausend Ausleihen',
			legData: 'Ausleihen',
			legActual: 'tatsächlich 2024',
			legYours: 'deine Prognose',
			legErrors: 'Fehler',
			legTest: 'Testfenster',
			reveal: '2024 aufdecken',
			hide: '2024 verbergen',
			flat: 'Flach auf dem letzten Wert',
			hiddenNote:
				'Die Werte von 2024 sind verborgen. Drück „2024 aufdecken“, um deine Prognose mit dem zu vergleichen, was passiert ist.',
			bestLabel: 'Beste einfache Prognose ({name})',
			maeNote: 'MAE: der durchschnittliche Fehler, in Tausend Ausleihen.',
			names: {
				naive: 'Naiv',
				mean: 'Mittelwert',
				drift: 'Drift',
				seasonalNaive: 'Saisonal naiv'
			},
			rules: {
				naive: 'Wiederhole für jeden Monat den letzten Wert, Dezember 2023.',
				mean: 'Sage immer den Durchschnitt aller Trainingsmonate voraus.',
				drift: 'Setze die Gerade vom ersten bis zum letzten Trainingswert fort.',
				seasonalNaive: 'Wiederhole den gleichen Monat des Vorjahrs.'
			},
			method: 'Prognose',
			you: 'Deine',
			best: 'beste der Spalte',
			mase1:
				'MASE unter 1 heißt: besser als „gleicher Monat im Vorjahr“ auf den Trainingsdaten war; über 1 ist schlechter.',
			table: 'Fehler jeder Prognose im Testfenster 2024',
			tableHint: 'Fett = beste der vier einfachen Prognosen in der Spalte.',
			legBase: 'einfache Prognose'
		}
	};

	const lang = $derived(currentLang());
	const L = $derived(text[lang]);
	const fill = (s: string, vars: Record<string, string | number>) =>
		s.replace(/\{(\w+)\}/g, (_, k) => String(vars[k]));

	const lastValue = train[trainN - 1];
	const flatStart = () => Array.from({ length: H }, () => lastValue);

	let mode = $state<'manual' | 'model'>('manual');
	let forecast = $state<number[]>(flatStart());
	let revealed = $state(false);
	const stepper = new Stepper({ interval: 1100 });
	$effect(() => {
		stepper.load(ORDER.length, { play: false });
		return () => stepper.pause();
	});
	$effect(() => {
		if (mode === 'manual') stepper.pause();
	});

	const current = $derived(ORDER[stepper.index]);
	const currentForecast = $derived(forecasts[current]);
	const yourScores = $derived(scores(forecast));
	const showActual = $derived(mode === 'model' || revealed);

	function reset() {
		stepper.pause();
		stepper.seek(0);
		forecast = flatStart();
		revealed = false;
	}

	const handles = $derived<Point[]>(forecast.map((y, i) => ({ x: T0 + i, y })));
	function setHandles(next: Point[]) {
		forecast = next.map((p) => Number(p.y.toFixed(1)));
	}

	const monthName = (i: number) =>
		new Date(2024, i, 1).toLocaleString(lang, { month: 'long', timeZone: 'UTC' });
	const pts = (ys: number[], x0: number): Point[] => ys.map((y, i) => ({ x: x0 + i, y }));
	// The line leaves the last training point, so forecast and history join up.
	const bridge = (ys: number[]): Point[] => [{ x: T0 - 1, y: lastValue }, ...pts(ys, T0)];

	let boxWidth = $state(0);
	const chartHeight = $derived(Math.round(Math.min(Math.max(boxWidth * 0.62, 260), 400)));

	const modeOptions = $derived([
		{ value: 'manual' as const, label: t(lang, 'fit.manual') },
		{ value: 'model' as const, label: t(lang, 'fit.model') }
	]);
	const legendItems = $derived([
		{ label: L.legData, color: 'var(--series-1)' },
		...(mode === 'manual'
			? [{ label: L.legYours, color: 'var(--series-3)' }]
			: [{ label: `${L.legBase}: ${L.names[current]}`, color: 'var(--series-2)', dashed: true }]),
		...(showActual ? [{ label: L.legActual, color: 'var(--series-1)', kind: 'dot' as const }] : []),
		...(showActual
			? [
					{
						label: L.legErrors,
						color: mode === 'manual' ? 'var(--series-3)' : 'var(--series-2)',
						kind: 'swatch' as const,
						opacity: 0.5
					}
				]
			: []),
		{ label: L.legTest, color: 'var(--grid)', kind: 'swatch' as const }
	]);
	const fmt1 = (v: number) => fmt(lang, v, 1);
	const fmt2 = (v: number) => fmt(lang, v, 2);
	const cell = (c: (typeof COLUMNS)[number], s: Scores) =>
		c === 'mape' ? `${fmt1(s.mape * 100)} %` : c === 'mase' ? fmt2(s.mase) : fmt1(s[c]);
	const colHead = { mae: 'MAE', rmse: 'RMSE', mape: 'MAPE', mase: 'MASE' } as const;
	const yearTicks = Array.from({ length: (N - X0) / 12 }, (_, i) => X0 + i * 12);
</script>

<div class="panel sim">
	<div class="field">
		<span class="label">{t(lang, 'fit.mode')}</span>
		<SegmentedControl label={t(lang, 'fit.mode')} options={modeOptions} bind:value={mode} />
	</div>

	{#if mode === 'manual'}
		<div class="buttons">
			<Button variant="primary" onclick={() => (revealed = !revealed)}>
				{revealed ? L.hide : L.reveal}
			</Button>
			<Button onclick={() => (forecast = flatStart())}>{L.flat}</Button>
			<Button onclick={reset}>{t(lang, 'controls.reset')}</Button>
		</div>
	{:else}
		<PlayControls {stepper} />
		<div class="buttons">
			<Button onclick={reset}>{t(lang, 'controls.reset')}</Button>
		</div>
	{/if}

	<div class="main">
		<div class="plot" bind:clientWidth={boxWidth}>
			<Chart label={L.chart} height={chartHeight}>
				{#snippet children({ innerWidth, innerHeight })}
					{@const x = scaleLinear()
						.domain([X0, N - 1])
						.range([0, innerWidth])}
					{@const y = scaleLinear().domain(Y_DOMAIN).range([innerHeight, 0])}
					<rect
						class="window"
						x={x(T0 - 0.5)}
						y="0"
						width={x(N - 1) - x(T0 - 0.5)}
						height={innerHeight}
					/>
					<AxisY
						scale={y}
						{innerWidth}
						label={L.yAxis}
						grid
						ticks={5}
						format={(v) => fmt(lang, v, 0)}
					/>
					<AxisX
						scale={x}
						{innerHeight}
						tickValues={yearTicks}
						format={(v) => String(2017 + v / 12)}
					/>
					<Line
						points={pts(train.slice(X0), X0)}
						xScale={x}
						yScale={y}
						color="var(--series-1)"
						width={2}
					/>
					{#if showActual}
						{@const shown = mode === 'manual' ? forecast : currentForecast}
						{#each test as v, i (i)}
							<line
								class="err"
								class:model={mode === 'model'}
								x1={x(T0 + i)}
								x2={x(T0 + i)}
								y1={y(v)}
								y2={y(shown[i])}
							/>
						{/each}
						<Line
							points={[{ x: T0 - 1, y: lastValue }, ...pts(test, T0)]}
							xScale={x}
							yScale={y}
							color="var(--series-1)"
							width={1.5}
						/>
						{#each test as v, i (i)}
							<circle class="pt" cx={x(T0 + i)} cy={y(v)} r="4" />
						{/each}
					{/if}
					{#if mode === 'manual'}
						<Line
							points={bridge(forecast)}
							xScale={x}
							yScale={y}
							color="var(--series-3)"
							width={2.5}
						/>
						<DraggablePoints
							bind:points={() => handles, setHandles}
							xScale={x}
							yScale={y}
							{innerWidth}
							{innerHeight}
							stepY={0.5}
							radius={boxWidth < 560 ? 5 : 6.5}
							color="var(--series-3)"
							describe={(p) => fill(L.handle, { month: monthName(p.x - T0), y: fmt(lang, p.y, 1) })}
						/>
					{:else}
						<Line
							points={bridge(currentForecast)}
							xScale={x}
							yScale={y}
							color="var(--series-2)"
							width={2.5}
							dashed
						/>
					{/if}
				{/snippet}
			</Chart>
			{#if mode === 'manual'}<p class="hint">{L.hint}</p>{/if}
			<Legend items={legendItems} />
		</div>

		<div class="readout">
			{#if mode === 'manual'}
				{#if revealed}
					<Scoreboard
						metric="MAE"
						yours={yourScores.mae}
						best={baselineScores[bestBaseline].mae}
						bestLabel={fill(L.bestLabel, { name: L.names[bestBaseline] })}
						matchedText=""
						format={fmt1}
					/>
					<p class="note">{L.maeNote}</p>
				{:else}
					<p class="note">{L.hiddenNote}</p>
				{/if}
			{:else}
				<h3 class="name">{L.names[current]}</h3>
				<p class="rule">{L.rules[current]}</p>
				<Scoreboard
					metric="MAE"
					yoursLabel={L.names[current]}
					yoursColor="var(--series-2)"
					yours={baselineScores[current].mae}
					best={baselineScores[bestBaseline].mae}
					bestLabel={fill(L.bestLabel, { name: L.names[bestBaseline] })}
					matchedText=""
					format={fmt1}
				/>
			{/if}
		</div>
	</div>

	{#if mode === 'model'}
		<div class="tablewrap">
			<table class="tabular">
				<caption>{L.table}</caption>
				<thead>
					<tr>
						<th scope="col">{L.method}</th>
						{#each COLUMNS as c (c)}<th scope="col">{colHead[c]}{c === 'mape' ? ' (%)' : ''}</th
							>{/each}
					</tr>
				</thead>
				<tbody>
					{#each ORDER as b (b)}
						<tr class:active={b === current}>
							<th scope="row">{L.names[b]}</th>
							{#each COLUMNS as c (c)}
								{@const isBest = baselineScores[b][c] === bestIn(c)}
								<td class:best={isBest}>
									{cell(c, baselineScores[b])}{#if isBest}<span class="sr"> ({L.best})</span>{/if}
								</td>
							{/each}
						</tr>
					{/each}
					{#if revealed}
						<tr class="yours">
							<th scope="row">{L.you}</th>
							{#each COLUMNS as c (c)}<td>{cell(c, yourScores)}</td>{/each}
						</tr>
					{/if}
				</tbody>
			</table>
			<p class="note">{L.tableHint} {L.mase1}</p>
		</div>
	{/if}
</div>

<PythonPanel code={python({ values, forecast })} />

<style>
	.sim {
		margin: 1.5rem 0;
		display: grid;
		gap: 1rem;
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
		grid-template-columns: minmax(0, 1fr);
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
	.window {
		fill: color-mix(in srgb, var(--ink) 6%, transparent);
	}
	.pt {
		fill: var(--series-1);
		stroke: var(--surface);
		stroke-width: 1;
	}
	.err {
		stroke: color-mix(in srgb, var(--series-3) 55%, transparent);
		stroke-width: 3;
	}
	.err.model {
		stroke: color-mix(in srgb, var(--series-2) 55%, transparent);
	}
	.readout {
		max-width: 30rem;
		background: var(--surface-2);
		border-radius: 8px;
		padding: 0.8rem 1rem;
		display: grid;
		gap: 0.5rem;
	}
	.name {
		margin: 0;
		font-size: 1.05rem;
		color: var(--series-2-ink);
	}
	.rule {
		margin: 0;
		font-size: 0.9rem;
	}
	.note {
		font-size: 0.85rem;
		color: var(--ink-2);
		margin: 0;
	}
	.tablewrap {
		overflow-x: auto;
		display: grid;
		gap: 0.5rem;
	}
	table {
		border-collapse: collapse;
		width: 100%;
		font-size: 0.9rem;
	}
	caption {
		text-align: left;
		color: var(--ink-2);
		font-size: 0.85rem;
		padding-bottom: 0.3rem;
	}
	th,
	td {
		padding: 0.35rem 0.6rem;
		text-align: right;
		border-bottom: 1px solid var(--border);
	}
	th:first-child {
		text-align: left;
	}
	thead th {
		color: var(--ink-2);
		font-weight: 600;
	}
	tr.active {
		background: color-mix(in srgb, var(--series-2) 14%, transparent);
	}
	tr.yours th,
	tr.yours td {
		color: var(--ink);
		font-weight: 600;
	}
	td.best {
		font-weight: 700;
		color: var(--ink);
	}
	td.best::before {
		content: '✓ ';
		color: var(--ink-2);
	}
	.sr {
		position: absolute;
		width: 1px;
		height: 1px;
		overflow: hidden;
		clip-path: inset(50%);
		white-space: nowrap;
	}
	@media (max-width: 720px) {
		.main {
			grid-template-columns: minmax(0, 1fr);
		}
	}
</style>

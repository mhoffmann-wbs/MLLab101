<script lang="ts">
	import { scaleLinear } from 'd3';
	import { currentLang, fmt, t } from '#lib/i18n/index.ts';
	import { baselineForecast, mae, mape, mase, rmse, type Baseline } from '#lib/ml/timeseries.ts';
	import {
		bakeryLoaves,
		bikeRentals,
		BAKERY_START,
		BAKERY_TEST_DAYS,
		BIKE_TEST_MONTHS
	} from '#lib/data/series.ts';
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
	import { python, pythonDaily } from './python.ts';

	type Example = 'monthly' | 'daily';
	const ORDER: Baseline[] = ['naive', 'mean', 'drift', 'seasonalNaive'];
	const COLUMNS = ['mae', 'rmse', 'mape', 'mase'] as const;
	type Column = (typeof COLUMNS)[number];
	type Scores = Record<Column, number>;

	/** Everything that differs between the examples: data, horizon, season length and view. */
	function world(values: number[], H: number, M: number, X0: number, stepY: number) {
		const N = values.length;
		/** Index of the first forecast step. */
		const T0 = N - H;
		const train = values.slice(0, T0);
		const test = values.slice(T0);
		const scores = (f: number[]): Scores => ({
			mae: mae(test, f),
			rmse: rmse(test, f),
			mape: mape(test, f),
			mase: mase(test, f, train, M)
		});
		const forecasts = Object.fromEntries(
			ORDER.map((b) => [b, baselineForecast(train, H, b, M)])
		) as Record<Baseline, number[]>;
		const baselineScores = Object.fromEntries(
			ORDER.map((b) => [b, scores(forecasts[b])])
		) as Record<Baseline, Scores>;
		const bestBaseline = ORDER.reduce((a, b) =>
			baselineScores[b].mae < baselineScores[a].mae ? b : a
		);
		const bestIn = Object.fromEntries(
			COLUMNS.map((c) => [c, Math.min(...ORDER.map((b) => baselineScores[b][c]))])
		) as Scores;
		// y domain from the data, rounded outwards to multiples of 10
		const yDomain: [number, number] = [
			Math.floor((Math.min(...values) - 5) / 10) * 10,
			Math.ceil((Math.max(...values) + 5) / 10) * 10
		];
		// One tick per season: every January, or every Monday
		const ticks = Array.from({ length: Math.ceil((N - X0) / M) }, (_, i) => X0 + i * M);
		return {
			values,
			H,
			M,
			X0,
			N,
			T0,
			train,
			test,
			lastValue: train[T0 - 1],
			stepY,
			scores,
			forecasts,
			baselineScores,
			bestBaseline,
			bestIn,
			yDomain,
			ticks
		};
	}
	type World = ReturnType<typeof world>;
	const worlds: Record<Example, World> = {
		// the chart zooms in on the last four years, or the last six weeks before the test window
		monthly: world(
			bikeRentals.map((d) => d.y),
			BIKE_TEST_MONTHS,
			12,
			48,
			0.5
		),
		daily: world(bakeryLoaves, BAKERY_TEST_DAYS, 7, 28, 1)
	};
	const [Y0, M0, D0] = BAKERY_START.split('-').map(Number);
	const bakeryDate = (t: number) => new Date(Date.UTC(Y0, M0 - 1, D0 + t));

	const text = {
		en: {
			legYours: 'your forecast',
			legErrors: 'errors',
			legTest: 'test window',
			flat: 'Flat at last value',
			bestLabel: 'Best baseline ({name})',
			names: {
				naive: 'Naive',
				mean: 'Mean',
				drift: 'Drift',
				seasonalNaive: 'Seasonal naive'
			},
			method: 'Baseline',
			you: 'Yours',
			best: 'best in column',
			tableHint: 'Bold = best of the four baselines in that column.',
			legBase: 'baseline',
			monthly: {
				scenario:
					'Monthly bike rentals in a city (thousands), 2017 to 2023. Forecast the twelve months of 2024.',
				hint: 'Drag the twelve round handles to draw your forecast for 2024, or focus one and use the arrow keys.',
				chart:
					'Line chart of monthly bike rentals from 2017 to 2023 with an empty 2024 window. Your forecast, and after revealing the actual 2024 values, the baselines are drawn over it.',
				yAxis: 'Rentals per month (thousands)',
				handle: '{when}: forecast {y} thousand rentals',
				legData: 'rentals',
				legActual: 'actual 2024',
				reveal: 'Reveal 2024',
				hide: 'Hide 2024',
				hiddenNote:
					'The 2024 values are hidden. Press “Reveal 2024” to score your forecast against what happened.',
				maeNote: 'MAE: the average miss, in thousand rentals.',
				rules: {
					naive: 'Repeat the last value, December 2023, for every month.',
					mean: 'Predict the average of all training months, every time.',
					drift: 'Continue the straight line from the first to the last training value.',
					seasonalNaive: 'Repeat the same month of last year.'
				},
				mase1:
					'MASE below 1 means the forecast is better than “same month last year” was on the training data; above 1 is worse.',
				table: 'Error of each forecast on the 2024 test window'
			},
			daily: {
				scenario:
					'Loaves a bakery sells per day, from Monday 2 September 2024; Saturday is market day. Forecast the last two weeks, 11 to 24 November.',
				hint: 'Drag the fourteen round handles to draw your forecast for the two weeks, or focus one and use the arrow keys.',
				chart:
					'Line chart of the loaves a bakery sold per day, with a high peak every Saturday, and an empty window for the last two weeks. Your forecast, and after revealing the actual values, the baselines are drawn over it.',
				yAxis: 'Loaves sold per day',
				handle: '{when}: forecast {y} loaves',
				legData: 'loaves sold',
				legActual: 'actual',
				reveal: 'Reveal the two weeks',
				hide: 'Hide the two weeks',
				hiddenNote:
					'The last two weeks are hidden. Press “Reveal the two weeks” to score your forecast against what happened.',
				maeNote: 'MAE: the average miss, in loaves per day.',
				rules: {
					naive: 'Repeat the last value, Sunday 10 November, for every day.',
					mean: 'Predict the average of all ten training weeks, every day.',
					drift: 'Continue the straight line from the first to the last training value.',
					seasonalNaive: 'Repeat the same weekday of the last week, so last week twice.'
				},
				mase1:
					'MASE below 1 means the forecast is better than “same day last week” was on the training data; above 1 is worse.',
				table: 'Error of each forecast on the two-week test window'
			}
		},
		de: {
			legYours: 'deine Prognose',
			legErrors: 'Fehler',
			legTest: 'Testfenster',
			flat: 'Flach auf dem letzten Wert',
			bestLabel: 'Beste einfache Prognose ({name})',
			names: {
				naive: 'Naiv',
				mean: 'Mittelwert',
				drift: 'Drift',
				seasonalNaive: 'Saisonal naiv'
			},
			method: 'Prognose',
			you: 'Deine',
			best: 'beste der Spalte',
			tableHint: 'Fett = beste der vier einfachen Prognosen in der Spalte.',
			legBase: 'einfache Prognose',
			monthly: {
				scenario:
					'Monatliche Fahrradausleihen in einer Stadt (Tausend), 2017 bis 2023. Sag die zwölf Monate von 2024 voraus.',
				hint: 'Zieh die zwölf runden Griffe, um deine Prognose für 2024 zu zeichnen, oder fokussiere einen und nutze die Pfeiltasten.',
				chart:
					'Liniendiagramm der monatlichen Fahrradausleihen von 2017 bis 2023 mit einem leeren Fenster für 2024. Darüber werden deine Prognose und, nach dem Aufdecken der echten Werte von 2024, die einfachen Prognosen gezeichnet.',
				yAxis: 'Ausleihen pro Monat (Tausend)',
				handle: '{when}: Prognose {y} Tausend Ausleihen',
				legData: 'Ausleihen',
				legActual: 'tatsächlich 2024',
				reveal: '2024 aufdecken',
				hide: '2024 verbergen',
				hiddenNote:
					'Die Werte von 2024 sind verborgen. Drück „2024 aufdecken“, um deine Prognose mit dem zu vergleichen, was passiert ist.',
				maeNote: 'MAE: der durchschnittliche Fehler, in Tausend Ausleihen.',
				rules: {
					naive: 'Wiederhole für jeden Monat den letzten Wert, Dezember 2023.',
					mean: 'Sage immer den Durchschnitt aller Trainingsmonate voraus.',
					drift: 'Setze die Gerade vom ersten bis zum letzten Trainingswert fort.',
					seasonalNaive: 'Wiederhole den gleichen Monat des Vorjahrs.'
				},
				mase1:
					'MASE unter 1 heißt: besser als „gleicher Monat im Vorjahr“ auf den Trainingsdaten war; über 1 ist schlechter.',
				table: 'Fehler jeder Prognose im Testfenster 2024'
			},
			daily: {
				scenario:
					'Brote, die eine Bäckerei pro Tag verkauft, ab Montag, 2. September 2024; samstags ist Markttag. Sag die letzten zwei Wochen voraus, 11. bis 24. November.',
				hint: 'Zieh die vierzehn runden Griffe, um deine Prognose für die zwei Wochen zu zeichnen, oder fokussiere einen und nutze die Pfeiltasten.',
				chart:
					'Liniendiagramm der Brote, die eine Bäckerei pro Tag verkauft hat, mit einer hohen Spitze an jedem Samstag, und ein leeres Fenster für die letzten zwei Wochen. Darüber werden deine Prognose und, nach dem Aufdecken der echten Werte, die einfachen Prognosen gezeichnet.',
				yAxis: 'Verkaufte Brote pro Tag',
				handle: '{when}: Prognose {y} Brote',
				legData: 'verkaufte Brote',
				legActual: 'tatsächlich',
				reveal: 'Die zwei Wochen aufdecken',
				hide: 'Die zwei Wochen verbergen',
				hiddenNote:
					'Die letzten zwei Wochen sind verborgen. Drück „Die zwei Wochen aufdecken“, um deine Prognose mit dem zu vergleichen, was passiert ist.',
				maeNote: 'MAE: der durchschnittliche Fehler, in Broten pro Tag.',
				rules: {
					naive: 'Wiederhole für jeden Tag den letzten Wert, Sonntag, 10. November.',
					mean: 'Sage jeden Tag den Durchschnitt aller zehn Trainingswochen voraus.',
					drift: 'Setze die Gerade vom ersten bis zum letzten Trainingswert fort.',
					seasonalNaive:
						'Wiederhole den gleichen Wochentag der letzten Woche, also die letzte Woche zweimal.'
				},
				mase1:
					'MASE unter 1 heißt: besser als „gleicher Tag letzte Woche“ auf den Trainingsdaten war; über 1 ist schlechter.',
				table: 'Fehler jeder Prognose im zweiwöchigen Testfenster'
			}
		}
	};

	const lang = $derived(currentLang());
	const L = $derived(text[lang]);
	const fill = (s: string, vars: Record<string, string | number>) =>
		s.replace(/\{(\w+)\}/g, (_, k) => String(vars[k]));

	let example = $state<Example>('monthly');
	const W = $derived(worlds[example]);
	const E = $derived(L[example]);
	const flatStart = (w: World) => Array.from({ length: w.H }, () => w.lastValue);

	let mode = $state<'manual' | 'model'>('manual');
	let forecast = $state<number[]>(flatStart(worlds.monthly));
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
	const currentForecast = $derived(W.forecasts[current]);
	const yourScores = $derived(W.scores(forecast));
	const showActual = $derived(mode === 'model' || revealed);

	function reset() {
		stepper.pause();
		stepper.seek(0);
		forecast = flatStart(W);
		revealed = false;
	}
	function setExample(next: Example) {
		if (next === example) return;
		example = next;
		reset();
	}

	const handles = $derived<Point[]>(forecast.map((y, i) => ({ x: W.T0 + i, y })));
	function setHandles(next: Point[]) {
		forecast = next.map((p) => Number(p.y.toFixed(1)));
	}

	/** Label of step i of the test window, for the handles' screen-reader text. */
	const whenLabel = (i: number) =>
		example === 'monthly'
			? new Date(Date.UTC(2024, i, 1)).toLocaleDateString(lang, {
					month: 'long',
					year: 'numeric',
					timeZone: 'UTC'
				})
			: bakeryDate(W.T0 + i).toLocaleDateString(lang, {
					weekday: 'long',
					day: 'numeric',
					month: 'long',
					timeZone: 'UTC'
				});
	const tickLabel = (v: number) =>
		example === 'monthly'
			? String(2017 + v / 12)
			: bakeryDate(v).toLocaleDateString(lang, { day: 'numeric', month: 'short', timeZone: 'UTC' });
	const pts = (ys: number[], x0: number): Point[] => ys.map((y, i) => ({ x: x0 + i, y }));
	// The line leaves the last training point, so forecast and history join up.
	const bridge = (ys: number[]): Point[] => [{ x: W.T0 - 1, y: W.lastValue }, ...pts(ys, W.T0)];

	let boxWidth = $state(0);
	const chartHeight = $derived(Math.round(Math.min(Math.max(boxWidth * 0.62, 260), 400)));
	// Weekly date labels need room: on a narrow chart, label every second Monday only.
	const ticks = $derived(
		example === 'daily' && boxWidth < 640 ? W.ticks.filter((_, i) => i % 2 === 0) : W.ticks
	);

	const exampleOptions = $derived([
		{ value: 'monthly' as const, label: lang === 'de' ? 'Fahrräder, monatlich' : 'Bikes, monthly' },
		{ value: 'daily' as const, label: lang === 'de' ? 'Bäckerei, täglich' : 'Bakery, daily' }
	]);
	const modeOptions = $derived([
		{ value: 'manual' as const, label: t(lang, 'fit.manual') },
		{ value: 'model' as const, label: t(lang, 'fit.model') }
	]);
	const legendItems = $derived([
		{ label: E.legData, color: 'var(--series-1)' },
		...(mode === 'manual'
			? [{ label: L.legYours, color: 'var(--series-3)' }]
			: [{ label: `${L.legBase}: ${L.names[current]}`, color: 'var(--series-2)', dashed: true }]),
		...(showActual ? [{ label: E.legActual, color: 'var(--series-1)', kind: 'dot' as const }] : []),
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
	const cell = (c: Column, s: Scores) =>
		c === 'mape' ? `${fmt1(s.mape * 100)} %` : c === 'mase' ? fmt2(s.mase) : fmt1(s[c]);
	const colHead = { mae: 'MAE', rmse: 'RMSE', mape: 'MAPE', mase: 'MASE' } as const;
	const code = $derived(
		example === 'monthly'
			? python({ values: W.values, forecast })
			: pythonDaily({ values: W.values, forecast, start: BAKERY_START })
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
	<div class="field">
		<span class="label">{t(lang, 'fit.mode')}</span>
		<SegmentedControl label={t(lang, 'fit.mode')} options={modeOptions} bind:value={mode} />
	</div>

	{#if mode === 'manual'}
		<div class="buttons">
			<Button variant="primary" onclick={() => (revealed = !revealed)}>
				{revealed ? E.hide : E.reveal}
			</Button>
			<Button onclick={() => (forecast = flatStart(W))}>{L.flat}</Button>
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
			<Chart label={E.chart} height={chartHeight}>
				{#snippet children({ innerWidth, innerHeight })}
					{@const x = scaleLinear()
						.domain([W.X0, W.N - 1])
						.range([0, innerWidth])}
					{@const y = scaleLinear().domain(W.yDomain).range([innerHeight, 0])}
					<rect
						class="window"
						x={x(W.T0 - 0.5)}
						y="0"
						width={x(W.N - 1) - x(W.T0 - 0.5)}
						height={innerHeight}
					/>
					<AxisY
						scale={y}
						{innerWidth}
						label={E.yAxis}
						grid
						ticks={5}
						format={(v) => fmt(lang, v, 0)}
					/>
					<AxisX scale={x} {innerHeight} tickValues={ticks} format={tickLabel} />
					<Line
						points={pts(W.train.slice(W.X0), W.X0)}
						xScale={x}
						yScale={y}
						color="var(--series-1)"
						width={2}
					/>
					{#if showActual}
						{@const shown = mode === 'manual' ? forecast : currentForecast}
						{#each W.test as v, i (i)}
							<line
								class="err"
								class:model={mode === 'model'}
								x1={x(W.T0 + i)}
								x2={x(W.T0 + i)}
								y1={y(v)}
								y2={y(shown[i])}
							/>
						{/each}
						<Line
							points={[{ x: W.T0 - 1, y: W.lastValue }, ...pts(W.test, W.T0)]}
							xScale={x}
							yScale={y}
							color="var(--series-1)"
							width={1.5}
						/>
						{#each W.test as v, i (i)}
							<circle class="pt" cx={x(W.T0 + i)} cy={y(v)} r="4" />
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
							stepY={W.stepY}
							radius={boxWidth < 560 ? 5 : 6.5}
							color="var(--series-3)"
							describe={(p) =>
								fill(E.handle, { when: whenLabel(p.x - W.T0), y: fmt(lang, p.y, 1) })}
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
			{#if mode === 'manual'}<p class="hint">{E.hint}</p>{/if}
			<Legend items={legendItems} />
		</div>

		<div class="readout">
			{#if mode === 'manual'}
				{#if revealed}
					<Scoreboard
						metric="MAE"
						yours={yourScores.mae}
						best={W.baselineScores[W.bestBaseline].mae}
						bestLabel={fill(L.bestLabel, { name: L.names[W.bestBaseline] })}
						matchedText=""
						format={fmt1}
					/>
					<p class="note">{E.maeNote}</p>
				{:else}
					<p class="note">{E.hiddenNote}</p>
				{/if}
			{:else}
				<h3 class="name">{L.names[current]}</h3>
				<p class="rule">{E.rules[current]}</p>
				<Scoreboard
					metric="MAE"
					yoursLabel={L.names[current]}
					yoursColor="var(--series-2)"
					yours={W.baselineScores[current].mae}
					best={W.baselineScores[W.bestBaseline].mae}
					bestLabel={fill(L.bestLabel, { name: L.names[W.bestBaseline] })}
					matchedText=""
					format={fmt1}
				/>
			{/if}
		</div>
	</div>

	{#if mode === 'model'}
		<div class="tablewrap">
			<table class="tabular">
				<caption>{E.table}</caption>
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
								{@const isBest = W.baselineScores[b][c] === W.bestIn[c]}
								<td class:best={isBest}>
									{cell(c, W.baselineScores[b])}{#if isBest}<span class="sr"> ({L.best})</span>{/if}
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
			<p class="note">{L.tableHint} {E.mase1}</p>
		</div>
	{/if}
</div>

<PythonPanel {code} />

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

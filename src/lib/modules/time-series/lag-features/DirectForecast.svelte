<!--
	Second example of the lag-features module: direct multi-step forecasting. Instead of one
	model whose predictions are fed back as lags (recursive), 28 linear models are fitted, one per
	day ahead; each reads only the known past. In You mode you choose the features and see your
	recursive forecast; in Algorithm mode the 28 direct models are fitted one horizon at a time.
-->
<script lang="ts">
	import { untrack } from 'svelte';
	import { scaleLinear } from 'd3';
	import { currentLang, fmt, t } from '#lib/i18n/index.ts';
	import { mae } from '#lib/ml/timeseries.ts';
	import { zooVisitors } from '#lib/data/series.ts';
	import Chart from '#lib/viz/Chart.svelte';
	import AxisX from '#lib/viz/AxisX.svelte';
	import AxisY from '#lib/viz/AxisY.svelte';
	import Line from '#lib/viz/Line.svelte';
	import RuleX from '#lib/viz/RuleX.svelte';
	import Legend from '#lib/viz/Legend.svelte';
	import Button from '#lib/ui/Button.svelte';
	import SegmentedControl from '#lib/ui/SegmentedControl.svelte';
	import Scoreboard from '#lib/ui/Scoreboard.svelte';
	import PlayControls from '#lib/ui/PlayControls.svelte';
	import { Stepper } from '#lib/ui/stepper.svelte.ts';
	import { pythonDirect } from './python.ts';
	import {
		HONEST,
		HORIZON,
		fitDirect,
		fitModel,
		forecast,
		forecastDirect,
		horizonErrors,
		specOf,
		type FeatureId,
		type Fitted
	} from './search.ts';

	let { code = $bindable('') }: { code?: string } = $props();

	const START = zooVisitors[0].date;
	const y = zooVisitors.map((d) => d.y);
	const N = y.length;
	/** The models see days before TEST_FROM and forecast the last 28 days. */
	const TEST_FROM = N - HORIZON;
	/** Backtest: both strategies fitted on 2023–2024, then a forecast from every week of 2025. */
	const BACKTEST_FROM = N - 365;
	const SHOWN = 96;
	const X_FROM = N - SHOWN;
	const DEFAULT: FeatureId[] = ['lag1', 'weekend'];
	const testActual = y.slice(TEST_FROM);
	const yLo = Math.floor(Math.min(...y.slice(X_FROM)) - 6);
	const yHi = Math.ceil(Math.max(...y.slice(X_FROM)) + 6);

	const text = {
		en: {
			features: 'Features (known on the last day before the forecast)',
			f: {
				lag1: 'lag 1 (the last known day)',
				lag7: 'lag 7',
				lag14: 'lag 14',
				roll7: 'mean of the last 7 days',
				roll28: 'mean of the last 28 days',
				dayOfWeek: 'day of week of the target day (0–6)',
				weekend: 'target day is a weekend (0/1)',
				month: 'month of the target day (1–12)'
			} as Record<string, string>,
			windows: 'Fitted on {a} to {b} · test: {c} to {d}',
			chart:
				'Line chart of the last 96 days of zoo visitors with the 28-day test window, your recursive forecast and the direct forecast.',
			yAxis: 'Visitors (hundreds)',
			legActual: 'actual visitors',
			legYours: 'your features, recursive',
			legDirect: 'direct, one model per day',
			test: 'test',
			metric: 'Test MAE',
			unit: 'Mean absolute error over the 28 test days, in hundreds of visitors.',
			unitSoFar: 'Mean absolute error over test days 1 to {h}, in hundreds of visitors.',
			direct: 'Direct (algorithm)',
			recursive: 'Recursive (your features)',
			soFar: 'Direct, days 1–{h}',
			recSoFar: 'Your recursive, days 1–{h}',
			start:
				'Start: no direct model fitted yet. Step forward to fit the model for 1 day ahead, then 2 days, … up to 28.',
			hTitle: 'Error by horizon (backtest)',
			hChart:
				'Line chart of the mean absolute error against the number of days ahead, for the recursive and the direct forecast, averaged over 49 weekly forecasts in 2025.',
			hAxis: 'days ahead',
			hNote:
				'Both strategies fitted once on 2023–2024, then {n} forecasts of 28 days, one from every week of 2025. Mean over all horizons: recursive {r}, direct {d}.',
			tableYours: 'Your one-step model (used 28 times)',
			tableDirect: 'Model for {h} day(s) ahead',
			feature: 'Feature',
			coef: 'Weight',
			intercept: 'intercept',
			noFeatures: 'No features: the forecast is the mean of the training days.',
			step: 'Model {h} of 28 predicts {date}: {h} day(s) after the last known day, {last}. Its lags still end on {last}.',
			stepNote:
				'Each model is an ordinary linear regression: the target is a day, the features are what was known {h} day(s) earlier.',
			lagShare:
				'Your weight on lag 1 is {w}. Applied 28 times, it keeps {p} of the last known level: the recursive forecast drifts towards the long-run mean.'
		},
		de: {
			features: 'Features (bekannt am letzten Tag vor der Prognose)',
			f: {
				lag1: 'Lag 1 (der letzte bekannte Tag)',
				lag7: 'Lag 7',
				lag14: 'Lag 14',
				roll7: 'Mittel der letzten 7 Tage',
				roll28: 'Mittel der letzten 28 Tage',
				dayOfWeek: 'Wochentag des Zieltags (0–6)',
				weekend: 'Zieltag ist am Wochenende (0/1)',
				month: 'Monat des Zieltags (1–12)'
			} as Record<string, string>,
			windows: 'Angepasst auf {a} bis {b} · Test: {c} bis {d}',
			chart:
				'Liniendiagramm der letzten 96 Tage mit Zoobesuchern, dem 28-tägigen Testfenster, deiner rekursiven Prognose und der direkten Prognose.',
			yAxis: 'Besucher (Hunderter)',
			legActual: 'tatsächliche Besucher',
			legYours: 'deine Features, rekursiv',
			legDirect: 'direkt, ein Modell pro Tag',
			test: 'Test',
			metric: 'Test-MAE',
			unit: 'Mittlerer absoluter Fehler über die 28 Testtage, in Hundertern von Besuchern.',
			unitSoFar:
				'Mittlerer absoluter Fehler über die Testtage 1 bis {h}, in Hundertern von Besuchern.',
			direct: 'Direkt (Algorithmus)',
			recursive: 'Rekursiv (deine Features)',
			soFar: 'Direkt, Tage 1–{h}',
			recSoFar: 'Deine rekursive, Tage 1–{h}',
			start:
				'Start: noch kein direktes Modell angepasst. Geh einen Schritt weiter, um das Modell für 1 Tag im Voraus anzupassen, dann 2 Tage, … bis 28.',
			hTitle: 'Fehler nach Horizont (Backtest)',
			hChart:
				'Liniendiagramm des mittleren absoluten Fehlers gegen die Zahl der Tage im Voraus, für die rekursive und die direkte Prognose, gemittelt über 49 wöchentliche Prognosen in 2025.',
			hAxis: 'Tage im Voraus',
			hNote:
				'Beide Strategien einmal auf 2023–2024 angepasst, dann {n} Prognosen über 28 Tage, eine aus jeder Woche von 2025. Mittel über alle Horizonte: rekursiv {r}, direkt {d}.',
			tableYours: 'Dein Einschritt-Modell (28-mal angewendet)',
			tableDirect: 'Modell für {h} Tag(e) im Voraus',
			feature: 'Feature',
			coef: 'Gewicht',
			intercept: 'Achsenabschnitt',
			noFeatures: 'Keine Features: Die Prognose ist der Mittelwert der Trainingstage.',
			step: 'Modell {h} von 28 sagt den {date} voraus: {h} Tag(e) nach dem letzten bekannten Tag, dem {last}. Seine Lags enden trotzdem am {last}.',
			stepNote:
				'Jedes Modell ist eine gewöhnliche lineare Regression: Ziel ist ein Tag, Features sind, was {h} Tag(e) vorher bekannt war.',
			lagShare:
				'Dein Gewicht auf Lag 1 ist {w}. 28-mal angewendet, bleibt davon {p} des letzten bekannten Niveaus übrig: Die rekursive Prognose driftet zum langfristigen Mittel.'
		}
	};

	const lang = $derived(currentLang());
	const L = $derived(text[lang]);
	const fill = (s: string, vars: Record<string, string | number>) =>
		s.replace(/\{(\w+)\}/g, (_, k) => String(vars[k]));

	let mode = $state<'manual' | 'model'>('manual');
	let selected = $state<FeatureId[]>([...DEFAULT]);
	const stepper = new Stepper({ interval: 450 });
	$effect(() => () => stepper.pause());
	$effect(() => untrack(() => stepper.load(HORIZON + 1)));

	const spec = $derived(specOf(selected));
	const res = $derived.by(() => {
		const rec = fitModel('linear', spec, y, START, TEST_FROM);
		const recF = forecast(rec, spec, y, START, TEST_FROM, HORIZON)!;
		const dir = fitDirect(spec, y, START, TEST_FROM, HORIZON);
		const dirF = forecastDirect(dir, spec, y, START, TEST_FROM);
		return {
			rec,
			recF,
			dir,
			dirF,
			recMae: mae(testActual, recF),
			dirMae: mae(testActual, dirF),
			back: horizonErrors(spec, y, START, BACKTEST_FROM, HORIZON)
		};
	});
	/** Step 0 is the start (nothing fitted); step h shows the models for 1 … h days ahead. */
	const h = $derived(stepper.index);
	const avg = (v: number[]) => v.reduce((s, x) => s + x, 0) / v.length;

	const dateOf = (i: number) => new Date(Date.parse(`${START}T00:00:00Z`) + i * 86_400_000);
	const dateLong = (i: number) =>
		dateOf(i).toLocaleDateString(lang, {
			day: 'numeric',
			month: 'short',
			year: 'numeric',
			timeZone: 'UTC'
		});
	const dateShort = (i: number) =>
		dateOf(i).toLocaleDateString(lang, { day: 'numeric', month: 'short', timeZone: 'UTC' });
	const ticks = Array.from({ length: 6 }, (_, i) => N - 14 * (i + 1)).reverse();
	const windows = $derived(
		fill(L.windows, {
			a: dateLong(0),
			b: dateLong(TEST_FROM - 1),
			c: dateLong(TEST_FROM),
			d: dateLong(N - 1)
		})
	);

	let boxWidth = $state(0);
	const chartHeight = $derived(Math.round(Math.min(Math.max(boxWidth * 0.55, 260), 360)));
	const modeOptions = $derived([
		{ value: 'manual' as const, label: t(lang, 'fit.manual') },
		{ value: 'model' as const, label: t(lang, 'fit.model') }
	]);
	const legendItems = $derived(
		mode === 'manual'
			? [
					{ label: L.legActual, color: 'var(--series-1)' },
					{ label: L.legYours, color: 'var(--series-3)' }
				]
			: [
					{ label: L.legActual, color: 'var(--series-1)' },
					{ label: L.legDirect, color: 'var(--series-2)' },
					{ label: L.legYours, color: 'var(--series-3)', dashed: true }
				]
	);

	const fmt2 = (v: number) => fmt(lang, v, 2);
	const fmtW = (v: number, d: number) => fmt(lang, Math.abs(v) < 0.5 * 10 ** -d ? 0 : v, d);
	const points = (vals: number[], from: number) => vals.map((v, i) => ({ x: from + i, y: v }));
	const actualPoints = points(y.slice(X_FROM), X_FROM);

	/** The "weight to the power 28" note holds only when lag 1 is the one past-value feature. */
	const lag1Weight = $derived(
		res.rec.coef && spec.lags.join() === '1' && !spec.rolling.length
			? res.rec.coef[res.rec.names.indexOf('lag1')]
			: null
	);

	const board = $derived(
		mode === 'manual'
			? {
					yours: res.recMae,
					best: res.dirMae,
					bestLabel: L.direct,
					yoursLabel: undefined,
					yoursColor: undefined
				}
			: {
					yours: mae(testActual.slice(0, h), res.recF.slice(0, h)),
					best: mae(testActual.slice(0, h), res.dirF.slice(0, h)),
					bestLabel: fill(L.soFar, { h }),
					yoursLabel: fill(L.recSoFar, { h }),
					yoursColor: undefined
				}
	);

	function reset() {
		stepper.pause();
		selected = [...DEFAULT];
		mode = 'manual';
		stepper.seek(0);
	}

	$effect(() => {
		code = pythonDirect({ values: y, start: START, features: selected, horizon: HORIZON });
	});
</script>

{#snippet weights(fitted: Fitted, caption: string)}
	<div class="tablewrap">
		<table class="tabular">
			<caption>{caption}</caption>
			{#if !fitted.names.length}
				<tbody><tr><td>{L.noFeatures}</td></tr></tbody>
			{:else}
				<thead>
					<tr>
						<th scope="col">{L.feature}</th>
						<th scope="col" class="num">{L.coef}</th>
					</tr>
				</thead>
				<tbody>
					{#each fitted.names as name, i (name)}
						<tr>
							<td>{L.f[name]}</td>
							<td class="num">{fmtW(fitted.coef![i], 3)}</td>
						</tr>
					{/each}
					<tr>
						<td>{L.intercept}</td>
						<td class="num">{fmtW(fitted.intercept ?? 0, 2)}</td>
					</tr>
				</tbody>
			{/if}
		</table>
	</div>
{/snippet}

<div class="field">
	<span class="label">{t(lang, 'fit.mode')}</span>
	<SegmentedControl label={t(lang, 'fit.mode')} options={modeOptions} bind:value={mode} />
</div>

<fieldset class="features">
	<legend>{L.features}</legend>
	{#each HONEST as id (id)}
		<label>
			<input type="checkbox" value={id} bind:group={selected} />
			<span>{L.f[id]}</span>
		</label>
	{/each}
</fieldset>
{#if mode === 'model'}
	<PlayControls {stepper} />
{/if}
<div class="buttons">
	<Button onclick={reset}>{t(lang, 'controls.reset')}</Button>
</div>
<p class="note">{windows}</p>

<div class="main">
	<div class="plot" bind:clientWidth={boxWidth}>
		<Chart label={L.chart} height={chartHeight}>
			{#snippet children({ innerWidth, innerHeight })}
				{@const x = scaleLinear()
					.domain([X_FROM, N - 1])
					.range([0, innerWidth])}
				{@const sy = scaleLinear().domain([yLo, yHi]).range([innerHeight, 0]).clamp(true)}
				<rect
					class="win test"
					x={x(TEST_FROM)}
					y="0"
					width={x(N - 1) - x(TEST_FROM)}
					height={innerHeight}
				/>
				<text class="winlabel" x={x(TEST_FROM) + 4} y="12">{L.test}</text>
				<AxisY scale={sy} {innerWidth} label={L.yAxis} grid ticks={5} />
				<AxisX scale={x} {innerHeight} tickValues={ticks} format={dateShort} />
				<RuleX value={TEST_FROM} xScale={x} {innerHeight} dashed={false} />
				<Line points={actualPoints} xScale={x} yScale={sy} color="var(--series-1)" width={2} />
				{#if mode === 'manual'}
					<Line
						points={points(res.recF, TEST_FROM)}
						xScale={x}
						yScale={sy}
						color="var(--series-3)"
						width={2.5}
					/>
				{:else}
					<Line
						points={points(res.recF, TEST_FROM)}
						xScale={x}
						yScale={sy}
						color="var(--series-3)"
						dashed
						width={2}
					/>
					<Line
						points={points(res.dirF.slice(0, h), TEST_FROM)}
						xScale={x}
						yScale={sy}
						color="var(--series-2)"
						width={2.5}
					/>
					{#if h > 0}
						<circle
							class="cur"
							cx={x(TEST_FROM + h - 1)}
							cy={sy(res.dirF[h - 1])}
							r="5"
							aria-hidden="true"
						/>
					{/if}
				{/if}
			{/snippet}
		</Chart>
		<Legend items={legendItems} />

		<h4 class="htitle">{L.hTitle}</h4>
		<Chart label={L.hChart} height={190} margin={{ top: 10, right: 12, bottom: 42, left: 44 }}>
			{#snippet children({ innerWidth, innerHeight })}
				{@const sx = scaleLinear().domain([1, HORIZON]).range([0, innerWidth])}
				{@const top = Math.max(...res.back.recursive, ...res.back.direct)}
				{@const sy = scaleLinear()
					.domain([0, top * 1.1])
					.range([innerHeight, 0])}
				{@const hs = (v: number[]) => v.map((e, i) => ({ x: i + 1, y: e }))}
				<AxisY scale={sy} {innerWidth} ticks={4} format={(v) => fmt(lang, v, 0)} grid />
				<AxisX scale={sx} {innerHeight} tickValues={[1, 7, 14, 21, 28]} label={L.hAxis} />
				<Line
					points={hs(res.back.recursive)}
					xScale={sx}
					yScale={sy}
					color="var(--series-3)"
					width={2}
					dashed={mode === 'model'}
				/>
				{#if mode === 'model'}
					<Line
						points={hs(res.back.direct.slice(0, h))}
						xScale={sx}
						yScale={sy}
						color="var(--series-2)"
						width={2.5}
					/>
					{#if h > 0}
						<circle
							class="cur"
							cx={sx(h)}
							cy={sy(res.back.direct[h - 1])}
							r="4"
							aria-hidden="true"
						/>
					{/if}
				{/if}
			{/snippet}
		</Chart>
		<p class="note">
			{fill(L.hNote, {
				n: res.back.origins,
				r: fmt2(avg(res.back.recursive)),
				d: fmt2(avg(res.back.direct))
			})}
		</p>
	</div>

	<div class="readout">
		{#if mode === 'model' && h === 0}
			<p class="step" role="status">{L.start}</p>
		{:else}
			<Scoreboard
				metric={L.metric}
				yours={board.yours}
				best={board.best}
				bestLabel={board.bestLabel}
				yoursLabel={board.yoursLabel}
				yoursColor={board.yoursColor}
				showGap={false}
				matchedText=""
				format={fmt2}
			/>
			<p class="note">{mode === 'manual' ? L.unit : fill(L.unitSoFar, { h })}</p>
		{/if}
		{#if mode === 'manual'}
			{#if lag1Weight !== null}
				<p class="note">
					{fill(L.lagShare, {
						w: fmt(lang, lag1Weight, 2),
						p: `${fmt(lang, Math.abs(lag1Weight) ** HORIZON * 100, 1)} %`
					})}
				</p>
			{/if}
			{@render weights(res.rec, L.tableYours)}
		{:else if h > 0}
			<p class="step" role="status">
				{fill(L.step, { h, date: dateLong(TEST_FROM + h - 1), last: dateLong(TEST_FROM - 1) })}
			</p>
			<p class="note">{fill(L.stepNote, { h })}</p>
			{@render weights(res.dir[h - 1], fill(L.tableDirect, { h }))}
		{/if}
	</div>
</div>

<style>
	.field {
		display: grid;
		gap: 0.25rem;
		justify-items: start;
	}
	.label {
		font-size: 0.9rem;
		color: var(--ink-2);
	}
	.features {
		border: 1px solid var(--border);
		border-radius: 8px;
		margin: 0;
		padding: 0.5rem 0.9rem 0.7rem;
		display: grid;
		grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
		gap: 0.35rem 1.2rem;
	}
	.features legend {
		font-size: 0.9rem;
		color: var(--ink-2);
		padding: 0 0.3rem;
	}
	.features label {
		display: flex;
		gap: 0.5rem;
		align-items: center;
		cursor: pointer;
		font-size: 0.95rem;
		color: var(--ink);
	}
	.features input {
		accent-color: var(--accent);
		width: 1.05rem;
		height: 1.05rem;
		flex: none;
	}
	.buttons {
		display: flex;
		flex-wrap: wrap;
		gap: 0.4rem;
	}
	.main {
		display: grid;
		grid-template-columns: minmax(0, 1.5fr) minmax(240px, 1fr);
		gap: 1rem 1.5rem;
		align-items: start;
	}
	.plot {
		min-width: 0;
	}
	.htitle {
		margin: 1rem 0 0.2rem;
		font-size: 0.95rem;
		font-weight: 600;
	}
	.win.test {
		fill: color-mix(in srgb, var(--ink) 9%, transparent);
	}
	.winlabel {
		font-size: 11px;
		fill: var(--ink-2);
	}
	.cur {
		fill: var(--series-2);
		stroke: var(--surface);
		stroke-width: 1.5;
	}
	.readout {
		background: var(--surface-2);
		border-radius: 8px;
		padding: 0.8rem 1rem;
		display: grid;
		gap: 0.5rem;
		min-width: 0;
	}
	.note {
		font-size: 0.85rem;
		color: var(--ink-2);
		margin: 0;
	}
	.step {
		margin: 0;
		font-weight: 600;
	}
	.tablewrap {
		overflow-x: auto;
	}
	table {
		width: 100%;
		border-collapse: collapse;
		font-size: 0.85rem;
	}
	caption {
		text-align: left;
		color: var(--ink-2);
		padding-bottom: 0.2rem;
	}
	th,
	td {
		padding: 0.15rem 0.3rem;
		text-align: left;
		border-bottom: 1px solid var(--border);
	}
	.num {
		text-align: right;
	}
	@media (max-width: 720px) {
		.main {
			grid-template-columns: minmax(0, 1fr);
		}
	}
</style>

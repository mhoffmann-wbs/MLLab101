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
	import PythonPanel from '#lib/python/PythonPanel.svelte';
	import { python } from './python.ts';
	import DirectForecast from './DirectForecast.svelte';
	import {
		FEATURE_IDS,
		HORIZON,
		LEAKY,
		fitModel,
		forecast,
		greedySearch,
		oneStep,
		seasonalNaiveMae,
		specOf,
		type FeatureId,
		type Fitted,
		type ModelKind,
		type SearchState
	} from './search.ts';

	const START = zooVisitors[0].date;
	const y = zooVisitors.map((d) => d.y);
	const N = y.length;
	/** Windows: train [0, VAL_FROM), validation [VAL_FROM, TEST_FROM), test [TEST_FROM, N). */
	const TEST_FROM = N - HORIZON;
	const VAL_FROM = TEST_FROM - HORIZON;
	/** Days shown in the plot. */
	const SHOWN = 96;
	const X_FROM = N - SHOWN;
	const DEFAULT: FeatureId[] = ['lag1', 'lag7'];
	const testActual = y.slice(TEST_FROM);
	const naiveMae = seasonalNaiveMae(y, TEST_FROM, N);
	const trainMin = Math.min(...y.slice(0, TEST_FROM));
	const trainMax = Math.max(...y.slice(0, TEST_FROM));
	const yLo = Math.floor(Math.min(...y.slice(X_FROM)) - 6);
	const yHi = Math.ceil(Math.max(...y.slice(X_FROM)) + 6);

	const text = {
		en: {
			recursiveEx: 'Recursive',
			directEx: 'Direct (one model per day)',
			scenarioRec:
				'Daily zoo visitors. One model predicts tomorrow; for 28 days its predictions are fed back as lags.',
			scenarioDir:
				'The same zoo series. 28 linear models, one for each day ahead, all reading only the known past.',
			model: 'Model',
			linear: 'Linear regression',
			tree: 'Regression tree',
			features: 'Features for tomorrow’s value',
			f: {
				lag1: 'lag 1 (yesterday)',
				lag7: 'lag 7 (a week ago)',
				lag14: 'lag 14',
				roll7: 'mean of the last 7 days',
				roll28: 'mean of the last 28 days',
				dayOfWeek: 'day of week (0–6)',
				weekend: 'weekend (0/1)',
				month: 'month (1–12)',
				roll2Leaky: 'mean of today and yesterday (trap)'
			} as Record<FeatureId, string>,
			windows: 'Train: {a} to {b} · validation: {c} to {d} · test: {e} to {f}',
			chart:
				'Line chart of the last 96 days of zoo visitors with the 28-day test window, the recursive forecast and the forecast of the algorithm.',
			yAxis: 'Visitors (hundreds)',
			legActual: 'actual visitors',
			legYours: 'your forecast (recursive)',
			legOne: 'one-step check on known data',
			legAlgo: 'algorithm (recursive)',
			validation: 'validation',
			test: 'test',
			metric: 'Test MAE',
			unit: 'Mean absolute error over the 28 test days, in hundreds of visitors.',
			naive: 'Seasonal naive (m = 7)',
			oneStepMae: 'One-step check, true previous values: MAE {v}',
			naiveLine: 'Seasonal naive (repeat the last week): MAE {v}',
			algoChose: 'The algorithm chose: {list}.',
			algoHint: 'Switch to Algorithm to let it choose the features.',
			leakWarn:
				'This feature contains today’s value. The one-step check looks almost perfect, but a real forecast does not know today’s value yet, so it cannot be computed. There is no forecast line and no score.',
			none: 'no features (training mean)',
			tableTitle: 'What the model uses',
			feature: 'Feature',
			coef: 'Weight',
			intercept: 'intercept',
			splits: 'Splits',
			noFeatures: 'No features: the forecast is the mean of the training days.',
			treeNote:
				'A tree predicts averages of days it has seen: its forecast stays between {lo} and {hi}, the range of the training days.',
			searching: 'Searching the features …',
			stepStart: 'Start: no features. The forecast is the training mean.',
			stepAdd: 'Added {f}: it lowers the validation MAE the most.',
			stepStop: 'Stop: none of the remaining features lowers the validation MAE.',
			tried: 'Candidates tried (validation MAE)',
			chosen: 'chosen',
			valChart: 'Line chart of the validation MAE after each step of the feature search.',
			valTitle: 'Validation MAE per step',
			stepAxis: 'step',
			chosenSoFar: 'Chosen so far',
			algoNote:
				'The test MAE refits the model on train + validation, then forecasts the 28 test days.',
			yoursNote: 'Your feature set: {v}',
			leakyYours: 'Your feature set uses the trap, so it has no honest forecast.'
		},
		de: {
			recursiveEx: 'Rekursiv',
			directEx: 'Direkt (ein Modell pro Tag)',
			scenarioRec:
				'Tägliche Zoobesucher. Ein Modell sagt morgen voraus; für 28 Tage werden seine Vorhersagen als Lags zurückgeführt.',
			scenarioDir:
				'Dieselbe Zoo-Reihe. 28 lineare Modelle, eins für jeden Tag im Voraus, die alle nur die bekannte Vergangenheit lesen.',
			model: 'Modell',
			linear: 'Lineare Regression',
			tree: 'Regressionsbaum',
			features: 'Features für den Wert von morgen',
			f: {
				lag1: 'Lag 1 (gestern)',
				lag7: 'Lag 7 (vor einer Woche)',
				lag14: 'Lag 14',
				roll7: 'Mittel der letzten 7 Tage',
				roll28: 'Mittel der letzten 28 Tage',
				dayOfWeek: 'Wochentag (0–6)',
				weekend: 'Wochenende (0/1)',
				month: 'Monat (1–12)',
				roll2Leaky: 'Mittel von heute und gestern (Falle)'
			} as Record<FeatureId, string>,
			windows: 'Training: {a} bis {b} · Validierung: {c} bis {d} · Test: {e} bis {f}',
			chart:
				'Liniendiagramm der letzten 96 Tage mit Zoobesuchern, dem 28-tägigen Testfenster, der rekursiven Prognose und der Prognose des Algorithmus.',
			yAxis: 'Besucher (Hunderter)',
			legActual: 'tatsächliche Besucher',
			legYours: 'deine Prognose (rekursiv)',
			legOne: 'Einschritt-Check auf bekannten Daten',
			legAlgo: 'Algorithmus (rekursiv)',
			validation: 'Validierung',
			test: 'Test',
			metric: 'Test-MAE',
			unit: 'Mittlerer absoluter Fehler über die 28 Testtage, in Hundertern von Besuchern.',
			naive: 'Saisonal naiv (m = 7)',
			oneStepMae: 'Einschritt-Check mit echten Vortagen: MAE {v}',
			naiveLine: 'Saisonal naiv (letzte Woche wiederholen): MAE {v}',
			algoChose: 'Der Algorithmus wählte: {list}.',
			algoHint: 'Wechsle zu Algorithmus, damit er die Features auswählt.',
			leakWarn:
				'Dieses Feature enthält den Wert von heute. Der Einschritt-Check sieht fast perfekt aus, aber eine echte Prognose kennt den heutigen Wert noch nicht und kann ihn nicht verwenden. Deshalb gibt es keine Prognoselinie und keinen Score.',
			none: 'keine Features (Trainingsmittel)',
			tableTitle: 'Was das Modell nutzt',
			feature: 'Feature',
			coef: 'Gewicht',
			intercept: 'Achsenabschnitt',
			splits: 'Splits',
			noFeatures: 'Keine Features: Die Prognose ist der Mittelwert der Trainingstage.',
			treeNote:
				'Ein Baum sagt Mittelwerte von Tagen voraus, die er gesehen hat: Seine Prognose bleibt zwischen {lo} und {hi}, dem Bereich der Trainingstage.',
			searching: 'Features werden gesucht …',
			stepStart: 'Start: keine Features. Die Prognose ist das Trainingsmittel.',
			stepAdd: '{f} hinzugefügt: Es senkt den Validierungs-MAE am stärksten.',
			stepStop: 'Stopp: Keines der übrigen Features senkt den Validierungs-MAE.',
			tried: 'Probierte Kandidaten (Validierungs-MAE)',
			chosen: 'gewählt',
			valChart: 'Liniendiagramm des Validierungs-MAE nach jedem Schritt der Feature-Suche.',
			valTitle: 'Validierungs-MAE pro Schritt',
			stepAxis: 'Schritt',
			chosenSoFar: 'Bisher gewählt',
			algoNote:
				'Der Test-MAE passt das Modell neu auf Training + Validierung an und prognostiziert dann die 28 Testtage.',
			yoursNote: 'Dein Feature-Set: {v}',
			leakyYours: 'Dein Feature-Set nutzt die Falle und hat daher keine ehrliche Prognose.'
		}
	};

	const lang = $derived(currentLang());
	const L = $derived(text[lang]);
	const fill = (s: string, vars: Record<string, string | number>) =>
		s.replace(/\{(\w+)\}/g, (_, k) => String(vars[k]));

	let example = $state<'recursive' | 'direct'>('recursive');
	let directCode = $state('');
	const exampleOptions = $derived([
		{ value: 'recursive' as const, label: L.recursiveEx },
		{ value: 'direct' as const, label: L.directEx }
	]);
	let model = $state<ModelKind>('linear');
	let mode = $state<'manual' | 'model'>('manual');
	let selected = $state<FeatureId[]>([...DEFAULT]);
	let searches = $state<Partial<Record<ModelKind, SearchState[]>>>({});
	const stepper = new Stepper({ interval: 900 });
	$effect(() => () => stepper.pause());

	const spec = $derived(specOf(selected));
	const leaky = $derived(selected.includes(LEAKY));
	const yours = $derived.by(() => {
		const fitted = fitModel(model, spec, y, START, TEST_FROM);
		const rec = forecast(fitted, spec, y, START, TEST_FROM, HORIZON);
		const one = oneStep(fitted, spec, y, START, TEST_FROM, N);
		return {
			fitted,
			rec,
			one,
			recMae: rec ? mae(testActual, rec) : null,
			oneMae: mae(testActual, one)
		};
	});

	// The search runs once per model, when Algorithm mode is first opened.
	const search = $derived(searches[model]);
	const searching = $derived(mode === 'model' && !search);
	$effect(() => {
		if (mode !== 'model' || search) return;
		const kind = model;
		const id = setTimeout(() => {
			searches[kind] = greedySearch(kind, y, START, VAL_FROM, TEST_FROM, N);
		}, 40);
		return () => clearTimeout(id);
	});
	$effect(() => {
		const s = search;
		if (s) untrack(() => stepper.load(s.length));
	});

	const cur = $derived(search?.[Math.min(stepper.index, (search?.length ?? 1) - 1)]);
	const final = $derived(search?.[search.length - 1]);
	const algo = $derived.by(() => {
		if (!cur) return null;
		const sp = specOf(cur.features);
		const fitted = fitModel(model, sp, y, START, TEST_FROM);
		return { fitted, rec: forecast(fitted, sp, y, START, TEST_FROM, HORIZON)! };
	});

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
			b: dateLong(VAL_FROM - 1),
			c: dateLong(VAL_FROM),
			d: dateLong(TEST_FROM - 1),
			e: dateLong(TEST_FROM),
			f: dateLong(N - 1)
		})
	);
	const names = (ids: FeatureId[]) => (ids.length ? ids.map((id) => L.f[id]).join(', ') : L.none);

	let boxWidth = $state(0);
	const chartHeight = $derived(Math.round(Math.min(Math.max(boxWidth * 0.55, 260), 360)));
	const modeOptions = $derived([
		{ value: 'manual' as const, label: t(lang, 'fit.manual') },
		{ value: 'model' as const, label: t(lang, 'fit.model') }
	]);
	const modelOptions = $derived([
		{ value: 'linear' as const, label: L.linear },
		{ value: 'tree' as const, label: L.tree }
	]);
	const legendItems = $derived(
		mode === 'manual'
			? [
					{ label: L.legActual, color: 'var(--series-1)' },
					...(leaky ? [] : [{ label: L.legYours, color: 'var(--series-3)' }]),
					{ label: L.legOne, color: 'var(--ink-2)', dashed: true }
				]
			: [
					{ label: L.legActual, color: 'var(--series-1)' },
					{ label: L.legAlgo, color: 'var(--series-2)' },
					...(leaky ? [] : [{ label: L.legYours, color: 'var(--series-3)', dashed: true }])
				]
	);

	const fmt2 = (v: number) => fmt(lang, v, 2);
	const fmtW = (v: number, d: number) => fmt(lang, Math.abs(v) < 0.5 * 10 ** -d ? 0 : v, d);
	const points = (vals: number[], from: number) => vals.map((v, i) => ({ x: from + i, y: v }));
	const actualPoints = points(y.slice(X_FROM), X_FROM);

	// Scoreboard
	const board = $derived.by(() => {
		if (mode === 'manual') {
			return {
				yours: yours.recMae,
				best: final?.testMae ?? naiveMae,
				bestLabel: final ? t(lang, 'fit.model') : L.naive,
				yoursLabel: undefined,
				yoursColor: undefined
			};
		}
		return {
			yours: cur?.testMae ?? null,
			best: naiveMae,
			bestLabel: L.naive,
			yoursLabel: t(lang, 'fit.current'),
			yoursColor: 'var(--series-2)'
		};
	});

	function reset() {
		stepper.pause();
		selected = [...DEFAULT];
		model = 'linear';
		mode = 'manual';
		stepper.seek(0);
	}
	function setExample(next: 'recursive' | 'direct') {
		if (next === example) return;
		reset();
		example = next;
	}
</script>

{#snippet featureTable(fitted: Fitted)}
	<div class="tablewrap">
		<table class="tabular">
			<caption>{L.tableTitle}</caption>
			{#if !fitted.names.length}
				<tbody><tr><td>{L.noFeatures}</td></tr></tbody>
			{:else}
				<thead>
					<tr>
						<th scope="col">{L.feature}</th>
						<th scope="col" class="num">{fitted.coef ? L.coef : L.splits}</th>
					</tr>
				</thead>
				<tbody>
					{#each fitted.names as name, i (name)}
						<tr>
							<td>{L.f[name as FeatureId]}</td>
							<td class="num">
								{fitted.coef ? fmtW(fitted.coef[i], 3) : fitted.splits![i]}
							</td>
						</tr>
					{/each}
					{#if fitted.coef}
						<tr>
							<td>{L.intercept}</td>
							<td class="num">{fmtW(fitted.intercept ?? 0, 2)}</td>
						</tr>
					{/if}
				</tbody>
			{/if}
		</table>
	</div>
{/snippet}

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
		<p class="note scenario">{example === 'direct' ? L.scenarioDir : L.scenarioRec}</p>
	</div>
	{#if example === 'direct'}
		<DirectForecast bind:code={directCode} />
	{:else}
		<div class="controls">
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
			<fieldset class="features">
				<legend>{L.features}</legend>
				{#each FEATURE_IDS as id (id)}
					<label class:trap={id === LEAKY}>
						<input type="checkbox" value={id} bind:group={selected} />
						<span>{L.f[id]}</span>
					</label>
				{/each}
			</fieldset>
		{:else}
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
							class="win"
							x={x(VAL_FROM)}
							y="0"
							width={x(TEST_FROM) - x(VAL_FROM)}
							height={innerHeight}
						/>
						<rect
							class="win test"
							x={x(TEST_FROM)}
							y="0"
							width={x(N - 1) - x(TEST_FROM)}
							height={innerHeight}
						/>
						<text class="winlabel" x={x(VAL_FROM) + 4} y="12">{L.validation}</text>
						<text class="winlabel" x={x(TEST_FROM) + 4} y="12">{L.test}</text>
						<AxisY scale={sy} {innerWidth} label={L.yAxis} grid ticks={5} />
						<AxisX scale={x} {innerHeight} tickValues={ticks} format={dateShort} />
						<RuleX value={TEST_FROM} xScale={x} {innerHeight} dashed={false} />
						<Line points={actualPoints} xScale={x} yScale={sy} color="var(--series-1)" width={2} />
						{#if mode === 'manual'}
							<Line
								points={points(yours.one, TEST_FROM)}
								xScale={x}
								yScale={sy}
								color="var(--ink-2)"
								dashed
								width={2}
							/>
							{#if yours.rec}
								<Line
									points={points(yours.rec, TEST_FROM)}
									xScale={x}
									yScale={sy}
									color="var(--series-3)"
									width={2.5}
								/>
							{/if}
						{:else}
							{#if yours.rec}
								<Line
									points={points(yours.rec, TEST_FROM)}
									xScale={x}
									yScale={sy}
									color="var(--series-3)"
									dashed
									width={2}
								/>
							{/if}
							{#if algo}
								<Line
									points={points(algo.rec, TEST_FROM)}
									xScale={x}
									yScale={sy}
									color="var(--series-2)"
									width={2.5}
								/>
							{/if}
						{/if}
					{/snippet}
				</Chart>
				<Legend items={legendItems} />
				{#if mode === 'manual' && leaky}
					<p class="warn" role="alert">{L.leakWarn}</p>
				{/if}
			</div>

			<div class="readout">
				{#if searching}
					<p class="note" role="status">{L.searching}</p>
				{:else if board.yours === null}
					<p class="note">{mode === 'manual' ? L.leakyYours : ''}</p>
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
				{/if}
				<p class="note">{L.unit}</p>

				{#if mode === 'manual'}
					<p class="note tabular">{fill(L.oneStepMae, { v: fmt2(yours.oneMae) })}</p>
					<p class="note tabular">{fill(L.naiveLine, { v: fmt2(naiveMae) })}</p>
					<p class="note">
						{final ? fill(L.algoChose, { list: names(final.features) }) : L.algoHint}
					</p>
					{@render featureTable(yours.fitted)}
				{:else if cur}
					<p class="step" role="status">
						{#if cur.stopped}
							{L.stepStop}
						{:else if cur.added}
							{fill(L.stepAdd, { f: L.f[cur.added] })}
						{:else}
							{L.stepStart}
						{/if}
					</p>
					<p class="note"><strong>{L.chosenSoFar}:</strong> {names(cur.features)}</p>
					{#if cur.tried.length}
						<div class="tablewrap">
							<table class="tabular">
								<caption>{L.tried}</caption>
								<tbody>
									{#each cur.tried as c, i (c.id)}
										<tr class:pick={i === 0 && !cur.stopped}>
											<td>{L.f[c.id]}</td>
											<td class="num">
												{fmt2(c.mae)}{i === 0 && !cur.stopped ? ` ✓ ${L.chosen}` : ''}
											</td>
										</tr>
									{/each}
								</tbody>
							</table>
						</div>
					{/if}
					<Chart
						label={L.valChart}
						height={150}
						margin={{ top: 8, right: 12, bottom: 32, left: 40 }}
					>
						{#snippet children({ innerWidth, innerHeight })}
							{@const vals = search!.map((s) => s.validationMae)}
							{@const sx = scaleLinear()
								.domain([0, Math.max(1, search!.length - 1)])
								.range([0, innerWidth])}
							{@const sy = scaleLinear()
								.domain([0, Math.max(...vals) * 1.1])
								.range([innerHeight, 0])}
							<AxisY scale={sy} {innerWidth} ticks={3} format={(v) => fmt(lang, v, 0)} grid />
							<AxisX
								scale={sx}
								{innerHeight}
								tickValues={vals.map((_, i) => i)}
								label={L.stepAxis}
							/>
							<Line
								points={vals.slice(0, stepper.index + 1).map((v, i) => ({ x: i, y: v }))}
								xScale={sx}
								yScale={sy}
								color="var(--series-2)"
							/>
							{#each vals.slice(0, stepper.index + 1) as v, i (i)}
								<circle class="valdot" cx={sx(i)} cy={sy(v)} r="4" />
							{/each}
						{/snippet}
					</Chart>
					<p class="note">{L.valTitle}</p>
					<p class="note">{L.algoNote}</p>
					<p class="note">
						{yours.recMae === null
							? L.leakyYours
							: fill(L.yoursNote, { v: `${names(selected)} (MAE ${fmt2(yours.recMae)})` })}
					</p>
					{#if algo}{@render featureTable(algo.fitted)}{/if}
				{/if}
				{#if model === 'tree'}
					<p class="note">
						{fill(L.treeNote, { lo: fmt(lang, trainMin, 0), hi: fmt(lang, trainMax, 0) })}
					</p>
				{/if}
			</div>
		</div>
	{/if}
</div>

<PythonPanel
	code={example === 'direct'
		? directCode
		: python({
				values: y,
				start: START,
				model,
				features: mode === 'model' && cur ? cur.features : selected,
				horizon: HORIZON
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
		display: flex;
		flex-wrap: wrap;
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
	.features label.trap span {
		text-decoration: underline wavy var(--critical);
		text-underline-offset: 3px;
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
	.win {
		fill: color-mix(in srgb, var(--ink) 4%, transparent);
	}
	.win.test {
		fill: color-mix(in srgb, var(--ink) 9%, transparent);
	}
	.winlabel {
		font-size: 11px;
		fill: var(--ink-2);
	}
	.valdot {
		fill: var(--series-2);
		stroke: var(--surface);
		stroke-width: 1;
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
	.warn {
		margin: 0.5rem 0 0;
		padding: 0.6rem 0.8rem;
		font-size: 0.9rem;
		border-left: 4px solid var(--critical);
		background: color-mix(in srgb, var(--critical) 14%, transparent);
		border-radius: 4px;
		color: var(--ink);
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
	tr.pick td {
		font-weight: 700;
		color: var(--series-2-ink);
	}
	@media (max-width: 720px) {
		.main {
			grid-template-columns: minmax(0, 1fr);
		}
	}
</style>

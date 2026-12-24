<script lang="ts">
	import { scaleLinear } from 'd3';
	import { currentLang, fmt, t } from '#lib/i18n/index.ts';
	import {
		additiveComponents,
		additiveMse,
		additivePredict,
		fitAdditive,
		fromAmplitude,
		trendFromKnots,
		type AdditiveParams,
		type AdditiveSpec
	} from '#lib/ml/additive.ts';
	import { zooVisitors, ZOO_CHANGEPOINTS } from '#lib/data/series.ts';
	import { DEFAULT_HOLIDAYS } from '#lib/data/synthetic.ts';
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
	import AutoChangepoints from './AutoChangepoints.svelte';
	import { python } from './python.ts';

	const START = '2023-01-01';
	const ys = zooVisitors.map((d) => d.y);
	const DAYS = ys.length;
	const LAST = DAYS - 1;
	const FORECAST = 90;
	const MIN_GAP = 30;
	const MAX_CHANGEPOINTS = 4;
	const MAX_TERMS = 3;
	const HOLS = DEFAULT_HOLIDAYS.map(({ month, day }) => ({ month, day }));
	const TRUE_CPS = ZOO_CHANGEPOINTS.map((c) => c.day);
	const yMin = Math.min(...ys);
	const yMax = Math.max(...ys);
	const Y_DOMAIN: [number, number] = [
		Math.floor(yMin / 10) * 10 - 10,
		Math.ceil(yMax / 10) * 10 + 10
	];
	const mean = Math.round(ys.reduce((s, v) => s + v, 0) / DAYS);
	const YEARLY_MAX = 30;
	const WEEKLY_MAX = 15;
	const HOL_RANGE = [-60, 30] as const;
	const allDays = Array.from({ length: DAYS }, (_, d) => d);

	interface Term {
		amp: number;
		phase: number;
	}
	interface Step {
		spec: AdditiveSpec;
		params: AdditiveParams;
		mse: number;
	}

	const text = {
		en: {
			exHand: 'Changepoints by hand',
			exAuto: 'Automatic changepoints',
			scenarioHand: 'Three years of daily zoo visitors. You choose the changepoints.',
			scenarioAuto:
				'The same zoo, the last 90 days held out. 25 candidate changepoints, and a penalty decides which ones stay.',
			stepNames: ['Trend', '+ yearly season', '+ weekly season', '+ holidays'],
			trend: 'Trend',
			trendHint:
				'Drag the round knots of the line. The first and last knot only move up and down; every knot in between is a changepoint.',
			addCp: 'Add changepoint',
			removeCp: 'Remove changepoint',
			cpCount: '{n} of {m} changepoints',
			yearly: 'Yearly season',
			weekly: 'Weekly season',
			addTerm: 'Add term',
			removeTerm: 'Remove term',
			termCount: '{n} of {m} terms',
			noTerms: 'No terms yet: this part is still zero.',
			amp: 'Term {k}: amplitude',
			phase: 'Term {k}: phase',
			holidays: 'Holidays',
			holEffect: '{name}: effect',
			unitHundreds: 'hundreds of visitors',
			algoYearly: 'Yearly terms',
			algoWeekly: 'Weekly terms',
			stepLabel: 'Shown: {s}',
			xAxis: 'Date',
			yAxis: 'Visitors per day (hundreds)',
			chart:
				'Scatter plot of daily zoo visitors over three years with your model as a line and, after fitting, the algorithm’s model and a 90-day forecast.',
			knot: 'Trend knot at {d}, level {y} hundred',
			legData: 'daily visitors',
			legYours: 'your model',
			legModel: 'algorithm',
			finalFit: 'Algorithm, all parts',
			legForecast: 'forecast',
			pTrend: 'Trend',
			pYearly: 'Yearly season (over one year)',
			pWeekly: 'Weekly season (over one week)',
			pHolidays: 'Holiday effects',
			chTrend: 'Line chart of the trend component.',
			chYearly: 'Line chart of the yearly seasonal component over one year.',
			chWeekly: 'Chart of the weekly seasonal component for each day of the week.',
			chHolidays: 'Bar chart of the effect of each holiday.',
			fitNote:
				'The algorithm’s score uses your changepoint days, your number of yearly and weekly terms and both holidays, and sets all the numbers by least squares.',
			trueNote:
				'With the true changepoint days (day 400 and day 800) and the same number of terms it would reach {m}.',
			yourNow: 'Your model: {m}',
			forecastNote:
				'The forecast (dashed) continues the last trend slope. Trends rarely keep going like that for ever, and no data says when they will bend.',
			run: 'Let the algorithm fit',
			restart: 'Fit again with your changepoints',
			mseNote: 'MSE in (hundreds)²; √MSE is the typical daily miss: about {r} hundred.',
			weekdayNote: 'Day of the week'
		},
		de: {
			exHand: 'Changepoints von Hand',
			exAuto: 'Automatische Changepoints',
			scenarioHand: 'Drei Jahre tägliche Zoobesucher. Du wählst die Changepoints.',
			scenarioAuto:
				'Derselbe Zoo, die letzten 90 Tage zurückgehalten. 25 Kandidaten-Changepoints, und eine Strafe entscheidet, welche bleiben.',
			stepNames: ['Trend', '+ Jahressaison', '+ Wochensaison', '+ Feiertage'],
			trend: 'Trend',
			trendHint:
				'Zieh die runden Knoten der Linie. Der erste und der letzte Knoten bewegen sich nur nach oben und unten; jeder Knoten dazwischen ist ein Changepoint.',
			addCp: 'Changepoint hinzufügen',
			removeCp: 'Changepoint entfernen',
			cpCount: '{n} von {m} Changepoints',
			yearly: 'Jahressaison',
			weekly: 'Wochensaison',
			addTerm: 'Term hinzufügen',
			removeTerm: 'Term entfernen',
			termCount: '{n} von {m} Termen',
			noTerms: 'Noch kein Term: Dieser Teil ist noch null.',
			amp: 'Term {k}: Amplitude',
			phase: 'Term {k}: Phase',
			holidays: 'Feiertage',
			holEffect: '{name}: Effekt',
			unitHundreds: 'Hundert Besucher',
			algoYearly: 'Jahres-Terme',
			algoWeekly: 'Wochen-Terme',
			stepLabel: 'Angezeigt: {s}',
			xAxis: 'Datum',
			yAxis: 'Besucher pro Tag (Hunderter)',
			chart:
				'Streudiagramm der täglichen Zoobesucher über drei Jahre mit deinem Modell als Linie und nach dem Anpassen dem Modell des Algorithmus und einer 90-Tage-Prognose.',
			knot: 'Trendknoten am {d}, Niveau {y} Hundert',
			legData: 'tägliche Besucher',
			legYours: 'dein Modell',
			legModel: 'Algorithmus',
			finalFit: 'Algorithmus, alle Teile',
			legForecast: 'Prognose',
			pTrend: 'Trend',
			pYearly: 'Jahressaison (über ein Jahr)',
			pWeekly: 'Wochensaison (über eine Woche)',
			pHolidays: 'Feiertagseffekte',
			chTrend: 'Liniendiagramm der Trendkomponente.',
			chYearly: 'Liniendiagramm der jährlichen Saisonkomponente über ein Jahr.',
			chWeekly: 'Diagramm der wöchentlichen Saisonkomponente für jeden Wochentag.',
			chHolidays: 'Balkendiagramm des Effekts jedes Feiertags.',
			fitNote:
				'Der Wert des Algorithmus verwendet deine Changepoint-Tage, deine Anzahl an Jahres- und Wochen-Termen und beide Feiertage und legt alle Zahlen mit kleinsten Quadraten fest.',
			trueNote:
				'Mit den wahren Changepoint-Tagen (Tag 400 und Tag 800) und gleich vielen Termen käme er auf {m}.',
			yourNow: 'Dein Modell: {m}',
			forecastNote:
				'Die Prognose (gestrichelt) setzt die letzte Trendsteigung fort. Ein Trend geht selten ewig so weiter, und keine Daten verraten, wann er abknickt.',
			run: 'Algorithmus anpassen lassen',
			restart: 'Mit deinen Changepoints neu anpassen',
			mseNote: 'MSE in (Hundert)²; √MSE ist der typische Tagesfehler: etwa {r} Hundert.',
			weekdayNote: 'Wochentag'
		}
	};

	const lang = $derived(currentLang());
	const L = $derived(text[lang]);
	const fill = (s: string, vars: Record<string, string | number>) =>
		s.replace(/\{(\w+)\}/g, (_, k) => String(vars[k]));
	const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v));

	const dateOf = (d: number) => new Date(Date.parse(`${START}T00:00:00Z`) + d * 86_400_000);
	const fmtDate = (d: number) =>
		dateOf(d).toLocaleDateString(lang === 'de' ? 'de-DE' : 'en-US', {
			year: 'numeric',
			month: 'short',
			day: 'numeric',
			timeZone: 'UTC'
		});
	/** Day indices of 1 January of each year inside [0, max]. */
	const yearStarts = (max: number) =>
		[2023, 2024, 2025, 2026]
			.map((y) => (Date.UTC(y, 0, 1) - Date.parse(`${START}T00:00:00Z`)) / 86_400_000)
			.filter((d) => d <= max);
	const yearOf = (d: number) => String(dateOf(d).getUTCFullYear());
	const monthName = (m: number, style: 'short' | 'narrow') =>
		new Date(Date.UTC(2023, m, 1)).toLocaleDateString(lang === 'de' ? 'de-DE' : 'en-US', {
			month: style,
			timeZone: 'UTC'
		});
	/** Day d = 0 is a Sunday, so day i + 1 is weekday i counted from Monday. */
	const weekdayName = (i: number) =>
		new Date(Date.UTC(2023, 0, 2 + i)).toLocaleDateString(lang === 'de' ? 'de-DE' : 'en-US', {
			weekday: 'short',
			timeZone: 'UTC'
		});

	let example = $state<'hand' | 'auto'>('hand');
	let autoCode = $state('');
	const exampleOptions = $derived([
		{ value: 'hand' as const, label: L.exHand },
		{ value: 'auto' as const, label: L.exAuto }
	]);
	function setExample(next: 'hand' | 'auto') {
		if (next === example) return;
		example = next;
		stepper.pause();
		path = [];
		stepper.load(0, { play: false });
	}
	let mode = $state<'manual' | 'model'>('manual');
	let knots = $state<{ day: number; value: number }[]>([
		{ day: 0, value: mean },
		{ day: LAST, value: mean }
	]);
	const NEW_TERM: Term = { amp: 10, phase: 0 };
	let yearlyTerms = $state<Term[]>([]);
	let weeklyTerms = $state<Term[]>([]);
	let holidayEffects = $state<number[]>(HOLS.map(() => 0));
	let algoYearly = $state(3);
	let algoWeekly = $state(3);
	let path = $state<Step[]>([]);
	const stepper = new Stepper({ interval: 1200 });
	$effect(() => () => stepper.pause());

	// Your model.
	const trend = $derived(trendFromKnots(knots));
	const mySpec = $derived<AdditiveSpec>({
		start: START,
		changepoints: trend.changepoints,
		yearlyOrder: yearlyTerms.length,
		weeklyOrder: weeklyTerms.length,
		holidays: HOLS
	});
	const myParams = $derived<AdditiveParams>({
		intercept: trend.intercept,
		slope: trend.slope,
		deltas: trend.deltas,
		yearly: yearlyTerms.map((k) => fromAmplitude(k.amp, k.phase)),
		weekly: weeklyTerms.map((k) => fromAmplitude(k.amp, k.phase)),
		holidays: holidayEffects
	});
	const myPred = $derived(allDays.map((d) => additivePredict(mySpec, myParams, d)));
	const myMse = $derived(additiveMse(mySpec, myParams, ys));

	// The fit depends only on the changepoint days and the term counts, not on the knot heights:
	// a string key keeps it from being recomputed while you drag a knot up or down.
	const cpKey = $derived(trend.changepoints.join(','));
	const cps = $derived(cpKey ? cpKey.split(',').map(Number) : []);
	const bestSpec = $derived<AdditiveSpec>({
		start: START,
		changepoints: cps,
		yearlyOrder: yearlyTerms.length,
		weeklyOrder: weeklyTerms.length,
		holidays: HOLS
	});
	const bestMse = $derived(additiveMse(bestSpec, fitAdditive(bestSpec, ys), ys));
	const trueSpec = $derived<AdditiveSpec>({ ...bestSpec, changepoints: TRUE_CPS });
	const trueMse = $derived(additiveMse(trueSpec, fitAdditive(trueSpec, ys), ys));

	// Handles of the trend line.
	const handles = $derived<Point[]>(knots.map((k) => ({ x: k.day, y: k.value })));
	function setHandles(next: Point[]) {
		const i = next.findIndex((p, j) => p.x !== knots[j].day || p.y !== knots[j].value);
		if (i < 0) return;
		const edge = i === 0 || i === knots.length - 1;
		const lo = i === 0 ? 0 : knots[i - 1].day + MIN_GAP;
		const hi = i === knots.length - 1 ? LAST : knots[i + 1].day - MIN_GAP;
		const day = edge ? knots[i].day : clamp(Math.round(next[i].x), lo, hi);
		const value = Number(next[i].y.toFixed(1));
		if (day === knots[i].day && value === knots[i].value) return;
		knots = knots.map((k, j) => (j === i ? { day, value } : k));
	}

	const longestGap = $derived(
		knots
			.slice(1)
			.reduce(
				(best, k, i) => (k.day - knots[i].day > best.len ? { i, len: k.day - knots[i].day } : best),
				{ i: 0, len: 0 }
			)
	);
	const canAdd = $derived(knots.length - 2 < MAX_CHANGEPOINTS && longestGap.len >= 2 * MIN_GAP);
	function addChangepoint() {
		if (!canAdd) return;
		const a = knots[longestGap.i];
		const b = knots[longestGap.i + 1];
		const day = Math.round((a.day + b.day) / 2);
		const value = Number(
			(a.value + ((b.value - a.value) * (day - a.day)) / (b.day - a.day)).toFixed(1)
		);
		knots = [...knots.slice(0, longestGap.i + 1), { day, value }, ...knots.slice(longestGap.i + 1)];
	}
	/** Removes the changepoint with the smallest change of slope: the one that matters least. */
	function removeChangepoint() {
		if (knots.length <= 2) return;
		let j = 0;
		trend.deltas.forEach((d, i) => {
			if (Math.abs(d) < Math.abs(trend.deltas[j])) j = i;
		});
		knots = knots.filter((_, i) => i !== j + 1);
	}

	const addTerm = (terms: Term[]) => [...terms, { ...NEW_TERM }];

	function runFit() {
		const spec = (yo: number, wo: number, h: boolean): AdditiveSpec => ({
			start: START,
			changepoints: cps,
			yearlyOrder: yo,
			weeklyOrder: wo,
			holidays: h ? HOLS : []
		});
		const specs = [
			spec(0, 0, false),
			spec(algoYearly, 0, false),
			spec(algoYearly, algoWeekly, false),
			spec(algoYearly, algoWeekly, true)
		];
		path = specs.map((s) => {
			const params = fitAdditive(s, ys);
			return { spec: s, params, mse: additiveMse(s, params, ys) };
		});
		stepper.load(path.length);
	}

	function reset() {
		stepper.pause();
		knots = [
			{ day: 0, value: mean },
			{ day: LAST, value: mean }
		];
		yearlyTerms = [];
		weeklyTerms = [];
		holidayEffects = HOLS.map(() => 0);
		algoYearly = 3;
		algoWeekly = 3;
		path = [];
		stepper.load(0, { play: false });
	}

	const cur = $derived(path.length ? path[stepper.index] : null);
	const final = $derived(path.length ? path[path.length - 1] : null);
	const showForecast = $derived(mode === 'model' && !!cur && stepper.index === path.length - 1);
	const xMax = $derived(mode === 'model' ? LAST + FORECAST : LAST);
	const curPred = $derived(
		cur
			? Array.from({ length: LAST + 1 + (showForecast ? FORECAST : 0) }, (_, d) =>
					additivePredict(cur.spec, cur.params, d)
				)
			: []
	);

	const shownSpec = $derived(mode === 'model' && cur ? cur.spec : mySpec);
	const shownParams = $derived(mode === 'model' && cur ? cur.params : myParams);
	const comp = (spec: AdditiveSpec, p: AdditiveParams, d: number) => additiveComponents(spec, p, d);
	const range = (a: number, b: number, step: number) => {
		const out: number[] = [];
		for (let d = a; d < b; d += step) out.push(d);
		out.push(b);
		return out;
	};
	const trendPts = (spec: AdditiveSpec, p: AdditiveParams, max: number) =>
		range(0, max, 4).map((d) => ({ x: d, y: comp(spec, p, d).trend }));
	const yearlyPts = (spec: AdditiveSpec, p: AdditiveParams) =>
		range(0, 365, 5).map((d) => ({ x: d, y: comp(spec, p, d).yearly }));
	const weeklyPts = (spec: AdditiveSpec, p: AdditiveParams) =>
		Array.from({ length: 7 }, (_, i) => ({ x: i, y: comp(spec, p, i + 1).weekly }));
	const dataPts = zooVisitors.map((d, i) => ({ x: i, y: d.y }));
	const linePts = (vals: number[]) => vals.map((y, x) => ({ x, y }));

	let boxWidth = $state(0);
	const chartHeight = $derived(Math.round(Math.min(Math.max(boxWidth * 0.5, 260), 360)));
	const cid = $props.id();

	const modeOptions = $derived([
		{ value: 'manual' as const, label: t(lang, 'fit.manual') },
		{ value: 'model' as const, label: t(lang, 'fit.model') }
	]);
	const legendItems = $derived([
		{ label: L.legData, color: 'var(--series-1)', kind: 'dot' as const },
		{ label: L.legYours, color: 'var(--series-3)', dashed: mode === 'model' },
		...(mode === 'model' && cur ? [{ label: L.legModel, color: 'var(--series-2)' }] : []),
		...(showForecast ? [{ label: L.legForecast, color: 'var(--series-2)', dashed: true }] : [])
	]);
	const fmtMse = (v: number) => fmt(lang, v, 1);
	const shownMse = $derived(mode === 'model' && cur ? cur.mse : myMse);
	const holName = (i: number) => DEFAULT_HOLIDAYS[i].name[lang];
	const deg = (v: number) => `${Math.round((v * 180) / Math.PI)}°`;
	const panelMargin = { top: 8, right: 10, bottom: 30, left: 44 };
</script>

{#snippet termControls(terms: Term[], setTerms: (v: Term[]) => void, maxAmp: number, name: string)}
	<div class="buttons">
		<Button disabled={terms.length >= MAX_TERMS} onclick={() => setTerms(addTerm(terms))}
			>{L.addTerm}</Button
		>
		<Button disabled={terms.length === 0} onclick={() => setTerms(terms.slice(0, -1))}
			>{L.removeTerm}</Button
		>
	</div>
	<p class="note">{fill(L.termCount, { n: terms.length, m: MAX_TERMS })}</p>
	{#if terms.length === 0}<p class="note">{L.noTerms}</p>{/if}
	{#each terms as term, i (i)}
		<Slider
			label="{name}: {fill(L.amp, { k: i + 1 })}"
			bind:value={term.amp}
			min={0}
			max={maxAmp}
			step={0.5}
			format={(v) => fmt(lang, v, 1)}
		/>
		<Slider
			label="{name}: {fill(L.phase, { k: i + 1 })}"
			bind:value={term.phase}
			min={-3.14}
			max={3.14}
			step={0.05}
			format={deg}
		/>
	{/each}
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
		<p class="note scenario">{example === 'auto' ? L.scenarioAuto : L.scenarioHand}</p>
	</div>
	{#if example === 'auto'}
		<AutoChangepoints bind:code={autoCode} />
	{:else}
		<div class="field">
			<span class="label">{t(lang, 'fit.mode')}</span>
			<SegmentedControl label={t(lang, 'fit.mode')} options={modeOptions} bind:value={mode} />
		</div>

		<div class="main">
			<div class="plot" bind:clientWidth={boxWidth}>
				<Chart label={L.chart} height={chartHeight}>
					{#snippet children({ innerWidth, innerHeight })}
						{@const x = scaleLinear().domain([0, xMax]).range([0, innerWidth])}
						{@const y = scaleLinear().domain(Y_DOMAIN).range([innerHeight, 0])}
						<clipPath id="{cid}-m"><rect width={innerWidth} height={innerHeight} /></clipPath>
						<AxisY scale={y} {innerWidth} label={L.yAxis} grid ticks={5} />
						<AxisX
							scale={x}
							{innerHeight}
							tickValues={yearStarts(xMax)}
							format={yearOf}
							label={L.xAxis}
						/>
						{#if mode === 'model'}
							<rect
								class="future"
								x={x(LAST)}
								width={Math.max(0, innerWidth - x(LAST))}
								height={innerHeight}
							/>
						{/if}
						{#each dataPts as p (p.x)}
							<circle class="pt" cx={x(p.x)} cy={y(p.y)} r="1.8" />
						{/each}
						<g clip-path="url(#{cid}-m)">
							<Line
								points={linePts(myPred)}
								xScale={x}
								yScale={y}
								color="var(--series-3)"
								dashed={mode === 'model'}
								width={mode === 'model' ? 1.5 : 2}
							/>
							{#if mode === 'model' && cur}
								<Line
									points={linePts(curPred.slice(0, DAYS))}
									xScale={x}
									yScale={y}
									color="var(--series-2)"
									width={2}
								/>
								{#if showForecast}
									<Line
										points={linePts(curPred).slice(LAST)}
										xScale={x}
										yScale={y}
										color="var(--series-2)"
										dashed
										width={2}
									/>
								{/if}
							{/if}
						</g>
						{#if mode === 'manual'}
							<DraggablePoints
								bind:points={() => handles, setHandles}
								xScale={x}
								yScale={y}
								{innerWidth}
								{innerHeight}
								stepX={5}
								stepY={0.5}
								radius={8}
								color="var(--series-3)"
								describe={(p) => fill(L.knot, { d: fmtDate(p.x), y: fmt(lang, p.y, 1) })}
							/>
						{/if}
					{/snippet}
				</Chart>
				{#if mode === 'manual'}<p class="hint">{L.trendHint}</p>{/if}
				<Legend items={legendItems} />
			</div>

			<div class="readout">
				<Scoreboard
					metric="MSE"
					yoursLabel={mode === 'model' && cur ? t(lang, 'fit.current') : undefined}
					yoursColor={mode === 'model' && cur ? 'var(--series-2)' : undefined}
					yours={shownMse}
					best={mode === 'model' ? (final?.mse ?? null) : bestMse}
					bestLabel={mode === 'model' ? L.finalFit : undefined}
					matchedText={mode === 'model' ? '' : undefined}
					format={fmtMse}
				/>
				<p class="note">{fill(L.mseNote, { r: fmt(lang, Math.sqrt(shownMse), 1) })}</p>
				{#if mode === 'manual'}
					<p class="note">{L.fitNote}</p>
					<p class="note">{fill(L.trueNote, { m: fmtMse(trueMse) })}</p>
				{:else if cur}
					<p class="note">{fill(L.yourNow, { m: fmtMse(myMse) })}</p>
					{#if showForecast}<p class="note">{L.forecastNote}</p>{/if}
				{/if}
			</div>
		</div>

		{#if mode === 'manual'}
			<div class="controls">
				<fieldset>
					<legend>1 · {L.trend}</legend>
					<div class="buttons">
						<Button disabled={!canAdd} onclick={addChangepoint}>{L.addCp}</Button>
						<Button disabled={knots.length <= 2} onclick={removeChangepoint}>{L.removeCp}</Button>
					</div>
					<p class="note">{fill(L.cpCount, { n: knots.length - 2, m: MAX_CHANGEPOINTS })}</p>
				</fieldset>
				<fieldset>
					<legend>2 · {L.yearly}</legend>
					{@render termControls(yearlyTerms, (v) => (yearlyTerms = v), YEARLY_MAX, L.yearly)}
				</fieldset>
				<fieldset>
					<legend>3 · {L.weekly}</legend>
					{@render termControls(weeklyTerms, (v) => (weeklyTerms = v), WEEKLY_MAX, L.weekly)}
				</fieldset>
				<fieldset>
					<legend>4 · {L.holidays}</legend>
					{#each HOLS.keys() as i (i)}
						<Slider
							label={fill(L.holEffect, { name: holName(i) })}
							bind:value={holidayEffects[i]}
							min={HOL_RANGE[0]}
							max={HOL_RANGE[1]}
							step={1}
							format={(v) => fmt(lang, v, 0)}
						/>
					{/each}
				</fieldset>
			</div>
		{:else}
			<div class="controls">
				<Slider
					label={L.algoYearly}
					bind:value={algoYearly}
					min={0}
					max={MAX_TERMS}
					step={1}
					format={(v) => String(v)}
				/>
				<Slider
					label={L.algoWeekly}
					bind:value={algoWeekly}
					min={0}
					max={MAX_TERMS}
					step={1}
					format={(v) => String(v)}
				/>
				<div class="buttons">
					<Button variant="primary" onclick={runFit}
						>{path.length ? L.restart : t(lang, 'fit.run')}</Button
					>
				</div>
			</div>
			<PlayControls {stepper} />
			{#if cur}<p class="note">
					<strong>{fill(L.stepLabel, { s: L.stepNames[stepper.index] })}</strong>
				</p>{/if}
		{/if}
		<div class="buttons">
			<Button onclick={reset}>{t(lang, 'controls.reset')}</Button>
		</div>

		<div class="panels">
			<div>
				<p class="part-title">{L.pTrend}</p>
				<Chart label={L.chTrend} height={150} margin={panelMargin}>
					{#snippet children({ innerWidth, innerHeight })}
						{@const x = scaleLinear().domain([0, xMax]).range([0, innerWidth])}
						{@const y = scaleLinear().domain(Y_DOMAIN).range([innerHeight, 0])}
						<clipPath id="{cid}-t"><rect width={innerWidth} height={innerHeight} /></clipPath>
						<AxisY scale={y} {innerWidth} ticks={3} grid />
						<AxisX scale={x} {innerHeight} tickValues={yearStarts(xMax)} format={yearOf} />
						<g clip-path="url(#{cid}-t)">
							{#if mode === 'model' && cur}
								<Line
									points={trendPts(mySpec, myParams, LAST)}
									xScale={x}
									yScale={y}
									color="var(--series-3)"
									dashed
								/>
							{/if}
							<Line
								points={trendPts(shownSpec, shownParams, showForecast ? xMax : LAST)}
								xScale={x}
								yScale={y}
								color={mode === 'model' && cur ? 'var(--series-2)' : 'var(--series-3)'}
								width={2}
							/>
						</g>
					{/snippet}
				</Chart>
			</div>
			<div>
				<p class="part-title">{L.pYearly}</p>
				<Chart label={L.chYearly} height={150} margin={panelMargin}>
					{#snippet children({ innerWidth, innerHeight })}
						{@const x = scaleLinear().domain([0, 365]).range([0, innerWidth])}
						{@const y = scaleLinear().domain([-40, 40]).range([innerHeight, 0])}
						<clipPath id="{cid}-y"><rect width={innerWidth} height={innerHeight} /></clipPath>
						<AxisY scale={y} {innerWidth} tickValues={[-40, -20, 0, 20, 40]} grid />
						<AxisX
							scale={x}
							{innerHeight}
							tickValues={[0, 91, 182, 274]}
							format={(v) => monthName(Math.round(v / 30.5), 'short')}
						/>
						<g clip-path="url(#{cid}-y)">
							{#if mode === 'model' && cur}
								<Line
									points={yearlyPts(mySpec, myParams)}
									xScale={x}
									yScale={y}
									color="var(--series-3)"
									dashed
								/>
							{/if}
							<Line
								points={yearlyPts(shownSpec, shownParams)}
								xScale={x}
								yScale={y}
								color={mode === 'model' && cur ? 'var(--series-2)' : 'var(--series-3)'}
								width={2}
							/>
						</g>
					{/snippet}
				</Chart>
			</div>
			<div>
				<p class="part-title">{L.pWeekly}</p>
				<Chart label={L.chWeekly} height={150} margin={panelMargin}>
					{#snippet children({ innerWidth, innerHeight })}
						{@const x = scaleLinear().domain([-0.3, 6.3]).range([0, innerWidth])}
						{@const y = scaleLinear().domain([-20, 20]).range([innerHeight, 0])}
						<clipPath id="{cid}-w"><rect width={innerWidth} height={innerHeight} /></clipPath>
						<AxisY scale={y} {innerWidth} tickValues={[-20, -10, 0, 10, 20]} grid />
						<AxisX
							scale={x}
							{innerHeight}
							tickValues={[0, 1, 2, 3, 4, 5, 6]}
							format={(v) => weekdayName(v)}
						/>
						<g clip-path="url(#{cid}-w)">
							{#if mode === 'model' && cur}
								<Line
									points={weeklyPts(mySpec, myParams)}
									xScale={x}
									yScale={y}
									color="var(--series-3)"
									dashed
								/>
							{/if}
							<Line
								points={weeklyPts(shownSpec, shownParams)}
								xScale={x}
								yScale={y}
								color={mode === 'model' && cur ? 'var(--series-2)' : 'var(--series-3)'}
								width={2}
							/>
							{#each weeklyPts(shownSpec, shownParams) as p (p.x)}
								<circle
									class="wd"
									class:model={mode === 'model' && cur}
									cx={x(p.x)}
									cy={y(p.y)}
									r="3.5"
								/>
							{/each}
						</g>
					{/snippet}
				</Chart>
			</div>
			<div>
				<p class="part-title">{L.pHolidays}</p>
				<Chart label={L.chHolidays} height={150} margin={panelMargin}>
					{#snippet children({ innerWidth, innerHeight })}
						{@const x = scaleLinear().domain([0, HOLS.length]).range([0, innerWidth])}
						{@const y = scaleLinear().domain([-60, 30]).range([innerHeight, 0])}
						{@const eff = shownParams.holidays}
						<AxisY scale={y} {innerWidth} tickValues={[-60, -30, 0, 30]} grid />
						<g class="axis" transform="translate(0,{innerHeight})">
							<line x1="0" x2={innerWidth} class="baseline" />
							{#each HOLS.keys() as i (i)}
								<text class="tick" x={x(i + 0.5)} y="18" text-anchor="middle">{holName(i)}</text>
							{/each}
						</g>
						{#each HOLS.keys() as i (i)}
							{@const v = clamp(eff[i] ?? 0, -60, 30)}
							<rect
								class="bar"
								class:model={mode === 'model' && cur}
								x={x(i + 0.2)}
								width={x(0.6)}
								y={Math.min(y(0), y(v))}
								height={Math.abs(y(0) - y(v))}
							/>
						{/each}
					{/snippet}
				</Chart>
			</div>
		</div>
	{/if}
</div>

<PythonPanel
	code={example === 'auto'
		? autoCode
		: python({
				y: ys,
				spec: mySpec,
				yours: myParams,
				holidayNames: DEFAULT_HOLIDAYS.map((h) => h.name.en)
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
		align-items: start;
	}
	fieldset {
		border: 1px solid var(--border);
		border-radius: 8px;
		margin: 0;
		padding: 0.5rem 0.8rem 0.8rem;
		display: grid;
		gap: 0.5rem;
		min-width: 0;
	}
	legend {
		font-weight: 700;
		font-size: 0.9rem;
		padding: 0 0.3rem;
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
		grid-template-columns: minmax(0, 1.8fr) minmax(220px, 1fr);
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
		fill-opacity: 0.7;
	}
	.future {
		fill: color-mix(in srgb, var(--series-2) 8%, transparent);
	}
	.wd {
		fill: var(--series-3);
	}
	.wd.model,
	.bar.model {
		fill: var(--series-2);
	}
	.bar {
		fill: var(--series-3);
	}
	.baseline {
		stroke: var(--axis);
	}
	.tick {
		fill: var(--muted);
		font-size: 12px;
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
	.panels {
		display: grid;
		grid-template-columns: repeat(2, minmax(0, 1fr));
		gap: 0.5rem 1.5rem;
	}
	.part-title {
		margin: 0;
		font-size: 0.9rem;
		color: var(--ink-2);
		font-weight: 600;
	}
	@media (max-width: 720px) {
		.main,
		.panels {
			grid-template-columns: minmax(0, 1fr);
		}
	}
</style>

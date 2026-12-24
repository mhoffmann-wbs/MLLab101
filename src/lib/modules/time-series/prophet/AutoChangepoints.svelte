<!--
	Second example of the Prophet module: automatic changepoints. Prophet places 25 candidate
	changepoints over the first 80 % of the history and shrinks their slope changes with a Laplace
	prior, an L1 penalty whose strength is the prior scale τ. In You mode you set τ; in Algorithm
	mode τ is swept from loose to tight and the slope changes switch off one by one.
-->
<script lang="ts">
	import { scaleLinear, scaleLog } from 'd3';
	import { currentLang, fmt, t } from '#lib/i18n/index.ts';
	import { additivePredict, type AdditiveParams } from '#lib/ml/additive.ts';
	import { zooTrueTrend } from '#lib/data/series.ts';
	import Chart from '#lib/viz/Chart.svelte';
	import AxisX from '#lib/viz/AxisX.svelte';
	import AxisY from '#lib/viz/AxisY.svelte';
	import Line from '#lib/viz/Line.svelte';
	import RuleX from '#lib/viz/RuleX.svelte';
	import Legend from '#lib/viz/Legend.svelte';
	import Slider from '#lib/ui/Slider.svelte';
	import Button from '#lib/ui/Button.svelte';
	import SegmentedControl from '#lib/ui/SegmentedControl.svelte';
	import Scoreboard from '#lib/ui/Scoreboard.svelte';
	import PlayControls from '#lib/ui/PlayControls.svelte';
	import { Stepper } from '#lib/ui/stepper.svelte.ts';
	import {
		active,
		allKs,
		alphaOf,
		CANDIDATES,
		gridRow,
		K_MAX,
		K_MIN,
		PROPHET_DEFAULT,
		SPEC,
		START,
		sweepKs,
		TAU_MAX,
		TAU_MIN,
		TRAIN_N,
		trendAt,
		ys,
		type GridRow
	} from './auto.ts';
	import { pythonAuto } from './python.ts';

	let { code = $bindable('') }: { code?: string } = $props();

	const DAYS = ys.length;
	const LAST = DAYS - 1;
	const Y_DOMAIN: [number, number] = [
		Math.floor(Math.min(...ys) / 10) * 10 - 10,
		Math.ceil(Math.max(...ys) / 10) * 10 + 10
	];
	const D_MAX = 30;

	const text = {
		en: {
			tau: 'Changepoint prior scale τ',
			tauHint:
				'Small τ: a strong penalty, few slope changes survive. Large τ: a weak penalty, the trend bends wherever the data wiggles.',
			useDefault: 'Prophet’s default (τ = 0.05)',
			run: 'Sweep τ from loose to tight',
			again: 'Sweep again',
			stepNow: 'Now: τ = {t} · {n} of 25 changepoints active',
			xAxis: 'Date',
			yAxis: 'Visitors per day (hundreds)',
			chart:
				'Scatter plot of daily zoo visitors over three years. The last 90 days are held out; the model is drawn as a line and continues as a dashed forecast over the held-out days.',
			legData: 'daily visitors',
			legTest: 'held out',
			legYours: 'your model',
			legModel: 'algorithm',
			legTruth: 'true trend',
			split: 'held out',
			pTrend: 'Trend (hundreds) with the 25 candidate days',
			chTrend:
				'Line chart of the fitted trend and the true trend over the training days, with tick marks at the 25 candidate changepoints.',
			pDelta: 'Slope change at each candidate (hundreds per year)',
			chDelta:
				'Stem chart of the slope change at each of the 25 candidate days. Filled stems are changepoints the penalty kept.',
			pCurve: 'Trend error over τ',
			chCurve:
				'Line chart of the trend error for each value of τ on a log scale, filled in as the sweep goes from loose to tight.',
			metric: 'Trend error (lower is better)',
			bestLabel: 'Best τ = {t}',
			bestSoFar: 'Best so far: τ = {t}',
			oracle:
				'Trend error: RMSE between the fitted and the true trend over the training days. Only possible here because the data is made up and the true trend is known.',
			activeNote: '{n} of 25 candidates active: {days}.',
			noneActive: 'No candidate active: one straight trend.',
			dayLabel: 'day {d} ({v})',
			testMse: 'Forecast MSE on the 90 held-out days: {m} (noise alone: 16).',
			alphaNote: 'As a lasso penalty: α = {a}.',
			defaultMark: 'default'
		},
		de: {
			tau: 'Changepoint-Prior-Skala τ',
			tauHint:
				'Kleines τ: eine starke Strafe, wenige Steigungsänderungen überleben. Großes τ: eine schwache Strafe, der Trend knickt, wo immer die Daten wackeln.',
			useDefault: 'Prophets Standard (τ = 0,05)',
			run: 'τ von locker bis streng durchlaufen',
			again: 'Noch einmal durchlaufen',
			stepNow: 'Jetzt: τ = {t} · {n} von 25 Changepoints aktiv',
			xAxis: 'Datum',
			yAxis: 'Besucher pro Tag (Hunderte)',
			chart:
				'Streudiagramm der täglichen Zoobesucher über drei Jahre. Die letzten 90 Tage sind zurückgehalten; das Modell ist als Linie gezeichnet und läuft über die zurückgehaltenen Tage als gestrichelte Prognose weiter.',
			legData: 'tägliche Besucher',
			legTest: 'zurückgehalten',
			legYours: 'dein Modell',
			legModel: 'Algorithmus',
			legTruth: 'wahrer Trend',
			split: 'zurückgehalten',
			pTrend: 'Trend (Hunderte) mit den 25 Kandidatentagen',
			chTrend:
				'Liniendiagramm des angepassten und des wahren Trends über die Trainingstage, mit Strichen an den 25 Kandidaten-Changepoints.',
			pDelta: 'Steigungsänderung an jedem Kandidaten (Hunderte pro Jahr)',
			chDelta:
				'Stängeldiagramm der Steigungsänderung an jedem der 25 Kandidatentage. Gefüllte Stängel sind Changepoints, die die Strafe übrig gelassen hat.',
			pCurve: 'Trendfehler über τ',
			chCurve:
				'Liniendiagramm des Trendfehlers für jeden Wert von τ auf logarithmischer Skala, gefüllt, während der Durchlauf von locker nach streng geht.',
			metric: 'Trendfehler (kleiner ist besser)',
			bestLabel: 'Bestes τ = {t}',
			bestSoFar: 'Bisher am besten: τ = {t}',
			oracle:
				'Trendfehler: RMSE zwischen angepasstem und wahrem Trend über die Trainingstage. Nur hier möglich, weil die Daten erfunden sind und der wahre Trend bekannt ist.',
			activeNote: '{n} von 25 Kandidaten aktiv: {days}.',
			noneActive: 'Kein Kandidat aktiv: ein einziger gerader Trend.',
			dayLabel: 'Tag {d} ({v})',
			testMse: 'Prognose-MSE auf den 90 zurückgehaltenen Tagen: {m} (Rauschen allein: 16).',
			alphaNote: 'Als Lasso-Strafe: α = {a}.',
			defaultMark: 'Standard'
		}
	};

	const lang = $derived(currentLang());
	const L = $derived(text[lang]);
	const fill = (s: string, vars: Record<string, string | number>) =>
		s.replace(/\{(\w+)\}/g, (_, k) => String(vars[k]));
	const fTau = (v: number) =>
		fmt(lang, v, v >= 0.1 ? 2 : v >= 0.01 ? 3 : 4).replace(/([.,]\d*?)0+$/, '$1');
	const f2 = (v: number) => fmt(lang, v, 2);
	const signed = (v: number) => (v > 0 ? '+' : '') + fmt(lang, v, 1);

	let mode = $state<'manual' | 'model'>('manual');
	let k = $state(K_MAX);
	const stepper = new Stepper({ interval: 450 });
	$effect(() => () => stepper.pause());
	let ran = $state(false);

	const mine = $derived(gridRow(k));
	const cur = $derived<GridRow | null>(
		mode === 'model' && ran ? gridRow(sweepKs[stepper.index]) : null
	);
	const shown = $derived(cur ?? mine);
	const revealed = $derived(cur ? sweepKs.slice(0, stepper.index + 1).map(gridRow) : []);
	const done = $derived(!!cur && stepper.index === sweepKs.length - 1);

	// The best τ over the whole grid needs all 55 fits; they run a few per frame after mounting.
	let grid = $state<GridRow[] | null>(null);
	$effect(() => {
		let i = 0;
		let raf = 0;
		const rows: GridRow[] = [];
		const tick = () => {
			const until = performance.now() + 12;
			while (i < allKs.length && performance.now() < until) rows.push(gridRow(allKs[i++]));
			if (i < allKs.length) raf = requestAnimationFrame(tick);
			else grid = rows;
		};
		raf = requestAnimationFrame(tick);
		return () => cancelAnimationFrame(raf);
	});
	const best = $derived(grid ? grid.reduce((b, r) => (r.trendError < b.trendError ? r : b)) : null);
	const bestShown = $derived(
		revealed.length ? revealed.reduce((b, r) => (r.trendError < b.trendError ? r : b)) : null
	);

	function runSweep() {
		ran = true;
		stepper.load(sweepKs.length);
	}
	function reset() {
		stepper.pause();
		stepper.load(0, { play: false });
		ran = false;
		k = K_MAX;
	}

	const modeOptions = $derived([
		{ value: 'manual' as const, label: t(lang, 'fit.manual') },
		{ value: 'model' as const, label: t(lang, 'fit.model') }
	]);

	const allDays = Array.from({ length: DAYS }, (_, d) => d);
	const predOf = (p: AdditiveParams) => allDays.map((d) => additivePredict(SPEC, p, d));
	const shownPred = $derived(predOf(shown.params));
	const myPred = $derived(predOf(mine.params));
	const linePts = (vals: number[], from = 0) => vals.map((y, i) => ({ x: from + i, y }));
	const stride = (max: number, step: number) => {
		const out: number[] = [];
		for (let d = 0; d < max; d += step) out.push(d);
		out.push(max);
		return out;
	};
	const trendDays = stride(TRAIN_N - 1, 4);
	/** The fitted trend, shifted by the mean gap so that it overlays the true trend (see trendError). */
	function trendPts(p: AdditiveParams) {
		const gap =
			Array.from({ length: TRAIN_N }, (_, d) => trendAt(p, d) - zooTrueTrend(d)).reduce(
				(s, v) => s + v,
				0
			) / TRAIN_N;
		return trendDays.map((d) => ({ x: d, y: trendAt(p, d) - gap }));
	}
	const truePts = trendDays.map((d) => ({ x: d, y: zooTrueTrend(d) }));
	const trueLo = Math.min(...truePts.map((p) => p.y));
	const trueHi = Math.max(...truePts.map((p) => p.y));

	const dateOf = (d: number) => new Date(Date.parse(`${START}T00:00:00Z`) + d * 86_400_000);
	const yearStarts = (max: number) =>
		[2023, 2024, 2025, 2026]
			.map((y) => (Date.UTC(y, 0, 1) - Date.parse(`${START}T00:00:00Z`)) / 86_400_000)
			.filter((d) => d <= max);
	const yearOf = (d: number) => String(dateOf(d).getUTCFullYear());

	const shownActive = $derived(active(shown.params));
	const activeText = $derived(
		shownActive.length
			? fill(L.activeNote, {
					n: shownActive.length,
					days: shownActive
						.map((a) => fill(L.dayLabel, { d: a.day, v: signed(a.delta) }))
						.join(', ')
				})
			: L.noneActive
	);
	const color = $derived(cur ? 'var(--series-2)' : 'var(--series-3)');
	const legendItems = $derived([
		{ label: L.legData, color: 'var(--series-1)', kind: 'dot' as const },
		{ label: L.legTest, color: 'var(--series-1)', kind: 'ring' as const },
		{ label: L.legYours, color: 'var(--series-3)', dashed: !!cur },
		...(cur ? [{ label: L.legModel, color: 'var(--series-2)' }] : []),
		{ label: L.legTruth, color: 'var(--ink-2)', dashed: true }
	]);
	let boxWidth = $state(0);
	const chartHeight = $derived(Math.round(Math.min(Math.max(boxWidth * 0.5, 260), 340)));
	const cid = $props.id();
	const panelMargin = { top: 8, right: 10, bottom: 30, left: 44 };

	$effect(() => {
		code = pythonAuto({
			y: ys,
			trainN: TRAIN_N,
			candidates: CANDIDATES,
			tau: mine.tau,
			alpha: alphaOf(mine.tau)
		});
	});
</script>

<div class="field">
	<span class="label">{t(lang, 'fit.mode')}</span>
	<SegmentedControl label={t(lang, 'fit.mode')} options={modeOptions} bind:value={mode} />
</div>

<div class="controls">
	<div class="slider">
		<Slider
			label={L.tau}
			bind:value={k}
			min={K_MIN}
			max={K_MAX}
			step={1}
			format={(v) => fTau(PROPHET_DEFAULT * 10 ** (v / 20))}
		/>
		<p class="note">{L.tauHint}</p>
	</div>
	<div class="buttons">
		{#if mode === 'manual'}
			<Button onclick={() => (k = 0)}>{L.useDefault}</Button>
		{:else}
			<Button variant="primary" onclick={runSweep}>{ran ? L.again : L.run}</Button>
		{/if}
		<Button onclick={reset}>{t(lang, 'controls.reset')}</Button>
	</div>
</div>
{#if mode === 'model'}
	<PlayControls {stepper} />
	{#if cur}<p class="note strong">
			{fill(L.stepNow, { t: fTau(cur.tau), n: cur.active })}
		</p>{/if}
{/if}

<div class="main">
	<div class="plot" bind:clientWidth={boxWidth}>
		<Chart label={L.chart} height={chartHeight}>
			{#snippet children({ innerWidth, innerHeight })}
				{@const x = scaleLinear().domain([0, LAST]).range([0, innerWidth])}
				{@const y = scaleLinear().domain(Y_DOMAIN).range([innerHeight, 0])}
				<clipPath id="{cid}-m"><rect width={innerWidth} height={innerHeight} /></clipPath>
				<AxisY scale={y} {innerWidth} label={L.yAxis} grid ticks={5} />
				<AxisX
					scale={x}
					{innerHeight}
					tickValues={yearStarts(LAST)}
					format={yearOf}
					label={L.xAxis}
				/>
				<rect
					class="future"
					x={x(TRAIN_N - 0.5)}
					width={Math.max(0, innerWidth - x(TRAIN_N - 0.5))}
					height={innerHeight}
				/>
				<RuleX value={TRAIN_N - 0.5} xScale={x} {innerHeight} label={L.split} />
				{#each ys as v, d (d)}
					<circle class="pt" class:test={d >= TRAIN_N} cx={x(d)} cy={y(v)} r="1.8" />
				{/each}
				<g clip-path="url(#{cid}-m)">
					{#if cur}
						<Line
							points={linePts(myPred)}
							xScale={x}
							yScale={y}
							color="var(--series-3)"
							dashed
							width={1.25}
						/>
					{/if}
					<Line
						points={linePts(shownPred.slice(0, TRAIN_N))}
						xScale={x}
						yScale={y}
						{color}
						width={1.75}
					/>
					<Line
						points={linePts(shownPred.slice(TRAIN_N - 1), TRAIN_N - 1)}
						xScale={x}
						yScale={y}
						{color}
						dashed
						width={2}
					/>
				</g>
			{/snippet}
		</Chart>
		<Legend items={legendItems} />
	</div>

	<div class="readout">
		{#if cur}
			<Scoreboard
				metric={L.metric}
				yoursLabel={t(lang, 'fit.current')}
				yoursColor="var(--series-2)"
				yours={cur.trendError}
				best={done ? (best?.trendError ?? null) : (bestShown?.trendError ?? null)}
				bestLabel={done && best
					? fill(L.bestLabel, { t: fTau(best.tau) })
					: bestShown
						? fill(L.bestSoFar, { t: fTau(bestShown.tau) })
						: undefined}
				matchedText=""
				format={f2}
			/>
		{:else}
			<Scoreboard
				metric={L.metric}
				yours={mine.trendError}
				best={best?.trendError ?? null}
				bestLabel={best ? fill(L.bestLabel, { t: fTau(best.tau) }) : undefined}
				format={f2}
				tolerance={0.0005}
			/>
		{/if}
		<p class="note">{L.oracle}</p>
		<p class="note">{activeText}</p>
		<p class="note">{fill(L.testMse, { m: fmt(lang, shown.testMse, 1) })}</p>
		<p class="note">{fill(L.alphaNote, { a: fmt(lang, alphaOf(shown.tau), 5) })}</p>
	</div>
</div>

<div class="panels">
	<div>
		<p class="part-title">{L.pTrend}</p>
		<Chart label={L.chTrend} height={170} margin={panelMargin}>
			{#snippet children({ innerWidth, innerHeight })}
				{@const x = scaleLinear()
					.domain([0, TRAIN_N - 1])
					.range([0, innerWidth])}
				{@const y = scaleLinear()
					.domain([trueLo - 6, trueHi + 6])
					.range([innerHeight, 0])}
				<clipPath id="{cid}-t"><rect width={innerWidth} height={innerHeight} /></clipPath>
				<AxisY scale={y} {innerWidth} ticks={3} grid />
				<AxisX scale={x} {innerHeight} tickValues={yearStarts(TRAIN_N - 1)} format={yearOf} />
				{#each CANDIDATES as c (c)}
					<line class="cand" x1={x(c)} x2={x(c)} y1={innerHeight} y2={innerHeight - 6} />
				{/each}
				<g clip-path="url(#{cid}-t)">
					<Line points={truePts} xScale={x} yScale={y} color="var(--ink-2)" dashed width={1.5} />
					{#if cur}
						<Line
							points={trendPts(mine.params)}
							xScale={x}
							yScale={y}
							color="var(--series-3)"
							dashed
							width={1.25}
						/>
					{/if}
					<Line points={trendPts(shown.params)} xScale={x} yScale={y} {color} width={2} />
				</g>
			{/snippet}
		</Chart>
	</div>
	<div>
		<p class="part-title">{L.pDelta}</p>
		<Chart label={L.chDelta} height={170} margin={panelMargin}>
			{#snippet children({ innerWidth, innerHeight })}
				{@const x = scaleLinear()
					.domain([0, TRAIN_N - 1])
					.range([0, innerWidth])}
				{@const y = scaleLinear().domain([-D_MAX, D_MAX]).range([innerHeight, 0])}
				<AxisY scale={y} {innerWidth} tickValues={[-30, -15, 0, 15, 30]} grid />
				<AxisX scale={x} {innerHeight} tickValues={yearStarts(TRAIN_N - 1)} format={yearOf} />
				{#each shown.params.deltas as v, j (j)}
					{@const on = Math.abs(v) > 1e-6}
					{@const cv = Math.max(-D_MAX, Math.min(D_MAX, v))}
					<line
						class="stem"
						x1={x(CANDIDATES[j])}
						x2={x(CANDIDATES[j])}
						y1={y(0)}
						y2={y(cv)}
						style:stroke={color}
					/>
					<circle
						class="head"
						class:on
						cx={x(CANDIDATES[j])}
						cy={y(cv)}
						r={on ? 3.5 : 2.5}
						style:stroke={color}
						style:fill={on ? color : 'var(--surface)'}
					/>
				{/each}
			{/snippet}
		</Chart>
	</div>
	{#if mode === 'model'}
		<div>
			<p class="part-title">{L.pCurve}</p>
			<Chart label={L.chCurve} height={170} margin={panelMargin}>
				{#snippet children({ innerWidth, innerHeight })}
					{@const x = scaleLog().domain([TAU_MIN, TAU_MAX]).range([0, innerWidth])}
					{@const y = scaleLinear().domain([0, 3.5]).range([innerHeight, 0])}
					<AxisY scale={y} {innerWidth} tickValues={[0, 1, 2, 3]} grid />
					<AxisX
						scale={x}
						{innerHeight}
						tickValues={[0.001, 0.01, 0.1, 0.5]}
						format={(v) => fTau(v)}
						label="τ"
					/>
					<RuleX
						value={PROPHET_DEFAULT}
						xScale={x}
						{innerHeight}
						label={L.defaultMark}
						side="right"
					/>
					<Line
						points={revealed.map((r) => ({ x: r.tau, y: r.trendError }))}
						xScale={x}
						yScale={y}
						color="var(--series-2)"
						width={2}
					/>
					{#if cur}
						<circle class="dot model" cx={x(cur.tau)} cy={y(cur.trendError)} r="4" />
					{/if}
					<circle class="dot mine" cx={x(mine.tau)} cy={y(mine.trendError)} r="4" />
				{/snippet}
			</Chart>
		</div>
	{/if}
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
	.controls {
		display: grid;
		grid-template-columns: minmax(240px, 1.4fr) minmax(200px, 1fr);
		gap: 0.75rem 1.5rem;
		align-items: start;
	}
	.slider {
		display: grid;
		gap: 0.25rem;
	}
	.buttons {
		display: flex;
		flex-wrap: wrap;
		gap: 0.4rem;
		align-self: center;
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
	.pt {
		fill: var(--series-1);
		fill-opacity: 0.7;
	}
	.pt.test {
		fill: none;
		stroke: var(--series-1);
		stroke-width: 1;
	}
	.future {
		fill: color-mix(in srgb, var(--series-2) 8%, transparent);
	}
	.cand {
		stroke: var(--axis);
		stroke-width: 1.5;
	}
	.stem {
		stroke-width: 2;
	}
	.head {
		stroke-width: 1.5;
	}
	.dot.model {
		fill: var(--series-2);
	}
	.dot.mine {
		fill: none;
		stroke: var(--series-3);
		stroke-width: 2.5;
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
	.note.strong {
		font-weight: 600;
		color: var(--ink);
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
		.panels,
		.controls {
			grid-template-columns: minmax(0, 1fr);
		}
	}
</style>

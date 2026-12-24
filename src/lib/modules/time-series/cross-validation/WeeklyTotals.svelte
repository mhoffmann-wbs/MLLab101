<!--
	Second example of the time-series cross-validation module: why a gap. Each row (one per day)
	forecasts the boxes a farm shop sells in the next 7 days, so neighbouring rows share 6 target
	days. Without a gap the last training rows already contain days after the first test forecast;
	the recent average (mean of the last 5 training targets) profits from that, the linear model
	hardly. You mode: one split with your gap against real use (weekly refit); Algorithm mode:
	TimeSeriesSplit folds and the CV mean over every gap.
-->
<script lang="ts">
	import { untrack } from 'svelte';
	import { scaleLinear } from 'd3';
	import { currentLang, fmt, t } from '#lib/i18n/index.ts';
	import { FARM_START } from '#lib/data/series.ts';
	import { targetOverlap } from '#lib/ml/timeseries.ts';
	import Chart from '#lib/viz/Chart.svelte';
	import AxisX from '#lib/viz/AxisX.svelte';
	import AxisY from '#lib/viz/AxisY.svelte';
	import Line from '#lib/viz/Line.svelte';
	import RuleX from '#lib/viz/RuleX.svelte';
	import DraggablePoints, { type Point } from '#lib/viz/DraggablePoints.svelte';
	import Legend from '#lib/viz/Legend.svelte';
	import Slider from '#lib/ui/Slider.svelte';
	import Button from '#lib/ui/Button.svelte';
	import SegmentedControl from '#lib/ui/SegmentedControl.svelte';
	import Scoreboard from '#lib/ui/Scoreboard.svelte';
	import PlayControls from '#lib/ui/PlayControls.svelte';
	import { Stepper } from '#lib/ui/stepper.svelte.ts';
	import { farmShopBoxes } from '#lib/data/series.ts';
	import { pythonGap } from './python.ts';
	import {
		HONEST_GAP,
		HORIZON,
		MAX_GAP,
		MODEL_IDS,
		N_ROWS,
		RECENT_M,
		TEST_SIZE,
		cvFolds,
		gapCurve,
		originOf,
		realUse,
		rows,
		scoreSplit,
		type ModelId,
		type Scored,
		type Span
	} from './gap.ts';

	let { code = $bindable('') }: { code?: string } = $props();

	const DAYS = farmShopBoxes.length;
	/** Shortest training set the handle allows: four weeks of rows. */
	const MIN_TRAIN = 28;
	const START = { trainEnd: 250, testEnd: 264, k: 8, gap: 0 };
	const MARGIN = { top: 16, right: 16, bottom: 44, left: 60 };
	const yLo = Math.floor((Math.min(...rows.y) - 60) / 100) * 100;
	const yHi = Math.ceil((Math.max(...rows.y) + 60) / 100) * 100;
	const HANDLE_Y = yLo + (yHi - yLo) * 0.05;
	const COLORS: Record<ModelId, string> = { recent: 'var(--series-7)', linear: 'var(--ink-2)' };

	const text = {
		en: {
			folds: 'Folds',
			gap: 'Gap (rows = days)',
			yAxis: 'Boxes sold in the next 7 days',
			chart:
				'Line chart of the 7-day totals of a farm shop over 2024, one point per forecast day, with the training rows, the gap and the test rows shaded and the forecasts of the recent average and the linear model.',
			hint: 'Drag the two round handles. The left one ends the training rows, the right one ends the test rows. Arrow keys move a handle by one day, Shift by ten.',
			handleTrain: 'End of the training rows: after the row of {d}',
			handleTest: 'End of the test rows: after the row of {d}',
			legData: 'next 7 days, actual',
			legTrain: 'training rows',
			legGap: 'gap',
			legTest: 'test rows',
			legLeak: 'target days after the first test forecast',
			m: { recent: 'recent average', linear: 'linear model' } as Record<ModelId, string>,
			mThe: { recent: 'the recent average', linear: 'the linear model' } as Record<ModelId, string>,
			zoomTitle: 'Around the cut: the 7 days each row adds up',
			zoom: 'Diagram of the last seven training rows and the first two test rows. Each row is a dot on its forecast day and a bar over the seven days its target adds up. Bar parts after the first test forecast day are marked.',
			trainRow: 'train',
			testRow: 'test',
			firstForecast: 'first test forecast',
			leak: 'The last {n} training rows have targets that end after the first test forecast: {v} daily values from the test period are in the training data.',
			leak1:
				'The last training row has a target that ends after the first test forecast: 1 daily value from the test period is in the training data.',
			noLeak:
				'No training target reaches past the first test forecast: the training data is what you would really know.',
			metric: 'Recent average, MAE on the test rows',
			yourSplit: 'Your split, gap {g}',
			realUse: 'Real use (weekly refit)',
			maeTitle: 'MAE on the test rows (boxes per 7 days)',
			model: 'Model',
			colSplit: 'your split',
			colReal: 'real use',
			dates: 'Training rows: {a} – {b} · test rows: {c} – {d}',
			realNote:
				'Real use: every week the shop refits on the rows whose 7 days are complete, that is a gap of 6, and forecasts the coming week.',
			run: 'Run cross-validation',
			restart: 'Run again',
			pending: 'Press “Run cross-validation” to fill the folds one by one.',
			cvFold: 'Fold {i} of {k}: test rows {c} – {d}, {nTrain} training rows, gap {g}.',
			fold: 'Fold',
			mean: 'Mean',
			sd: 'sd',
			foldsChart:
				'Diagram with one row per fold, zoomed to the end of the year: training rows, gap and test rows, with the training rows whose target reaches into the test period marked.',
			earlier: '← training from 14 Jan',
			curveTitle: 'Cross-validation mean against the gap',
			curve:
				'Line chart of the cross-validation mean MAE of both models for gaps from 0 to 10 rows. The recent average rises with the gap, the linear model stays flat.',
			gapAxis: 'Gap (rows)',
			maeAxis: 'CV mean MAE',
			honest: 'gap 6 = real use',
			yours: 'your gap',
			winner: 'With gap {g}, cross-validation picks {name} (mean MAE {a} vs {b}).',
			realLine: 'Real use: recent average {a}, linear model {b}, so {name} is really better.',
			agree: 'Here the cross-validation ranking matches real use.',
			disagree:
				'Here the cross-validation ranking is wrong: training targets from the test weeks flatter the recent average.',
			reset: 'Reset'
		},
		de: {
			folds: 'Folds',
			gap: 'Lücke (Zeilen = Tage)',
			yAxis: 'Verkaufte Kisten in den nächsten 7 Tagen',
			chart:
				'Liniendiagramm der 7-Tage-Summen eines Hofladens über 2024, ein Punkt pro Prognosetag, mit hinterlegten Trainingszeilen, Lücke und Testzeilen sowie den Prognosen von gleitendem Mittel und linearem Modell.',
			hint: 'Zieh die beiden runden Griffe. Der linke beendet die Trainingszeilen, der rechte die Testzeilen. Mit den Pfeiltasten verschiebst du einen Griff um einen Tag, mit Shift um zehn.',
			handleTrain: 'Ende der Trainingszeilen: nach der Zeile vom {d}',
			handleTest: 'Ende der Testzeilen: nach der Zeile vom {d}',
			legData: 'nächste 7 Tage, tatsächlich',
			legTrain: 'Trainingszeilen',
			legGap: 'Lücke',
			legTest: 'Testzeilen',
			legLeak: 'Zieltage nach der ersten Testprognose',
			m: { recent: 'jüngstes Mittel', linear: 'lineares Modell' } as Record<ModelId, string>,
			mThe: { recent: 'das jüngste Mittel', linear: 'das lineare Modell' } as Record<
				ModelId,
				string
			>,
			zoomTitle: 'Rund um den Schnitt: die 7 Tage, die jede Zeile aufsummiert',
			zoom: 'Diagramm der letzten sieben Trainingszeilen und der ersten beiden Testzeilen. Jede Zeile ist ein Punkt an ihrem Prognosetag und ein Balken über die sieben Tage, die ihr Ziel aufsummiert. Balkenteile nach dem Tag der ersten Testprognose sind markiert.',
			trainRow: 'Training',
			testRow: 'Test',
			firstForecast: 'erste Testprognose',
			leak: 'Die letzten {n} Trainingszeilen haben Ziele, die nach der ersten Testprognose enden: {v} Tageswerte aus dem Testzeitraum stecken in den Trainingsdaten.',
			leak1:
				'Die letzte Trainingszeile hat ein Ziel, das nach der ersten Testprognose endet: 1 Tageswert aus dem Testzeitraum steckt in den Trainingsdaten.',
			noLeak:
				'Kein Trainingsziel reicht über die erste Testprognose hinaus: Die Trainingsdaten sind das, was du wirklich wüsstest.',
			metric: 'Jüngstes Mittel, MAE auf den Testzeilen',
			yourSplit: 'Dein Split, Lücke {g}',
			realUse: 'Echter Einsatz (wöchentlich neu)',
			maeTitle: 'MAE auf den Testzeilen (Kisten pro 7 Tage)',
			model: 'Modell',
			colSplit: 'dein Split',
			colReal: 'echter Einsatz',
			dates: 'Trainingszeilen: {a} – {b} · Testzeilen: {c} – {d}',
			realNote:
				'Echter Einsatz: Jede Woche passt der Laden die Modelle auf den Zeilen neu an, deren 7 Tage vollständig sind, also mit einer Lücke von 6, und sagt die kommende Woche voraus.',
			run: 'Kreuzvalidierung starten',
			restart: 'Noch einmal',
			pending: 'Drück „Kreuzvalidierung starten“, um die Folds nacheinander zu füllen.',
			cvFold: 'Fold {i} von {k}: Testzeilen {c} – {d}, {nTrain} Trainingszeilen, Lücke {g}.',
			fold: 'Fold',
			mean: 'Mittel',
			sd: 'Std.',
			foldsChart:
				'Diagramm mit einer Zeile pro Fold, vergrößert auf das Jahresende: Trainingszeilen, Lücke und Testzeilen; markiert sind die Trainingszeilen, deren Ziel in den Testzeitraum reicht.',
			earlier: '← Training ab 14. Jan.',
			curveTitle: 'Mittel der Kreuzvalidierung gegen die Lücke',
			curve:
				'Liniendiagramm des mittleren MAE der Kreuzvalidierung beider Modelle für Lücken von 0 bis 10 Zeilen. Das jüngste Mittel steigt mit der Lücke, das lineare Modell bleibt flach.',
			gapAxis: 'Lücke (Zeilen)',
			maeAxis: 'Mittlerer CV-MAE',
			honest: 'Lücke 6 = echter Einsatz',
			yours: 'deine Lücke',
			winner: 'Mit Lücke {g} wählt die Kreuzvalidierung {name} (mittlerer MAE {a} gegen {b}).',
			realLine:
				'Echter Einsatz: jüngstes Mittel {a}, lineares Modell {b}. Wirklich besser ist {name}.',
			agree: 'Hier stimmt die Rangfolge der Kreuzvalidierung mit dem echten Einsatz überein.',
			disagree:
				'Hier liegt die Kreuzvalidierung falsch: Trainingsziele aus den Testwochen schmeicheln dem jüngsten Mittel.',
			reset: 'Zurücksetzen'
		}
	};

	const lang = $derived(currentLang());
	const L = $derived(text[lang]);
	const fill = (s: string, vars: Record<string, string | number>) =>
		s.replace(/\{(\w+)\}/g, (_, k) => String(vars[k]));
	const fmt1 = (v: number) => fmt(lang, v, 1);
	const startMs = Date.parse(FARM_START);
	const dayLabel = (d: number) =>
		new Date(startMs + d * 86_400_000).toLocaleDateString(lang === 'de' ? 'de-DE' : 'en-GB', {
			day: 'numeric',
			month: 'short',
			timeZone: 'UTC'
		});
	const rowLabel = (r: number) => dayLabel(originOf(r));

	let mode = $state<'manual' | 'model'>('manual');
	let k = $state(START.k);
	let gap = $state(START.gap);
	let trainEndRaw = $state(START.trainEnd);
	let testEndRaw = $state(START.testEnd);
	const stepper = new Stepper({ interval: 900 });
	$effect(() => () => stepper.pause());

	// --- Your split ---------------------------------------------------------------------------
	const trainEnd = $derived(Math.min(Math.max(trainEndRaw, MIN_TRAIN), N_ROWS - gap - 1));
	const testEnd = $derived(Math.min(Math.max(testEndRaw, trainEnd + gap + 1), N_ROWS));
	const yourSpan = $derived<Span>({
		trainStart: 0,
		trainEnd,
		testStart: trainEnd + gap,
		testEnd
	});
	const yours = $derived(scoreSplit(yourSpan));
	const yoursReal = $derived(realUse(yourSpan));

	// --- Cross-validation ---------------------------------------------------------------------
	const folds = $derived(cvFolds(k, gap));
	const curve = $derived(gapCurve(k));
	const realFolds = $derived(cvFolds(k, HONEST_GAP));
	const meanOf = (v: number[]) => v.reduce((a, b) => a + b, 0) / v.length;
	const sdOf = (v: number[]) => {
		const m = meanOf(v);
		return Math.sqrt(v.reduce((s, x) => s + (x - m) ** 2, 0) / v.length);
	};
	const cvMean = (fs: Scored[], id: ModelId) => meanOf(fs.map((f) => f.mae[id]));

	const settingsKey = $derived([k, gap, mode].join('|'));
	$effect(() => {
		void settingsKey;
		untrack(() => stepper.load(k + 1, { play: false }));
	});
	const foldIndex = $derived(mode === 'model' ? stepper.index - 1 : -1);
	const done = $derived(mode === 'model' && stepper.index === k);
	const fold = $derived(foldIndex >= 0 ? folds[foldIndex] : null);
	const shown = $derived<Scored | null>(mode === 'manual' ? yours : fold);

	function run() {
		stepper.load(k + 1);
	}
	function reset() {
		stepper.pause();
		trainEndRaw = START.trainEnd;
		testEndRaw = START.testEnd;
		k = START.k;
		gap = START.gap;
		mode = 'manual';
	}

	// --- Handles (x in days: the boundary before the row's forecast day) ----------------------
	const rowX = (r: number) => (r >= N_ROWS ? originOf(N_ROWS - 1) + 1 : originOf(r));
	const handles = $derived<Point[]>([
		{ x: rowX(trainEnd), y: HANDLE_Y },
		{ x: rowX(testEnd), y: HANDLE_Y }
	]);
	function setHandles(next: Point[]) {
		const moved = next.findIndex((p, i) => p.x !== handles[i].x);
		if (moved < 0) return;
		const r = Math.round(next[moved].x) - originOf(0);
		if (moved === 0) {
			const te = Math.min(Math.max(r, MIN_TRAIN), N_ROWS - gap - 1);
			trainEndRaw = te;
			testEndRaw = Math.max(testEnd, te + gap + 1);
		} else {
			testEndRaw = Math.min(Math.max(r, trainEnd + gap + 1), N_ROWS);
		}
	}

	// --- Leak ---------------------------------------------------------------------------------
	const overlap = $derived(targetOverlap(HORIZON, gap));
	const leakedValues = $derived((overlap * (overlap + 1)) / 2);
	const leakText = $derived(
		overlap === 0
			? L.noLeak
			: overlap === 1
				? L.leak1
				: fill(L.leak, { n: overlap, v: leakedValues })
	);

	// --- Charts -------------------------------------------------------------------------------
	let boxWidth = $state(0);
	const narrow = $derived(boxWidth > 0 && boxWidth < 560);
	const chartHeight = $derived(Math.round(Math.min(Math.max(boxWidth * 0.5, 240), 340)));
	const monthStarts = Array.from({ length: 12 }, (_, m) =>
		Math.round((Date.UTC(2024, m, 1) - startMs) / 86_400_000)
	);
	const monthTicks = $derived(narrow ? monthStarts.filter((_, i) => i % 2 === 0) : monthStarts);
	const monthFmt = (d: number) =>
		new Date(startMs + d * 86_400_000).toLocaleDateString(lang === 'de' ? 'de-DE' : 'en-GB', {
			month: 'short',
			timeZone: 'UTC'
		});

	const legendItems = $derived([
		{ label: L.legData, color: 'var(--series-1)' },
		{ label: L.legTrain, color: 'var(--series-1)', kind: 'swatch' as const, opacity: 0.25 },
		...(gap > 0
			? [{ label: L.legGap, color: 'var(--ink-2)', kind: 'swatch' as const, opacity: 0.35 }]
			: []),
		{ label: L.legTest, color: 'var(--series-2)', kind: 'swatch' as const, opacity: 0.35 },
		{ label: L.m.recent, color: COLORS.recent },
		{ label: L.m.linear, color: COLORS.linear, dashed: true }
	]);

	// Zoom diagram rows: the last 7 training rows and the first 2 test rows of the shown split.
	const zoomRows = $derived.by(() => {
		if (!shown) return [];
		const train = Array.from({ length: 7 }, (_, i) => shown.trainEnd - 7 + i).filter(
			(r) => r >= shown.trainStart
		);
		const test = [shown.testStart, shown.testStart + 1].filter((r) => r < shown.testEnd);
		return [
			...train.map((r) => ({ r, kind: 'train' as const })),
			...test.map((r) => ({ r, kind: 'test' as const }))
		];
	});
	const ZOOM_ROW = 16;
	const zoomHeight = $derived(16 + zoomRows.length * (ZOOM_ROW + 4) + 34);

	// Folds diagram, zoomed to the test period.
	const foldsFrom = $derived(Math.max(0, N_ROWS - k * TEST_SIZE - MAX_GAP - 14));
	const rowH = 18;
	const foldsHeight = $derived(MARGIN.top + k * (rowH + 4) + 44);

	const winner = $derived.by(() => {
		const r = cvMean(folds, 'recent');
		const l = cvMean(folds, 'linear');
		const best: ModelId = r < l ? 'recent' : 'linear';
		return { best, a: Math.min(r, l), b: Math.max(r, l) };
	});
	const realWinner = $derived.by(() => {
		const r = cvMean(realFolds, 'recent');
		const l = cvMean(realFolds, 'linear');
		return { best: (r < l ? 'recent' : 'linear') as ModelId, r, l };
	});

	const modeOptions = $derived([
		{ value: 'manual' as const, label: t(lang, 'fit.manual') },
		{ value: 'model' as const, label: t(lang, 'fit.model') }
	]);
	const range = (n: number) => [...Array(n).keys()];

	$effect(() => {
		code = pythonGap({
			y: farmShopBoxes,
			mode,
			folds: k,
			gap,
			trainEnd,
			testEnd,
			recentM: RECENT_M
		});
	});
</script>

<div class="controls">
	<div class="field">
		<span class="label">{t(lang, 'fit.mode')}</span>
		<SegmentedControl label={t(lang, 'fit.mode')} options={modeOptions} bind:value={mode} />
	</div>
	<Slider label={L.gap} bind:value={gap} min={0} max={MAX_GAP} />
	{#if mode === 'model'}<Slider label={L.folds} bind:value={k} min={2} max={12} />{/if}
</div>
<div class="buttons">
	{#if mode === 'model'}
		<Button variant="primary" onclick={run}>{stepper.index > 0 ? L.restart : L.run}</Button>
	{/if}
	<Button onclick={reset}>{L.reset}</Button>
</div>
{#if mode === 'model'}<PlayControls {stepper} />{/if}

<div class="main">
	<div class="plot" bind:clientWidth={boxWidth}>
		<Chart label={L.chart} height={chartHeight} margin={MARGIN}>
			{#snippet children({ innerWidth, innerHeight })}
				{@const x = scaleLinear().domain([0, DAYS]).range([0, innerWidth])}
				{@const sy = scaleLinear().domain([yLo, yHi]).range([innerHeight, 0])}
				<AxisY scale={sy} {innerWidth} label={L.yAxis} grid ticks={5} />
				<AxisX scale={x} {innerHeight} tickValues={monthTicks} format={monthFmt} />
				{#if shown}
					<rect
						class="band train"
						x={x(rowX(shown.trainStart))}
						y="0"
						width={x(rowX(shown.trainEnd)) - x(rowX(shown.trainStart))}
						height={innerHeight}
					/>
					{#if shown.testStart > shown.trainEnd}
						<rect
							class="band gap"
							x={x(rowX(shown.trainEnd))}
							y="0"
							width={x(rowX(shown.testStart)) - x(rowX(shown.trainEnd))}
							height={innerHeight}
						/>
					{/if}
					<rect
						class="band test"
						x={x(rowX(shown.testStart))}
						y="0"
						width={Math.max(1, x(rowX(shown.testEnd)) - x(rowX(shown.testStart)))}
						height={innerHeight}
					/>
				{/if}
				<Line
					points={rows.y.map((v, r) => ({ x: originOf(r) + 0.5, y: v }))}
					xScale={x}
					yScale={sy}
					color="var(--series-1)"
					width={1.5}
				/>
				{#if shown}
					{#each MODEL_IDS as id (id)}
						<Line
							points={shown.pred[id].map((v, i) => ({
								x: originOf(shown.testStart + i) + 0.5,
								y: v
							}))}
							xScale={x}
							yScale={sy}
							color={COLORS[id]}
							dashed={id === 'linear'}
							width={2.5}
						/>
					{/each}
				{/if}
				{#if mode === 'manual'}
					<DraggablePoints
						bind:points={() => handles, setHandles}
						xScale={x}
						yScale={sy}
						{innerWidth}
						{innerHeight}
						stepX={1}
						radius={8}
						color="var(--series-3)"
						describe={(p) =>
							p.x === handles[0].x
								? fill(L.handleTrain, { d: rowLabel(trainEnd - 1) })
								: fill(L.handleTest, { d: rowLabel(testEnd - 1) })}
					/>
				{/if}
			{/snippet}
		</Chart>
		{#if mode === 'manual'}<p class="hint">{L.hint}</p>{/if}
		<Legend items={legendItems} />

		{#if shown}
			{@const s = shown}
			{@const first = originOf(s.testStart)}
			{@const from = first - 14}
			{@const to = first + 10}
			<p class="subtitle">{L.zoomTitle}</p>
			<Chart
				label={L.zoom}
				height={zoomHeight}
				margin={{ ...MARGIN, top: 16, bottom: 30, left: 88 }}
			>
				{#snippet children({ innerWidth })}
					{@const x = scaleLinear().domain([from, to]).range([0, innerWidth])}
					{@const h = zoomRows.length * (ZOOM_ROW + 4)}
					{@const cut = x(first + 1)}
					<rect class="future" x={cut} y="-6" width={innerWidth - cut} height={h + 6} />
					{#each zoomRows as row, i (row.r)}
						{@const o = originOf(row.r)}
						{@const ry = i * (ZOOM_ROW + 4)}
						{@const a = Math.max(o + 1, from)}
						{@const b = Math.min(o + 1 + HORIZON, to)}
						<text class="rowlabel" x="-8" y={ry + ZOOM_ROW / 2 + 4} text-anchor="end">
							{row.kind === 'train' ? L.trainRow : L.testRow} · {dayLabel(o)}
						</text>
						{#if b > a}
							<rect
								class="seg {row.kind}"
								x={x(a)}
								y={ry + 3}
								width={x(b) - x(a)}
								height={ZOOM_ROW - 6}
							/>
							{#if row.kind === 'train' && b > first + 1}
								<rect
									class="seg leak"
									x={x(Math.max(a, first + 1))}
									y={ry + 3}
									width={x(b) - x(Math.max(a, first + 1))}
									height={ZOOM_ROW - 6}
								/>
							{/if}
						{/if}
						{#if o >= from}
							<circle class="origin {row.kind}" cx={x(o + 0.5)} cy={ry + ZOOM_ROW / 2} r="4" />
						{/if}
					{/each}
					<line class="cut" x1={cut} x2={cut} y1="-6" y2={h} />
					<text class="cutlabel" x={cut + 4} y="4">{L.firstForecast}</text>
					<AxisX
						scale={x}
						innerHeight={h}
						tickValues={range(Math.floor((to - from) / 7) + 1).map((j) => from + 7 * j)}
						format={(d) => dayLabel(d)}
					/>
				{/snippet}
			</Chart>
			<Legend
				items={[
					{ label: L.legTrain, color: 'var(--series-1)', kind: 'swatch' },
					{ label: L.legLeak, color: 'var(--critical)', kind: 'swatch' },
					{ label: L.legTest, color: 'var(--series-2)', kind: 'swatch' }
				]}
			/>
		{/if}

		{#if mode === 'model'}
			<Chart label={L.foldsChart} height={foldsHeight} margin={{ ...MARGIN, bottom: 30 }}>
				{#snippet children({ innerWidth })}
					{@const x = scaleLinear().domain([foldsFrom, N_ROWS]).range([0, innerWidth])}
					{@const cx = (r: number) => x(Math.max(r, foldsFrom))}
					{#each range(k) as i (i)}
						{@const f = folds[i]}
						{@const ry = i * (rowH + 4)}
						{@const state = i < foldIndex ? 'done' : i === foldIndex ? 'active' : 'ghost'}
						<text class="rowlabel" x="-8" y={ry + rowH / 2 + 4} text-anchor="end">
							{L.fold}
							{i + 1}
						</text>
						<g class="row {state}">
							<rect class="rowbg" x="0" y={ry} width={innerWidth} height={rowH} />
							<rect
								class="seg train"
								x={cx(f.trainStart)}
								y={ry}
								width={cx(f.trainEnd) - cx(f.trainStart)}
								height={rowH}
							/>
							{#if overlap > 0}
								<rect
									class="seg leak"
									x={cx(f.trainEnd - overlap)}
									y={ry}
									width={cx(f.trainEnd) - cx(f.trainEnd - overlap)}
									height="6"
								/>
							{/if}
							{#if f.testStart > f.trainEnd}
								<rect
									class="seg gap"
									x={cx(f.trainEnd)}
									y={ry}
									width={cx(f.testStart) - cx(f.trainEnd)}
									height={rowH}
								/>
							{/if}
							<rect
								class="seg test"
								x={cx(f.testStart)}
								y={ry}
								width={cx(f.testEnd) - cx(f.testStart)}
								height={rowH}
							/>
						</g>
					{/each}
					<text class="earlier" x="0" y={k * (rowH + 4) + 38}>{L.earlier}</text>
					<AxisX
						scale={x}
						innerHeight={k * (rowH + 4) - 4}
						tickValues={monthStarts
							.map((d) => d - originOf(0))
							.filter((r) => r >= foldsFrom && r <= N_ROWS)}
						format={(r) => monthFmt(originOf(0) + r)}
					/>
				{/snippet}
			</Chart>
			<Legend
				items={[
					{ label: L.legTrain, color: 'var(--series-1)', kind: 'swatch' },
					{ label: L.legLeak, color: 'var(--critical)', kind: 'swatch' },
					...(gap > 0
						? [{ label: L.legGap, color: 'var(--ink-2)', kind: 'swatch' as const, opacity: 0.5 }]
						: []),
					{ label: L.legTest, color: 'var(--series-2)', kind: 'swatch' }
				]}
			/>

			<p class="subtitle">{L.curveTitle}</p>
			<Chart label={L.curve} height={220} margin={{ ...MARGIN, bottom: 44 }}>
				{#snippet children({ innerWidth, innerHeight })}
					{@const all = curve.flatMap((c) => [c.recent, c.linear])}
					{@const x = scaleLinear().domain([0, MAX_GAP]).range([0, innerWidth])}
					{@const sy = scaleLinear()
						.domain([0, Math.ceil((Math.max(...all) + 10) / 20) * 20])
						.range([innerHeight, 0])}
					<AxisY scale={sy} {innerWidth} label={L.maeAxis} grid ticks={4} />
					<AxisX scale={x} {innerHeight} ticks={MAX_GAP} label={L.gapAxis} />
					<RuleX value={HONEST_GAP} xScale={x} {innerHeight} label={L.honest} side="right" />
					{#if gap !== HONEST_GAP}
						<RuleX value={gap} xScale={x} {innerHeight} color="var(--series-3)" dashed={false} />
					{/if}
					{#each MODEL_IDS as id (id)}
						<Line
							points={curve.map((c) => ({ x: c.gap, y: c[id] }))}
							xScale={x}
							yScale={sy}
							color={COLORS[id]}
							dashed={id === 'linear'}
							width={2}
						/>
						<circle class="mark" cx={x(gap)} cy={sy(curve[gap][id])} r="4.5" fill={COLORS[id]} />
					{/each}
				{/snippet}
			</Chart>
			<Legend
				items={[
					{ label: L.m.recent, color: COLORS.recent },
					{ label: L.m.linear, color: COLORS.linear, dashed: true },
					{ label: L.yours, color: 'var(--series-3)' }
				]}
			/>
		{/if}
	</div>

	<div class="readout">
		{#if mode === 'manual'}
			<Scoreboard
				metric={L.metric}
				yoursLabel={fill(L.yourSplit, { g: gap })}
				bestLabel={L.realUse}
				yours={yours.mae.recent}
				best={yoursReal.mae.recent}
				showGap={false}
				matchedText=""
				format={fmt1}
			/>
			<table class="tabular">
				<caption>{L.maeTitle}</caption>
				<thead>
					<tr>
						<th scope="col">{L.model}</th>
						<th scope="col">{L.colSplit}</th>
						<th scope="col">{L.colReal}</th>
					</tr>
				</thead>
				<tbody>
					{#each MODEL_IDS as id (id)}
						<tr>
							<th scope="row">{L.m[id]}</th>
							<td>{fmt1(yours.mae[id])}</td>
							<td>{fmt1(yoursReal.mae[id])}</td>
						</tr>
					{/each}
				</tbody>
			</table>
			<p class="warn" class:ok={overlap === 0}>{leakText}</p>
			<p class="note">
				{fill(L.dates, {
					a: rowLabel(yours.trainStart),
					b: rowLabel(yours.trainEnd - 1),
					c: rowLabel(yours.testStart),
					d: rowLabel(yours.testEnd - 1)
				})}
			</p>
			<p class="note">{L.realNote}</p>
		{:else}
			{#if fold}
				<p class="note" role="status">
					{fill(L.cvFold, {
						i: foldIndex + 1,
						k,
						nTrain: fold.trainEnd - fold.trainStart,
						g: gap,
						c: rowLabel(fold.testStart),
						d: rowLabel(fold.testEnd - 1)
					})}
				</p>
			{:else}
				<p class="note">{L.pending}</p>
			{/if}
			<p class="warn" class:ok={overlap === 0}>{leakText}</p>
			<table class="tabular folds">
				<caption>{L.maeTitle}</caption>
				<thead>
					<tr>
						<th scope="col">{L.fold}</th>
						{#each MODEL_IDS as id (id)}<th scope="col">{L.m[id]}</th>{/each}
					</tr>
				</thead>
				<tbody>
					{#each folds.slice(0, Math.max(0, foldIndex + 1)) as f, i (i)}
						<tr class:active={i === foldIndex}>
							<th scope="row">{i + 1}</th>
							{#each MODEL_IDS as id (id)}<td>{fmt1(f.mae[id])}</td>{/each}
						</tr>
					{/each}
					{#if done}
						<tr class="sum">
							<th scope="row">{L.mean}</th>
							{#each MODEL_IDS as id (id)}<td>{fmt1(cvMean(folds, id))}</td>{/each}
						</tr>
						<tr class="sd">
							<th scope="row">± {L.sd}</th>
							{#each MODEL_IDS as id (id)}<td>{fmt1(sdOf(folds.map((f) => f.mae[id])))}</td>{/each}
						</tr>
					{/if}
				</tbody>
			</table>
			{#if done}
				<p class="note result" role="status">
					{fill(L.winner, {
						g: gap,
						name: L.mThe[winner.best],
						a: fmt1(winner.a),
						b: fmt1(winner.b)
					})}
				</p>
				<p class="note">
					{fill(L.realLine, {
						a: fmt1(realWinner.r),
						b: fmt1(realWinner.l),
						name: L.mThe[realWinner.best]
					})}
					{winner.best === realWinner.best ? L.agree : L.disagree}
				</p>
			{/if}
		{/if}
	</div>
</div>

<style>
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
		grid-template-columns: minmax(0, 1.6fr) minmax(220px, 1fr);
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
	.subtitle {
		margin: 1rem 0 0;
		font-size: 0.9rem;
		font-weight: 600;
	}
	.band.train {
		fill: color-mix(in srgb, var(--series-1) 14%, transparent);
	}
	.band.gap {
		fill: color-mix(in srgb, var(--ink-2) 22%, transparent);
	}
	.band.test {
		fill: color-mix(in srgb, var(--series-2) 22%, transparent);
	}
	.future {
		fill: color-mix(in srgb, var(--series-2) 8%, transparent);
	}
	.cut {
		stroke: var(--ink);
		stroke-width: 1.5;
		stroke-dasharray: 4 3;
	}
	.cutlabel,
	.rowlabel,
	.earlier {
		font-size: 0.72rem;
		fill: var(--ink-2);
	}
	.origin.train {
		fill: var(--series-1);
	}
	.origin.test {
		fill: var(--series-2);
	}
	.rowbg {
		fill: var(--grid);
		opacity: 0.45;
	}
	.seg.train {
		fill: var(--series-1);
	}
	.seg.gap {
		fill: color-mix(in srgb, var(--ink-2) 55%, transparent);
	}
	.seg.test {
		fill: var(--series-2);
	}
	.seg.leak {
		fill: var(--critical);
	}
	.row.ghost .seg {
		opacity: 0.18;
	}
	.row.done .seg {
		opacity: 0.6;
	}
	.row.active .seg {
		opacity: 1;
	}
	.row.active .rowbg {
		stroke: var(--ink);
		stroke-width: 1.5;
		opacity: 1;
	}
	.mark {
		stroke: var(--surface);
		stroke-width: 1.5;
	}
	.readout {
		background: var(--surface-2);
		border-radius: 8px;
		padding: 0.8rem 1rem;
		display: grid;
		gap: 0.6rem;
	}
	.note {
		font-size: 0.85rem;
		color: var(--ink-2);
		margin: 0;
	}
	.note.result {
		color: var(--ink);
		font-weight: 600;
	}
	.warn {
		margin: 0;
		font-size: 0.88rem;
		color: var(--ink);
		border-left: 4px solid var(--critical);
		padding-left: 0.6rem;
	}
	.warn.ok {
		border-left-color: var(--series-3);
	}
	table {
		border-collapse: collapse;
		font-size: 0.9rem;
		width: 100%;
	}
	caption {
		text-align: left;
		font-size: 0.85rem;
		color: var(--ink-2);
		padding-bottom: 0.25rem;
	}
	th,
	td {
		padding: 0.2rem 0.4rem;
		text-align: right;
		border-bottom: 1px solid var(--grid);
	}
	th[scope='row'],
	thead th:first-child {
		text-align: left;
		font-weight: 600;
	}
	thead th {
		font-size: 0.8rem;
		color: var(--ink-2);
		font-weight: 600;
	}
	tr.active td,
	tr.active th {
		background: color-mix(in srgb, var(--series-2) 14%, transparent);
	}
	tr.sd th,
	tr.sd td {
		color: var(--ink-2);
	}
	tr.sum th,
	tr.sum td {
		font-weight: 700;
		border-top: 2px solid var(--axis);
	}
	@media (max-width: 720px) {
		.main {
			grid-template-columns: minmax(0, 1fr);
		}
	}
</style>

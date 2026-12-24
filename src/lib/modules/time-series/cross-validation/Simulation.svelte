<script lang="ts">
	import { scaleLinear } from 'd3';
	import { currentLang, fmt, t } from '#lib/i18n/index.ts';
	import { bikeRentals } from '#lib/data/series.ts';
	import { baselineForecast, mae, timeSeriesSplit } from '#lib/ml/timeseries.ts';
	import { etsForecast, etsHeuristicInit, etsRun, fitEts } from '#lib/ml/ets.ts';
	import { kFoldAssignment, meanOf, splitsFromAssignment, stdOf } from '#lib/ml/evaluation.ts';
	import { createRng } from '#lib/ml/rng.ts';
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
	import { python } from './python.ts';
	import WeeklyTotals from './WeeklyTotals.svelte';

	const y = bikeRentals.map((d) => d.y);
	const N = y.length;
	const PERIOD = 12;
	/** Shortest training window the handles can reach: two full seasons. */
	const MIN_TRAIN = 24;
	const Y_DOMAIN = [0, 112] as const;
	const HANDLE_Y = 7;
	const MARGIN = { top: 16, right: 16, bottom: 44, left: 52 };
	const START = { trainEnd: 72, testEnd: 84, k: 4, testSize: 12, gap: 0, windowLen: 48 };

	const text = {
		en: {
			window: 'Training window',
			expanding: 'Expanding',
			sliding: 'Sliding',
			folds: 'Folds',
			testSize: 'Test size (months)',
			gap: 'Gap (months)',
			windowLen: 'Window length (months)',
			layout: 'Fold layout',
			ordered: 'In time order',
			shuffled: 'Shuffled k-fold (wrong for time series)',
			xAxis: 'Year',
			yAxis: 'Rentals (thousands per month)',
			chart:
				'Line chart of 96 monthly bike rentals with the training window, the gap and the test window shaded, and the forecasts of seasonal naive and Holt-Winters over the test window.',
			chartFolds:
				'Line chart of 96 monthly bike rentals with the training window, gap and test window of the current fold and the forecasts of both models.',
			chartShuffled:
				'Line chart of 96 monthly bike rentals with the test months of the current shuffled fold marked.',
			foldsChart:
				'Diagram with one row per fold showing which months are used for training, which are skipped by the gap, and which are tested.',
			handleTrain: 'End of the training window: after {m}',
			handleTest: 'End of the test window: after {m}',
			hint: 'Drag the two round handles on the time axis. The left one ends the training window, the right one ends the test window. Arrow keys move a handle by one month, Shift by ten.',
			legData: 'monthly rentals',
			legTrain: 'training window',
			legGap: 'gap',
			legTest: 'test window',
			legSn: 'seasonal naive',
			legHw: 'Holt-Winters',
			legUnused: 'not used in this fold',
			legLeak: 'future in training',
			train: 'Train',
			test: 'Test',
			months: '{n} months',
			month1: '1 month',
			maeTitle: 'Test MAE (thousand rentals)',
			scoreMetric: 'Holt-Winters, MAE on the test months',
			yourSplit: 'Your single split',
			cvMean: '{k}-fold CV mean',
			youNote:
				'Move the cut and the single-split score changes. The cross-validation mean averages over {k} cuts.',
			youNoteDiff: 'Your split is {d} away from the cross-validation mean.',
			run: 'Run cross-validation',
			restart: 'Run again',
			pending: 'Press “Run cross-validation” to fill the folds one by one.',
			cvFold: 'Fold {i} of {k}: train on {nTrain} months, test on {nTest}{gap}.',
			cvGap: ', with a gap of {g}',
			fold: 'Fold',
			mean: 'Mean',
			sd: 'sd',
			winner: '{name} wins: its mean MAE is {d} lower.',
			tie: 'Both models score the same on average.',
			shortTrain:
				'The first training windows are shorter than two years. Holt-Winters needs two seasons to start well, so its early folds are shaky.',
			shuffledWarn:
				'Shuffled k-fold puts months from after the test months into the training set: the model would learn from the future it is meant to predict. Seasonal naive and Holt-Winters need an unbroken past, so they cannot be fitted on such folds. Only the layout is shown, without scores.',
			leakFold: 'Fold {i}: {n} of {m} training months lie after the first test month.',
			shuffledPending: 'Press “Run cross-validation” to draw the folds one by one.',
			reset: 'Reset',
			exMonthly: 'Bike rentals (monthly)',
			exWeekly: 'Next week’s total (gap)',
			scenarioMonthly:
				'96 months of bike rentals. Seasonal naive and Holt-Winters forecast the test months from the end of the training window.',
			scenarioWeekly:
				'A farm shop forecasts every day how many vegetable boxes it will sell in the next 7 days. Neighbouring rows share 6 of those days, so without a gap the last training rows already know part of the test period.'
		},
		de: {
			window: 'Trainingsfenster',
			expanding: 'Wachsend',
			sliding: 'Gleitend',
			folds: 'Folds',
			testSize: 'Testgröße (Monate)',
			gap: 'Lücke (Monate)',
			windowLen: 'Fensterlänge (Monate)',
			layout: 'Fold-Aufteilung',
			ordered: 'In zeitlicher Reihenfolge',
			shuffled: 'Gemischte k-fache Aufteilung (falsch für Zeitreihen)',
			xAxis: 'Jahr',
			yAxis: 'Ausleihen (Tausend pro Monat)',
			chart:
				'Liniendiagramm von 96 monatlichen Fahrradausleihen mit hinterlegtem Trainingsfenster, Lücke und Testfenster sowie den Prognosen von saisonalem Naiv und Holt-Winters im Testfenster.',
			chartFolds:
				'Liniendiagramm von 96 monatlichen Fahrradausleihen mit Trainingsfenster, Lücke und Testfenster des aktuellen Folds und den Prognosen beider Modelle.',
			chartShuffled:
				'Liniendiagramm von 96 monatlichen Fahrradausleihen, in dem die Testmonate des aktuellen gemischten Folds markiert sind.',
			foldsChart:
				'Diagramm mit einer Zeile pro Fold: welche Monate trainiert werden, welche die Lücke überspringt und welche getestet werden.',
			handleTrain: 'Ende des Trainingsfensters: nach {m}',
			handleTest: 'Ende des Testfensters: nach {m}',
			hint: 'Zieh die beiden runden Griffe auf der Zeitachse. Der linke beendet das Trainingsfenster, der rechte das Testfenster. Mit den Pfeiltasten verschiebst du einen Griff um einen Monat, mit Shift um zehn.',
			legData: 'Ausleihen pro Monat',
			legTrain: 'Trainingsfenster',
			legGap: 'Lücke',
			legTest: 'Testfenster',
			legSn: 'saisonal naiv',
			legHw: 'Holt-Winters',
			legUnused: 'in diesem Fold nicht genutzt',
			legLeak: 'Zukunft im Training',
			train: 'Training',
			test: 'Test',
			months: '{n} Monate',
			month1: '1 Monat',
			maeTitle: 'Test-MAE (Tausend Ausleihen)',
			scoreMetric: 'Holt-Winters, MAE auf den Testmonaten',
			yourSplit: 'Dein einzelner Split',
			cvMean: 'Mittel der {k}-fachen CV',
			youNote:
				'Verschiebst du den Schnitt, ändert sich der Fehler des einzelnen Splits. Die Kreuzvalidierung mittelt über {k} Schnitte.',
			youNoteDiff: 'Dein Split liegt {d} vom Mittel der Kreuzvalidierung entfernt.',
			run: 'Kreuzvalidierung starten',
			restart: 'Noch einmal',
			pending: 'Drück „Kreuzvalidierung starten“, um die Folds nacheinander zu füllen.',
			cvFold: 'Fold {i} von {k}: Training auf {nTrain} Monaten, Test auf {nTest}{gap}.',
			cvGap: ', mit einer Lücke von {g}',
			fold: 'Fold',
			mean: 'Mittel',
			sd: 'Std.',
			winner: '{name} gewinnt: Der mittlere MAE ist um {d} niedriger.',
			tie: 'Beide Modelle erreichen im Mittel denselben Fehler.',
			shortTrain:
				'Die ersten Trainingsfenster sind kürzer als zwei Jahre. Holt-Winters braucht zwei Saisons für einen guten Start, deshalb sind seine frühen Folds wackelig.',
			shuffledWarn:
				'Eine gemischte k-fache Aufteilung legt Monate nach den Testmonaten ins Training: Das Modell würde aus der Zukunft lernen, die es vorhersagen soll. Saisonal naiv und Holt-Winters brauchen eine lückenlose Vergangenheit und lassen sich auf solchen Folds gar nicht anpassen. Gezeigt wird nur das Layout, ohne Fehlerwerte.',
			leakFold: 'Fold {i}: {n} von {m} Trainingsmonaten liegen nach dem ersten Testmonat.',
			shuffledPending: 'Drück „Kreuzvalidierung starten“, um die Folds nacheinander zu zeichnen.',
			reset: 'Zurücksetzen',
			exMonthly: 'Fahrradverleih (monatlich)',
			exWeekly: 'Summe der nächsten Woche (Lücke)',
			scenarioMonthly:
				'96 Monate Fahrradverleih. Saisonal naiv und Holt-Winters sagen die Testmonate vom Ende des Trainingsfensters aus voraus.',
			scenarioWeekly:
				'Ein Hofladen sagt jeden Tag voraus, wie viele Gemüsekisten er in den nächsten 7 Tagen verkauft. Benachbarte Zeilen teilen sich 6 dieser Tage, ohne Lücke kennen die letzten Trainingszeilen also schon einen Teil des Testzeitraums.'
		}
	};

	const lang = $derived(currentLang());
	const L = $derived(text[lang]);
	const fill = (s: string, vars: Record<string, string | number>) =>
		s.replace(/\{(\w+)\}/g, (_, k) => String(vars[k]));
	const monthLabel = (m: number) =>
		new Date(Date.UTC(2017, m, 1)).toLocaleDateString(lang === 'de' ? 'de-DE' : 'en-US', {
			month: 'short',
			year: 'numeric',
			timeZone: 'UTC'
		});
	const count = (n: number) => (n === 1 ? L.month1 : fill(L.months, { n }));
	const fmt1 = (v: number) => fmt(lang, v, 2);

	let example = $state<'monthly' | 'weekly'>('monthly');
	let weeklyCode = $state('');
	const exampleOptions = $derived([
		{ value: 'monthly' as const, label: L.exMonthly },
		{ value: 'weekly' as const, label: L.exWeekly }
	]);
	function setExample(next: 'monthly' | 'weekly') {
		if (next === example) return;
		reset();
		mode = 'manual';
		example = next;
	}
	let mode = $state<'manual' | 'model'>('manual');
	let windowKind = $state<'expanding' | 'sliding'>('expanding');
	let layout = $state<'ordered' | 'shuffled'>('ordered');
	let k = $state(START.k);
	let testSize = $state(START.testSize);
	let gap = $state(START.gap);
	let windowLen = $state(START.windowLen);
	let trainEndRaw = $state(START.trainEnd);
	let testEndRaw = $state(START.testEnd);
	const stepper = new Stepper({ interval: 900 });
	$effect(() => () => stepper.pause());

	// --- A split and its score -------------------------------------------------------------

	interface Span {
		trainStart: number;
		trainEnd: number;
		testStart: number;
		testEnd: number;
	}
	interface Scored extends Span {
		sn: number[];
		hw: number[];
		snMae: number;
		hwMae: number;
	}

	/** Fits both models on the training months only and forecasts from the end of training over gap + test months. */
	function score(s: Span): Scored {
		const train = y.slice(s.trainStart, s.trainEnd);
		const actual = y.slice(s.testStart, s.testEnd);
		const h = s.testEnd - s.trainEnd;
		const skip = s.testStart - s.trainEnd;
		const sn = baselineForecast(train, h, 'seasonalNaive', PERIOD).slice(skip);
		const init = etsHeuristicInit(train, { trend: true, period: PERIOD });
		const params = fitEts(train, init, { trend: true, seasonal: true });
		const hw = etsForecast(etsRun(train, params, init), h).slice(skip);
		return { ...s, sn, hw, snMae: mae(actual, sn), hwMae: mae(actual, hw) };
	}

	// Handle positions, kept consistent with the gap slider.
	const trainEnd = $derived(Math.min(Math.max(trainEndRaw, MIN_TRAIN), N - gap - 1));
	const testEnd = $derived(Math.min(Math.max(testEndRaw, trainEnd + gap + 1), N));
	const trainStart = $derived(windowKind === 'sliding' ? Math.max(0, trainEnd - windowLen) : 0);
	const yourSpan = $derived<Span>({
		trainStart,
		trainEnd,
		testStart: trainEnd + gap,
		testEnd
	});
	const yours = $derived(score(yourSpan));

	const cvFolds = $derived(
		timeSeriesSplit(N, k, {
			testSize,
			gap,
			maxTrainSize: windowKind === 'sliding' ? windowLen : undefined
		})
			.filter((f) => f.train.length >= PERIOD)
			.map((f) =>
				score({
					trainStart: f.train[0],
					trainEnd: f.train[f.train.length - 1] + 1,
					testStart: f.test[0],
					testEnd: f.test[f.test.length - 1] + 1
				})
			)
	);
	const snScores = $derived(cvFolds.map((f) => f.snMae));
	const hwScores = $derived(cvFolds.map((f) => f.hwMae));
	const cvMean = $derived(meanOf(hwScores));
	const shortTrain = $derived(cvFolds.some((f) => f.trainEnd - f.trainStart < MIN_TRAIN));

	// Shuffled k-fold: months dealt to folds at random (seeded). Only the layout, no scores.
	const shuffledFolds = $derived.by(() => {
		const rng = createRng(11);
		const a = kFoldAssignment(N, k);
		for (let i = a.length - 1; i > 0; i--) {
			const j = Math.floor(rng.next() * (i + 1));
			[a[i], a[j]] = [a[j], a[i]];
		}
		return splitsFromAssignment(a, k).map((s) => {
			const first = Math.min(...s.test);
			const testSet = new Set(s.test);
			return {
				testSet,
				first,
				future: s.train.filter((i) => i > first).length,
				nTrain: s.train.length
			};
		});
	});

	// --- Playback: step 0 shows no fold yet, step i shows fold i -----------------------------
	const settingsKey = $derived([layout, windowKind, k, testSize, gap, windowLen, mode].join('|'));
	$effect(() => {
		void settingsKey;
		stepper.load(k + 1, { play: false });
	});
	const foldIndex = $derived(mode === 'model' ? stepper.index - 1 : -1);
	const done = $derived(mode === 'model' ? stepper.index === k : false);
	const fold = $derived(layout === 'ordered' && foldIndex >= 0 ? cvFolds[foldIndex] : null);
	const shownCount = $derived(Math.max(0, foldIndex + 1));
	const fitted = $derived(cvFolds.slice(0, shownCount));
	const sdOf = (v: number[]) => (v.length ? stdOf(v) : 0);

	function run() {
		stepper.load(k + 1);
	}
	function reset() {
		stepper.pause();
		trainEndRaw = START.trainEnd;
		testEndRaw = START.testEnd;
		k = START.k;
		testSize = START.testSize;
		gap = START.gap;
		windowLen = START.windowLen;
		windowKind = 'expanding';
		layout = 'ordered';
	}

	// --- Handles ----------------------------------------------------------------------------
	const handles = $derived<Point[]>([
		{ x: trainEnd, y: HANDLE_Y },
		{ x: testEnd, y: HANDLE_Y }
	]);
	function setHandles(next: Point[]) {
		const moved = next.findIndex((p, i) => p.x !== handles[i].x);
		if (moved < 0) return;
		const x = Math.round(next[moved].x);
		if (moved === 0) {
			const te = Math.min(Math.max(x, MIN_TRAIN), N - gap - 1);
			trainEndRaw = te;
			testEndRaw = Math.max(testEnd, te + gap + 1);
		} else {
			testEndRaw = Math.min(Math.max(x, trainEnd + gap + 1), N);
		}
	}

	let boxWidth = $state(0);
	const chartHeight = $derived(Math.round(Math.min(Math.max(boxWidth * 0.55, 260), 380)));
	const yearTicks = Array.from({ length: N / 12 }, (_, i) => i * 12);
	const yearFmt = (v: number) => String(2017 + v / 12);

	const modeOptions = $derived([
		{ value: 'manual' as const, label: t(lang, 'fit.manual') },
		{ value: 'model' as const, label: t(lang, 'fit.model') }
	]);
	const windowOptions = $derived([
		{ value: 'expanding' as const, label: L.expanding },
		{ value: 'sliding' as const, label: L.sliding }
	]);
	const layoutOptions = $derived([
		{ value: 'ordered' as const, label: L.ordered },
		{ value: 'shuffled' as const, label: L.shuffled }
	]);

	const shownSpan = $derived<Scored | null>(mode === 'manual' ? yours : fold);
	const legendItems = $derived([
		{ label: L.legData, color: 'var(--series-1)' },
		...(layout === 'shuffled' && mode === 'model'
			? [{ label: L.legTest, color: 'var(--series-2)', kind: 'swatch' as const, opacity: 0.35 }]
			: [
					{ label: L.legTrain, color: 'var(--series-1)', kind: 'swatch' as const, opacity: 0.25 },
					...(gap > 0
						? [{ label: L.legGap, color: 'var(--ink-2)', kind: 'swatch' as const, opacity: 0.35 }]
						: []),
					{ label: L.legTest, color: 'var(--series-2)', kind: 'swatch' as const, opacity: 0.35 },
					{ label: L.legSn, color: 'var(--ink-2)', dashed: true },
					{ label: L.legHw, color: 'var(--series-7)' }
				])
	]);
	const foldLegend = $derived(
		layout === 'shuffled'
			? [
					{ label: L.legTrain, color: 'var(--series-1)', kind: 'swatch' as const },
					{ label: L.legLeak, color: 'var(--critical)', kind: 'swatch' as const },
					{ label: L.legTest, color: 'var(--series-2)', kind: 'swatch' as const }
				]
			: [
					{ label: L.legUnused, color: 'var(--grid)', kind: 'swatch' as const },
					{ label: L.legTrain, color: 'var(--series-1)', kind: 'swatch' as const },
					...(gap > 0
						? [{ label: L.legGap, color: 'var(--ink-2)', kind: 'swatch' as const, opacity: 0.5 }]
						: []),
					{ label: L.legTest, color: 'var(--series-2)', kind: 'swatch' as const }
				]
	);
	const winner = $derived.by(() => {
		const sn = meanOf(snScores);
		const hw = meanOf(hwScores);
		if (Math.abs(sn - hw) < 0.005) return L.tie;
		return fill(L.winner, {
			name: hw < sn ? L.legHw : L.legSn,
			d: fmt1(Math.abs(sn - hw))
		});
	});
	const range = (n: number) => [...Array(n).keys()];
	const rowH = 20;
	const foldsHeight = $derived(MARGIN.top + k * (rowH + 4) + 30);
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
		<p class="note scenario">{example === 'weekly' ? L.scenarioWeekly : L.scenarioMonthly}</p>
	</div>
	{#if example === 'weekly'}
		<WeeklyTotals bind:code={weeklyCode} />
	{:else}
		<div class="controls">
			<div class="field">
				<span class="label">{t(lang, 'fit.mode')}</span>
				<SegmentedControl label={t(lang, 'fit.mode')} options={modeOptions} bind:value={mode} />
			</div>
			{#if !(mode === 'model' && layout === 'shuffled')}
				<div class="field">
					<span class="label">{L.window}</span>
					<SegmentedControl label={L.window} options={windowOptions} bind:value={windowKind} />
				</div>
			{/if}
			{#if mode === 'model'}
				<div class="field wide">
					<span class="label">{L.layout}</span>
					<SegmentedControl label={L.layout} options={layoutOptions} bind:value={layout} />
				</div>
			{/if}
		</div>
		<div class="controls">
			<Slider label={L.folds} bind:value={k} min={2} max={6} />
			{#if !(mode === 'model' && layout === 'shuffled')}
				<Slider label={L.testSize} bind:value={testSize} min={3} max={12} />
				<Slider label={L.gap} bind:value={gap} min={0} max={6} />
				{#if windowKind === 'sliding'}
					<Slider label={L.windowLen} bind:value={windowLen} min={24} max={60} />
				{/if}
			{/if}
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
				<Chart
					label={mode === 'manual'
						? L.chart
						: layout === 'shuffled'
							? L.chartShuffled
							: L.chartFolds}
					height={chartHeight}
					margin={MARGIN}
				>
					{#snippet children({ innerWidth, innerHeight })}
						{@const x = scaleLinear().domain([0, N]).range([0, innerWidth])}
						{@const sy = scaleLinear().domain(Y_DOMAIN).range([innerHeight, 0])}
						{@const yHandle = scaleLinear().domain(Y_DOMAIN).range([innerHeight, 0])}
						<AxisY scale={sy} {innerWidth} label={L.yAxis} grid ticks={5} />
						<AxisX
							scale={x}
							{innerHeight}
							tickValues={yearTicks}
							format={yearFmt}
							label={L.xAxis}
						/>
						{#if shownSpan}
							<rect
								class="band train"
								x={x(shownSpan.trainStart)}
								y="0"
								width={x(shownSpan.trainEnd) - x(shownSpan.trainStart)}
								height={innerHeight}
							/>
							{#if shownSpan.testStart > shownSpan.trainEnd}
								<rect
									class="band gap"
									x={x(shownSpan.trainEnd)}
									y="0"
									width={x(shownSpan.testStart) - x(shownSpan.trainEnd)}
									height={innerHeight}
								/>
							{/if}
							<rect
								class="band test"
								x={x(shownSpan.testStart)}
								y="0"
								width={x(shownSpan.testEnd) - x(shownSpan.testStart)}
								height={innerHeight}
							/>
						{:else if mode === 'model' && layout === 'shuffled' && foldIndex >= 0}
							{#each [...shuffledFolds[foldIndex].testSet] as m (m)}
								<rect class="band test" x={x(m)} y="0" width={x(1) - x(0)} height={innerHeight} />
							{/each}
						{/if}
						<Line
							points={y.map((v, i) => ({ x: i + 0.5, y: v }))}
							xScale={x}
							yScale={sy}
							color="var(--series-1)"
							width={2}
						/>
						{#if shownSpan}
							<Line
								points={shownSpan.sn.map((v, i) => ({ x: shownSpan.testStart + i + 0.5, y: v }))}
								xScale={x}
								yScale={sy}
								color="var(--ink-2)"
								dashed
								width={2.5}
							/>
							<Line
								points={shownSpan.hw.map((v, i) => ({ x: shownSpan.testStart + i + 0.5, y: v }))}
								xScale={x}
								yScale={sy}
								color="var(--series-7)"
								width={2.5}
							/>
						{/if}
						{#if mode === 'manual'}
							<DraggablePoints
								bind:points={() => handles, setHandles}
								xScale={x}
								yScale={yHandle}
								{innerWidth}
								{innerHeight}
								stepX={1}
								radius={8}
								color="var(--series-3)"
								describe={(p) =>
									p.x === handles[0].x
										? fill(L.handleTrain, { m: monthLabel(p.x - 1) })
										: fill(L.handleTest, { m: monthLabel(p.x - 1) })}
							/>
						{/if}
					{/snippet}
				</Chart>
				{#if mode === 'manual'}<p class="hint">{L.hint}</p>{/if}
				<Legend items={legendItems} />

				{#if mode === 'model'}
					<Chart label={L.foldsChart} height={foldsHeight} margin={{ ...MARGIN, bottom: 30 }}>
						{#snippet children({ innerWidth })}
							{@const x = scaleLinear().domain([0, N]).range([0, innerWidth])}
							{@const cell = Math.max(0.5, x(1) - x(0))}
							{#each range(k) as i (i)}
								{@const ry = i * (rowH + 4)}
								{@const state = i < foldIndex ? 'done' : i === foldIndex ? 'active' : 'ghost'}
								<text class="rowlabel" x="-8" y={ry + rowH / 2 + 4} text-anchor="end">
									{L.fold}
									{i + 1}
								</text>
								<g class="row {state}">
									<rect class="rowbg" x="0" y={ry} width={innerWidth} height={rowH} />
									{#if layout === 'ordered'}
										{@const f = cvFolds[i]}
										{#if f}
											<rect
												class="seg train"
												x={x(f.trainStart)}
												y={ry}
												width={x(f.trainEnd) - x(f.trainStart)}
												height={rowH}
											/>
											{#if f.testStart > f.trainEnd}
												<rect
													class="seg gap"
													x={x(f.trainEnd)}
													y={ry}
													width={x(f.testStart) - x(f.trainEnd)}
													height={rowH}
												/>
											{/if}
											<rect
												class="seg test"
												x={x(f.testStart)}
												y={ry}
												width={x(f.testEnd) - x(f.testStart)}
												height={rowH}
											/>
										{/if}
									{:else}
										{#each range(N) as m (m)}
											{@const isTest = shuffledFolds[i].testSet.has(m)}
											<rect
												class="seg {isTest ? 'test' : 'train'}"
												x={x(m)}
												y={ry}
												width={cell}
												height={rowH}
											/>
											{#if !isTest && m > shuffledFolds[i].first}
												<rect class="seg leak" x={x(m)} y={ry} width={cell} height="6" />
											{/if}
										{/each}
									{/if}
								</g>
							{/each}
							<AxisX
								scale={x}
								innerHeight={k * (rowH + 4) - 4}
								tickValues={yearTicks}
								format={yearFmt}
							/>
						{/snippet}
					</Chart>
					<Legend items={foldLegend} />
				{/if}
			</div>

			<div class="readout">
				{#if mode === 'manual'}
					<Scoreboard
						metric={L.scoreMetric}
						yoursLabel={L.yourSplit}
						bestLabel={fill(L.cvMean, { k })}
						yours={yours.hwMae}
						best={cvMean}
						showGap={false}
						matchedText=""
						format={fmt1}
					/>
					<table class="tabular">
						<caption>{L.maeTitle}</caption>
						<tbody>
							<tr>
								<th scope="row">{L.legSn}</th>
								<td>{fmt1(yours.snMae)}</td>
							</tr>
							<tr>
								<th scope="row">{L.legHw}</th>
								<td>{fmt1(yours.hwMae)}</td>
							</tr>
						</tbody>
					</table>
					<p class="note">
						{L.train}: {monthLabel(yours.trainStart)} – {monthLabel(yours.trainEnd - 1)} ({count(
							yours.trainEnd - yours.trainStart
						)})<br />
						{L.test}: {monthLabel(yours.testStart)} – {monthLabel(yours.testEnd - 1)} ({count(
							yours.testEnd - yours.testStart
						)})
					</p>
					<p class="note">
						{fill(L.youNote, { k })}
						{fill(L.youNoteDiff, { d: fmt1(Math.abs(yours.hwMae - cvMean)) })}
					</p>
				{:else if layout === 'shuffled'}
					<p class="warn">{L.shuffledWarn}</p>
					{#if foldIndex >= 0}
						{@const s = shuffledFolds[foldIndex]}
						<p class="note" role="status">
							{fill(L.leakFold, { i: foldIndex + 1, n: s.future, m: s.nTrain })}
						</p>
					{:else}
						<p class="note">{L.shuffledPending}</p>
					{/if}
				{:else}
					{#if fold}
						<p class="note" role="status">
							{fill(L.cvFold, {
								i: foldIndex + 1,
								k,
								nTrain: fold.trainEnd - fold.trainStart,
								nTest: fold.testEnd - fold.testStart,
								gap: gap > 0 ? fill(L.cvGap, { g: gap }) : ''
							})}
						</p>
					{:else}
						<p class="note">{L.pending}</p>
					{/if}
					<table class="tabular folds">
						<caption>{L.maeTitle}</caption>
						<thead>
							<tr>
								<th scope="col">{L.fold}</th>
								<th scope="col">{L.legSn}</th>
								<th scope="col">{L.legHw}</th>
							</tr>
						</thead>
						<tbody>
							{#each fitted as f, i (i)}
								<tr class:active={i === foldIndex}>
									<th scope="row">{i + 1}</th>
									<td>{fmt1(f.snMae)}</td>
									<td>{fmt1(f.hwMae)}</td>
								</tr>
							{/each}
							{#if done}
								<tr class="sum">
									<th scope="row">{L.mean}</th>
									<td>{fmt1(meanOf(snScores))}</td>
									<td>{fmt1(meanOf(hwScores))}</td>
								</tr>
								<tr class="sd">
									<th scope="row">± {L.sd}</th>
									<td>{fmt1(sdOf(snScores))}</td>
									<td>{fmt1(sdOf(hwScores))}</td>
								</tr>
							{/if}
						</tbody>
					</table>
					{#if done}<p class="note result" role="status">{winner}</p>{/if}
					{#if shortTrain}<p class="note">{L.shortTrain}</p>{/if}
				{/if}
			</div>
		</div>
	{/if}
</div>

<PythonPanel
	code={example === 'weekly'
		? weeklyCode
		: python({
				y,
				mode,
				window: windowKind,
				folds: k,
				testSize,
				gap,
				windowLen,
				trainStart,
				trainEnd,
				testEnd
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
		grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
		gap: 0.75rem 1.5rem;
		align-items: end;
	}
	.field {
		display: grid;
		gap: 0.25rem;
		justify-items: start;
	}
	.field.wide {
		grid-column: 1 / -1;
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
	.band.train {
		fill: color-mix(in srgb, var(--series-1) 14%, transparent);
	}
	.band.gap {
		fill: color-mix(in srgb, var(--ink-2) 22%, transparent);
	}
	.band.test {
		fill: color-mix(in srgb, var(--series-2) 22%, transparent);
	}
	.rowlabel {
		font-size: 0.75rem;
		fill: var(--ink-2);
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
		font-size: 0.9rem;
		color: var(--ink);
		border-left: 4px solid var(--critical);
		padding-left: 0.6rem;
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

<script lang="ts">
	import { scaleLinear, scaleLog } from 'd3';
	import { currentLang, fmt, t } from '#lib/i18n/index.ts';
	import { fitPoly, msePoly, predictPoly } from '#lib/ml/poly.ts';
	import type { LinearModel } from '#lib/ml/linear.ts';
	import { expectedTestMse, kFold, meanOf, stdOf } from '#lib/ml/evaluation.ts';
	import { createRng } from '#lib/ml/rng.ts';
	import {
		fuelConsumption,
		fuelTruth,
		speedToU,
		FUEL_NOISE_SD,
		SPEED_DOMAIN,
		CONSUMPTION_DOMAIN
	} from '#lib/data/synthetic.ts';
	import Chart from '#lib/viz/Chart.svelte';
	import AxisX from '#lib/viz/AxisX.svelte';
	import AxisY from '#lib/viz/AxisY.svelte';
	import Line from '#lib/viz/Line.svelte';
	import Legend from '#lib/viz/Legend.svelte';
	import Slider from '#lib/ui/Slider.svelte';
	import Button from '#lib/ui/Button.svelte';
	import SegmentedControl from '#lib/ui/SegmentedControl.svelte';
	import Scoreboard from '#lib/ui/Scoreboard.svelte';
	import PlayControls from '#lib/ui/PlayControls.svelte';
	import { Stepper } from '#lib/ui/stepper.svelte.ts';
	import PythonPanel from '#lib/python/PythonPanel.svelte';
	import { python } from './python.ts';
	import Degree from './Degree.svelte';

	const MAX_DEGREE = 8;
	const START_DEGREE = 2;
	const START_K = 5;
	const TEST_SIZE = 6;
	const MAX_DOTS = 40;
	const K_OPTIONS = [2, 3, 5, 10, 30];
	const clipId = 'cv-clip';

	const text = {
		en: {
			degree: 'Degree of the polynomial',
			hint: 'Click a car (or focus it and press Space) to move it between training and test set.',
			random: 'Random split (6 test cars)',
			record: 'Record this split',
			folds: 'Number of folds K',
			run: 'Run cross-validation',
			runAgain: 'Run again',
			xAxis: 'Speed (km/h)',
			yAxis: 'Consumption (l/100 km)',
			chart:
				'Scatter plot of speed against fuel consumption for 30 cars. Training cars are filled dots, test cars are rings, with the fitted curve and the error of each test car.',
			pointLabel: 'Car {i}: {s} km/h, {c} l/100 km, {role}. Press Space to switch.',
			roleTrain: 'training',
			roleTest: 'test',
			legTrain: 'training cars',
			legTest: 'test cars',
			legFit: 'fitted on the training cars',
			legPast: 'fits of earlier folds',
			legTruth: 'true curve',
			truthShow: 'Show the true curve',
			estChartYou:
				'Dot chart on a logarithmic axis: the test error estimate of each split you tried, a dashed line for the true error and a line for the 5-fold cross-validation estimate.',
			estChartAlgo:
				'Bar chart on a logarithmic axis: the test error of each fold, a line for their mean, a band of one standard deviation and a dashed line for the true error.',
			estTitleYou: 'Error estimates (log scale): one dot per split',
			estTitleAlgo: 'Error of each fold (log scale)',
			xSplit: 'split number',
			xFold: 'fold',
			legSplits: 'your splits',
			legCv5: '5-fold CV estimate',
			legTrue: 'true error',
			legFold: 'fold error',
			legMean: 'CV estimate (mean)',
			legSd: '± 1 standard deviation',
			splitTitle: 'Split {n}: test MSE {v}',
			foldTitle: 'Fold {n}: test MSE {v}',
			metricDist: 'Distance from the true error',
			yourSplit: 'Your split',
			cv5: '5-fold CV',
			cvK: '{k}-fold CV',
			typical: 'Typical single split',
			scoreNote:
				'The shorter bar is the better estimate. “Typical single split” is the average distance over 200 random splits with 6 test cars.',
			rowTest: 'Test MSE of your split ({n} cars)',
			rowTrain: 'Training MSE ({n} cars)',
			rowTrue: 'True error on new cars',
			rowTrainAll: 'Training MSE on all 30 cars',
			trueHelp:
				'Known only because the data are synthetic: the expected squared error of the model fitted on all 30 cars, on new cars.',
			invalid: 'Choose at least one test car and leave at least {m} training cars.',
			cvResult: '{k}-fold CV estimate',
			cvPending: 'Press “Run cross-validation” to step through the folds.',
			cvFold: 'Fold {i} of {k}: {nTest} test cars, {nTrain} training cars',
			cvLoo: 'With K = 30 every car is a test set of its own (leave-one-out).',
			rowFold: 'Test MSE of this fold',
			exEstimate: 'Error estimate',
			exDegree: 'Choosing the degree',
			scenarioEstimate: '30 cars: how close does one split, or K folds, get to the true error?',
			scenarioDegree:
				'The same 30 cars: which degree should the polynomial have? Training error always says “higher”.'
		},
		de: {
			degree: 'Grad des Polynoms',
			hint: 'Klick auf ein Auto (oder fokussiere es und drück die Leertaste), um es zwischen Trainings- und Testmenge zu wechseln.',
			random: 'Zufälliger Split (6 Testautos)',
			record: 'Diesen Split festhalten',
			folds: 'Anzahl der Folds K',
			run: 'Kreuzvalidierung starten',
			runAgain: 'Nochmal starten',
			xAxis: 'Tempo (km/h)',
			yAxis: 'Verbrauch (l/100 km)',
			chart:
				'Streudiagramm von Tempo gegen Kraftstoffverbrauch für 30 Autos. Trainingsautos sind gefüllte Punkte, Testautos Ringe, dazu die angepasste Kurve und der Fehler jedes Testautos.',
			pointLabel: 'Auto {i}: {s} km/h, {c} l/100 km, {role}. Leertaste zum Wechseln.',
			roleTrain: 'Training',
			roleTest: 'Test',
			legTrain: 'Trainingsautos',
			legTest: 'Testautos',
			legFit: 'auf den Trainingsautos angepasst',
			legPast: 'Kurven früherer Folds',
			legTruth: 'wahre Kurve',
			truthShow: 'Wahre Kurve zeigen',
			estChartYou:
				'Punktdiagramm mit logarithmischer Achse: die geschätzte Testfehler jedes Splits, den du probiert hast, eine gestrichelte Linie für den wahren Fehler und eine Linie für die Schätzung der 5-fachen Kreuzvalidierung.',
			estChartAlgo:
				'Balkendiagramm mit logarithmischer Achse: der Testfehler jedes Folds, eine Linie für ihren Mittelwert, ein Band von einer Standardabweichung und eine gestrichelte Linie für den wahren Fehler.',
			estTitleYou: 'Fehlerschätzungen (logarithmisch): ein Punkt pro Split',
			estTitleAlgo: 'Fehler jedes Folds (logarithmisch)',
			xSplit: 'Nummer des Splits',
			xFold: 'Fold',
			legSplits: 'deine Splits',
			legCv5: 'Schätzung 5-fache KV',
			legTrue: 'wahrer Fehler',
			legFold: 'Fehler des Folds',
			legMean: 'KV-Schätzung (Mittelwert)',
			legSd: '± 1 Standardabweichung',
			splitTitle: 'Split {n}: Test-MSE {v}',
			foldTitle: 'Fold {n}: Test-MSE {v}',
			metricDist: 'Abstand zum wahren Fehler',
			yourSplit: 'Dein Split',
			cv5: '5-fache KV',
			cvK: '{k}-fache KV',
			typical: 'Typischer Einzel-Split',
			scoreNote:
				'Der kürzere Balken ist die bessere Schätzung. „Typischer Einzel-Split“ ist der mittlere Abstand über 200 zufällige Splits mit 6 Testautos. KV = Kreuzvalidierung.',
			rowTest: 'Test-MSE deines Splits ({n} Autos)',
			rowTrain: 'Trainings-MSE ({n} Autos)',
			rowTrue: 'Wahrer Fehler auf neuen Autos',
			rowTrainAll: 'Trainings-MSE auf allen 30 Autos',
			trueHelp:
				'Nur bekannt, weil die Daten synthetisch sind: der erwartete quadratische Fehler des auf allen 30 Autos angepassten Modells auf neuen Autos.',
			invalid: 'Wähle mindestens ein Testauto und lass mindestens {m} Trainingsautos übrig.',
			cvResult: 'Schätzung der {k}-fachen KV',
			cvPending: 'Drück „Kreuzvalidierung starten“, um die Folds durchzugehen.',
			cvFold: 'Fold {i} von {k}: {nTest} Testautos, {nTrain} Trainingsautos',
			cvLoo: 'Bei K = 30 ist jedes Auto einmal allein die Testmenge (Leave-one-out).',
			rowFold: 'Test-MSE dieses Folds',
			exEstimate: 'Fehlerschätzung',
			exDegree: 'Grad wählen',
			scenarioEstimate:
				'30 Autos: Wie nah kommt ein einzelner Split, wie nah kommen K Folds an den wahren Fehler?',
			scenarioDegree:
				'Dieselben 30 Autos: Welchen Grad soll das Polynom haben? Der Trainingsfehler sagt immer „höher“.'
		}
	};

	const lang = $derived(currentLang());
	const L = $derived(text[lang]);
	const fill = (s: string, vars: Record<string, string | number>) =>
		s.replace(/\{(\w+)\}/g, (_, k) => String(vars[k]));

	// --- data and models -------------------------------------------------------------------
	const data = fuelConsumption();
	const N = data.length;
	const speeds = data.map((d) => d.speed);
	const cons = data.map((d) => d.consumption);
	const us = speeds.map(speedToU);
	const allIdx = Array.from({ length: N }, (_, i) => i);

	function fitOn(train: number[], d: number): LinearModel | null {
		if (train.length < d + 1) return null;
		return fitPoly(
			train.map((i) => us[i]),
			train.map((i) => cons[i]),
			d
		);
	}
	function mseOn(m: LinearModel, idx: number[]) {
		return msePoly(
			m,
			idx.map((i) => us[i]),
			idx.map((i) => cons[i])
		);
	}
	const complement = (test: number[]) => allIdx.filter((i) => !test.includes(i));
	const trueErrorOf = (m: LinearModel) =>
		expectedTestMse((s) => predictPoly(m, speedToU(s)), fuelTruth, FUEL_NOISE_SD, SPEED_DOMAIN);

	/** The model fitted on all 30 cars, for every degree, and its true error. */
	const fullFits = Array.from({ length: MAX_DEGREE }, (_, k) => fitOn(allIdx, k + 1)!);
	const trueErrs = fullFits.map(trueErrorOf);
	const trainAll = fullFits.map((m) => mseOn(m, allIdx));

	function randomTest(seed: number): number[] {
		const rng = createRng(seed);
		const order = [...allIdx];
		for (let i = N - 1; i > 0; i--) {
			const j = Math.floor(rng.next() * (i + 1));
			[order[i], order[j]] = [order[j], order[i]];
		}
		return order.slice(0, TEST_SIZE).sort((a, b) => a - b);
	}

	function cvRunOf(k: number, d: number) {
		const folds = kFold(N, k).map((s) => {
			const model = fitOn(s.train, d)!;
			return { ...s, model, mse: mseOn(model, s.test) };
		});
		const mses = folds.map((f) => f.mse);
		return { folds, mses, mean: meanOf(mses), sd: stdOf(mses) };
	}

	// --- state -----------------------------------------------------------------------------
	const first = randomTest(1);
	let example = $state<'estimate' | 'degree'>('estimate');
	let degreeCode = $state('');
	const exampleOptions = $derived([
		{ value: 'estimate' as const, label: L.exEstimate },
		{ value: 'degree' as const, label: L.exDegree }
	]);
	function setExample(next: 'estimate' | 'degree') {
		if (next === example) return;
		example = next;
		reset();
		mode = 'manual';
	}
	let mode = $state<'manual' | 'model'>('manual');
	let degree = $state(START_DEGREE);
	let seed = $state(1);
	let testSet = $state<number[]>(first);
	let splits = $state<number[][]>([first]);
	let k = $state(START_K);
	let ran = $state(false);
	let showTruth = $state<'on' | 'off'>('off');
	const stepper = new Stepper({ interval: 600 });

	$effect(() => () => stepper.pause());
	$effect(() => {
		if (mode === 'manual') stepper.pause();
	});

	const key = (s: number[]) => s.join(',');
	const trueErr = $derived(trueErrs[degree - 1]);

	// You mode
	const trainSet = $derived(complement(testSet));
	const youModel = $derived(testSet.length > 0 ? fitOn(trainSet, degree) : null);
	const youTestMse = $derived(youModel ? mseOn(youModel, testSet) : null);
	const youTrainMse = $derived(youModel ? mseOn(youModel, trainSet) : null);
	const estimates = $derived(
		splits.map((s) => {
			const m = fitOn(complement(s), degree);
			return m ? mseOn(m, s) : NaN;
		})
	);
	const cv5 = $derived(cvRunOf(5, degree));
	const lastRecorded = $derived(key(splits[splits.length - 1]));
	const canRecord = $derived(youModel !== null && key(testSet) !== lastRecorded);
	/** Average distance from the true error of a single random split with 6 test cars. */
	const typical = $derived(
		meanOf(
			Array.from({ length: 200 }, (_, i) => {
				const s = randomTest(1000 + i);
				return Math.abs(mseOn(fitOn(complement(s), degree)!, s) - trueErr);
			})
		)
	);

	function setTest(next: number[]) {
		testSet = next;
	}
	function toggle(i: number) {
		setTest(
			testSet.includes(i) ? testSet.filter((j) => j !== i) : [...testSet, i].sort((a, b) => a - b)
		);
	}
	function record() {
		if (!canRecord) return;
		splits = [...splits, [...testSet]].slice(-MAX_DOTS);
	}
	function randomSplit() {
		seed += 1;
		setTest(randomTest(seed));
		record();
	}

	// Algorithm mode
	const cvRun = $derived(cvRunOf(k, degree));
	/** Step 0 shows no fold yet; step i shows fold i. */
	const foldIndex = $derived(ran ? stepper.index - 1 : -1);
	const fold = $derived(foldIndex >= 0 ? cvRun.folds[foldIndex] : null);
	const done = $derived(ran && stepper.atEnd);

	function resetRun() {
		ran = false;
		stepper.load(0, { play: false });
	}
	function setDegree(v: number) {
		degree = v;
		resetRun();
	}
	function setK(v: number) {
		k = v;
		resetRun();
	}
	function run() {
		ran = true;
		stepper.interval = k >= 10 ? 220 : 600;
		stepper.load(k + 1);
	}
	function reset() {
		stepper.pause();
		degree = START_DEGREE;
		k = START_K;
		seed = 1;
		testSet = first;
		splits = [first];
		showTruth = 'off';
		resetRun();
	}

	// --- drawing helpers ---------------------------------------------------------------------
	function curve(m: LinearModel) {
		const [s0, s1] = SPEED_DOMAIN;
		return Array.from({ length: 121 }, (_, i) => {
			const s = s0 + ((s1 - s0) * i) / 120;
			return { x: s, y: predictPoly(m, speedToU(s)) };
		});
	}
	const truthCurve = Array.from({ length: 41 }, (_, i) => {
		const s = SPEED_DOMAIN[0] + ((SPEED_DOMAIN[1] - SPEED_DOMAIN[0]) * i) / 40;
		return { x: s, y: fuelTruth(s) };
	});

	/** Log-scale domain containing the values and the true error. */
	function logDomain(values: number[]): [number, number] {
		const v = values.filter((x) => Number.isFinite(x) && x > 0);
		const lo = Math.max(Math.min(...v) / 1.6, trueErr / 40);
		const hi = Math.max(Math.max(...v) * 1.6, lo * 4);
		return [lo, hi];
	}
	function logTicks([lo, hi]: [number, number]) {
		const steps = hi / lo > 300 ? [1] : [1, 2, 5];
		const out: number[] = [];
		for (let p = Math.floor(Math.log10(lo)); p <= Math.ceil(Math.log10(hi)); p++)
			for (const s of steps) {
				const v = s * 10 ** p;
				if (v >= lo && v <= hi) out.push(Number(v.toPrecision(2)));
			}
		return out;
	}
	const sup = (n: number) =>
		String(n).replace(/[-\d]/g, (c) => '⁻⁰¹²³⁴⁵⁶⁷⁸⁹'[c === '-' ? 0 : Number(c) + 1]);
	function fmtMse(v: number) {
		if (!Number.isFinite(v)) return '∞';
		if (v < 1e5) return fmt(lang, v, v < 1 ? 3 : v < 100 ? 2 : 1);
		const e = Math.floor(Math.log10(v));
		return `${fmt(lang, v / 10 ** e, 1)}·10${sup(e)}`;
	}
	const fmtAxis = (v: number) =>
		v < 1e5 ? v.toLocaleString(lang, { maximumFractionDigits: 3 }) : fmtMse(v);
	const fmtInt = (v: number) => String(v);

	let boxWidth = $state(0);
	const chartHeight = $derived(Math.round(Math.min(Math.max(boxWidth * 0.7, 280), 420)));

	const modeOptions = $derived([
		{ value: 'manual' as const, label: t(lang, 'fit.manual') },
		{ value: 'model' as const, label: t(lang, 'fit.model') }
	]);
	const kOptions = K_OPTIONS.map((v) => ({ value: v, label: v === 30 ? '30 (LOO)' : String(v) }));
	const onOff = $derived([
		{ value: 'on' as const, label: lang === 'de' ? 'an' : 'on' },
		{ value: 'off' as const, label: lang === 'de' ? 'aus' : 'off' }
	]);

	const mainLegend = $derived([
		{ label: L.legFit, color: 'var(--series-2)' },
		...(mode === 'model' && foldIndex > 0
			? [{ label: L.legPast, color: 'var(--series-2)', opacity: 0.3 }]
			: []),
		...(showTruth === 'on' ? [{ label: L.legTruth, color: 'var(--ink-2)', dashed: true }] : [])
	]);
	const estLegendYou = $derived([
		{ label: L.legSplits, color: 'var(--series-3)', kind: 'dot' as const },
		{ label: L.legCv5, color: 'var(--series-2)' },
		{ label: L.legTrue, color: 'var(--ink-2)', dashed: true }
	]);
	const estLegendAlgo = $derived([
		{ label: L.legFold, color: 'var(--series-2)', kind: 'swatch' as const },
		{ label: L.legMean, color: 'var(--series-2)' },
		...(done
			? [{ label: L.legSd, color: 'var(--series-2)', kind: 'swatch' as const, opacity: 0.2 }]
			: []),
		{ label: L.legTrue, color: 'var(--ink-2)', dashed: true }
	]);

	const youOk = $derived(youModel !== null && youTestMse !== null);
	const foldTicks = $derived(
		k <= 10
			? Array.from({ length: k }, (_, i) => i + 1)
			: [1, ...[5, 10, 15, 20, 25, 30].filter((v) => v <= k)]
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
		<p class="note scenario">{example === 'degree' ? L.scenarioDegree : L.scenarioEstimate}</p>
	</div>
	{#if example === 'degree'}
		<Degree bind:code={degreeCode} />
	{:else}
		<div class="field">
			<span class="label">{t(lang, 'fit.mode')}</span>
			<SegmentedControl label={t(lang, 'fit.mode')} options={modeOptions} bind:value={mode} />
		</div>

		<div class="controls">
			<Slider
				label={L.degree}
				bind:value={() => degree, setDegree}
				min={1}
				max={MAX_DEGREE}
				step={1}
				format={(v) => String(v)}
			/>
			<div class="field">
				<span class="label">{L.truthShow}</span>
				<SegmentedControl label={L.truthShow} options={onOff} bind:value={showTruth} />
			</div>
		</div>

		{#if mode === 'manual'}
			<div class="buttons">
				<Button variant="primary" onclick={randomSplit}>{L.random}</Button>
				<Button onclick={record} disabled={!canRecord}>{L.record}</Button>
			</div>
			<p class="hint">{L.hint}</p>
		{:else}
			<div class="controls">
				<div class="field">
					<span class="label">{L.folds}</span>
					<SegmentedControl label={L.folds} options={kOptions} bind:value={() => k, setK} />
				</div>
				<div class="buttons">
					<Button variant="primary" onclick={run}>{ran ? L.runAgain : L.run}</Button>
				</div>
			</div>
			{#if ran}<PlayControls {stepper} />{/if}
		{/if}
		<div class="buttons">
			<Button onclick={reset}>{t(lang, 'controls.reset')}</Button>
		</div>

		<div class="main">
			<div class="plot" bind:clientWidth={boxWidth}>
				<Chart label={L.chart} height={chartHeight}>
					{#snippet children({ innerWidth, innerHeight })}
						{@const x = scaleLinear().domain(SPEED_DOMAIN).range([0, innerWidth])}
						{@const y = scaleLinear().domain(CONSUMPTION_DOMAIN).range([innerHeight, 0])}
						{@const shownModel = mode === 'manual' ? youModel : (fold?.model ?? null)}
						{@const testIdx = mode === 'manual' ? testSet : (fold?.test ?? [])}
						<defs>
							<clipPath id={clipId}>
								<rect x="0" y="0" width={innerWidth} height={innerHeight} />
							</clipPath>
						</defs>
						<AxisY scale={y} {innerWidth} label={L.yAxis} grid format={fmtAxis} />
						<AxisX scale={x} {innerHeight} label={L.xAxis} ticks={6} format={fmtAxis} />
						<g clip-path="url(#{clipId})">
							{#if showTruth === 'on'}
								<Line
									points={truthCurve}
									xScale={x}
									yScale={y}
									color="var(--ink-2)"
									dashed
									width={2}
								/>
							{/if}
							{#if mode === 'model'}
								{#each cvRun.folds.slice(0, Math.max(foldIndex, 0)) as f, i (i)}
									<g opacity="0.3">
										<Line
											points={curve(f.model)}
											xScale={x}
											yScale={y}
											color="var(--series-2)"
											width={1.5}
										/>
									</g>
								{/each}
							{/if}
							{#if shownModel}
								{#each testIdx as i (i)}
									{@const pred = predictPoly(shownModel, us[i])}
									<line
										class="miss"
										x1={x(speeds[i])}
										x2={x(speeds[i])}
										y1={y(cons[i])}
										y2={y(pred)}
									/>
								{/each}
								<Line
									points={curve(shownModel)}
									xScale={x}
									yScale={y}
									color="var(--series-2)"
									width={2.5}
								/>
							{/if}
						</g>
						{#each data as d, i (i)}
							{@const isTest = testIdx.includes(i)}
							{#if mode === 'manual'}
								<g
									class="hit"
									role="checkbox"
									aria-checked={isTest}
									tabindex="0"
									aria-label={fill(L.pointLabel, {
										i: i + 1,
										s: d.speed,
										c: fmt(lang, d.consumption, 2),
										role: isTest ? L.roleTest : L.roleTrain
									})}
									onclick={() => toggle(i)}
									onkeydown={(e) => {
										if (e.key === ' ' || e.key === 'Enter') {
											e.preventDefault();
											toggle(i);
										}
									}}
								>
									<circle class="halo" cx={x(d.speed)} cy={y(d.consumption)} r="11" />
									<circle
										class={isTest ? 'ring' : 'pt'}
										cx={x(d.speed)}
										cy={y(d.consumption)}
										r="4.5"
									/>
								</g>
							{:else}
								<circle
									class={isTest ? 'ring' : 'pt'}
									cx={x(d.speed)}
									cy={y(d.consumption)}
									r="4.5"
								/>
							{/if}
						{/each}
					{/snippet}
				</Chart>
				<Legend items={mainLegend} />
				<ul class="keys">
					<li>
						<svg width="18" height="12" aria-hidden="true"
							><circle cx="9" cy="6" r="4.5" class="pt" /></svg
						>{L.legTrain}
					</li>
					<li>
						<svg width="18" height="12" aria-hidden="true"
							><circle cx="9" cy="6" r="4.5" class="ring" /></svg
						>{L.legTest}
					</li>
				</ul>
			</div>

			<div class="readout">
				{#if mode === 'manual'}
					{#if youOk}
						<Scoreboard
							metric={L.metricDist}
							yoursLabel={L.yourSplit}
							bestLabel={L.cv5}
							matchedText=""
							showGap={false}
							yours={Math.abs((youTestMse ?? 0) - trueErr)}
							best={Math.abs(cv5.mean - trueErr)}
							format={fmtMse}
						/>
						<p class="note">{L.scoreNote}</p>
						<dl class="rows tabular">
							<dt>{fill(L.rowTest, { n: testSet.length })}</dt>
							<dd>{fmtMse(youTestMse ?? 0)}</dd>
							<dt>{fill(L.rowTrain, { n: trainSet.length })}</dt>
							<dd>{fmtMse(youTrainMse ?? 0)}</dd>
							<dt>{L.rowTrue}</dt>
							<dd>{fmtMse(trueErr)}</dd>
							<dt>{L.rowTrainAll}</dt>
							<dd>{fmtMse(trainAll[degree - 1])}</dd>
						</dl>
						<p class="note">{L.trueHelp}</p>
					{:else}
						<p class="note">{fill(L.invalid, { m: degree + 1 })}</p>
					{/if}
				{:else if done}
					<Scoreboard
						metric={L.metricDist}
						yoursLabel={fill(L.cvK, { k })}
						yoursColor="var(--series-2)"
						bestLabel={L.typical}
						matchedText=""
						showGap={false}
						yours={Math.abs(cvRun.mean - trueErr)}
						best={typical}
						format={fmtMse}
					/>
					<p class="note">{L.scoreNote}</p>
					<dl class="rows tabular">
						<dt>{fill(L.cvResult, { k })}</dt>
						<dd>{fmtMse(cvRun.mean)} ± {fmtMse(cvRun.sd)}</dd>
						<dt>{L.rowTrue}</dt>
						<dd>{fmtMse(trueErr)}</dd>
						<dt>{L.rowTrainAll}</dt>
						<dd>{fmtMse(trainAll[degree - 1])}</dd>
					</dl>
					<p class="note">{L.trueHelp}</p>
				{:else if fold}
					<p class="eq">
						{fill(L.cvFold, {
							i: foldIndex + 1,
							k,
							nTest: fold.test.length,
							nTrain: fold.train.length
						})}
					</p>
					<dl class="rows tabular">
						<dt>{L.rowFold}</dt>
						<dd>{fmtMse(fold.mse)}</dd>
						<dt>{L.rowTrue}</dt>
						<dd>{fmtMse(trueErr)}</dd>
					</dl>
					{#if k === 30}<p class="note">{L.cvLoo}</p>{/if}
				{:else}
					<p class="note">{L.cvPending}</p>
					<dl class="rows tabular">
						<dt>{L.rowTrue}</dt>
						<dd>{fmtMse(trueErr)}</dd>
						<dt>{L.rowTrainAll}</dt>
						<dd>{fmtMse(trainAll[degree - 1])}</dd>
					</dl>
					<p class="note">{L.trueHelp}</p>
				{/if}
			</div>
		</div>

		<div class="estbox">
			<p class="note title">{mode === 'manual' ? L.estTitleYou : L.estTitleAlgo}</p>
			{#if mode === 'manual'}
				<Chart
					label={L.estChartYou}
					height={230}
					margin={{ top: 10, right: 16, bottom: 40, left: 60 }}
				>
					{#snippet children({ innerWidth, innerHeight })}
						{@const n = estimates.length}
						{@const sx = scaleLinear()
							.domain([0.5, Math.max(8, n) + 0.5])
							.range([0, innerWidth])}
						{@const dom = logDomain([...estimates, trueErr, cv5.mean])}
						{@const sy = scaleLog().domain(dom).range([innerHeight, 0]).clamp(true)}
						<AxisY scale={sy} {innerWidth} tickValues={logTicks(dom)} format={fmtAxis} />
						<AxisX
							scale={sx}
							{innerHeight}
							label={L.xSplit}
							tickValues={Array.from({ length: Math.max(8, n) }, (_, i) => i + 1).filter(
								(v) => n <= 12 || v % 5 === 0 || v === 1
							)}
							format={fmtInt}
						/>
						<Line
							points={[
								{ x: sx.domain()[0], y: cv5.mean },
								{ x: sx.domain()[1], y: cv5.mean }
							]}
							xScale={sx}
							yScale={sy}
							color="var(--series-2)"
							width={2}
						/>
						<Line
							points={[
								{ x: sx.domain()[0], y: trueErr },
								{ x: sx.domain()[1], y: trueErr }
							]}
							xScale={sx}
							yScale={sy}
							color="var(--ink-2)"
							dashed
							width={2}
						/>
						{#each estimates as v, i (i)}
							<circle
								class="est"
								class:latest={i === n - 1}
								cx={sx(i + 1)}
								cy={sy(Number.isFinite(v) ? v : dom[1])}
								r="5.5"
							>
								<title>{fill(L.splitTitle, { n: i + 1, v: fmtMse(v) })}</title>
							</circle>
						{/each}
					{/snippet}
				</Chart>
				<Legend items={estLegendYou} />
			{:else}
				<Chart
					label={L.estChartAlgo}
					height={230}
					margin={{ top: 10, right: 16, bottom: 40, left: 60 }}
				>
					{#snippet children({ innerWidth, innerHeight })}
						{@const sx = scaleLinear()
							.domain([0.5, k + 0.5])
							.range([0, innerWidth])}
						{@const dom = logDomain([...cvRun.mses, trueErr])}
						{@const sy = scaleLog().domain(dom).range([innerHeight, 0]).clamp(true)}
						{@const bw = innerWidth / k}
						{@const shown = cvRun.mses.slice(0, foldIndex + 1)}
						<AxisY scale={sy} {innerWidth} tickValues={logTicks(dom)} format={fmtAxis} />
						<AxisX
							scale={sx}
							{innerHeight}
							label={L.xFold}
							tickValues={foldTicks}
							format={fmtInt}
						/>
						{#if done}
							<rect
								class="band"
								x="0"
								width={innerWidth}
								y={sy(cvRun.mean + cvRun.sd)}
								height={Math.max(
									0,
									sy(Math.max(cvRun.mean - cvRun.sd, dom[0])) - sy(cvRun.mean + cvRun.sd)
								)}
							/>
						{/if}
						{#each shown as v, i (i)}
							<rect
								class="bar"
								class:current={i === foldIndex && !done}
								x={sx(i + 1) - bw * 0.4}
								width={bw * 0.8}
								y={sy(v)}
								height={innerHeight - sy(v)}
							>
								<title>{fill(L.foldTitle, { n: i + 1, v: fmtMse(v) })}</title>
							</rect>
						{/each}
						{#if shown.length}
							<Line
								points={[
									{ x: sx.domain()[0], y: meanOf(shown) },
									{ x: sx.domain()[1], y: meanOf(shown) }
								]}
								xScale={sx}
								yScale={sy}
								color="var(--series-2)"
								width={2}
							/>
						{/if}
						<Line
							points={[
								{ x: sx.domain()[0], y: trueErr },
								{ x: sx.domain()[1], y: trueErr }
							]}
							xScale={sx}
							yScale={sy}
							color="var(--ink-2)"
							dashed
							width={2}
						/>
					{/snippet}
				</Chart>
				<Legend items={estLegendAlgo} />
			{/if}
		</div>
	{/if}
</div>

<PythonPanel
	code={example === 'degree'
		? degreeCode
		: python({
				speeds,
				consumptions: cons,
				mode,
				degree,
				testIdx: testSet,
				k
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
		margin: 0;
		font-size: 0.85rem;
		color: var(--ink-2);
	}
	.pt {
		fill: var(--series-1);
		stroke: var(--surface);
		stroke-width: 1;
	}
	.ring {
		fill: var(--surface);
		stroke: var(--series-1);
		stroke-width: 2.5;
	}
	.miss {
		stroke: var(--series-2);
		stroke-width: 1.5;
		stroke-dasharray: 3 2;
	}
	.hit {
		cursor: pointer;
		outline: none;
	}
	.halo {
		fill: transparent;
		stroke: none;
	}
	.hit:focus-visible .halo {
		stroke: var(--accent);
		stroke-width: 2;
	}
	.est {
		fill: var(--series-3);
		stroke: var(--surface);
		stroke-width: 1.5;
	}
	.est.latest {
		stroke: var(--ink);
		stroke-width: 2;
	}
	.bar {
		fill: color-mix(in srgb, var(--series-2) 55%, transparent);
	}
	.bar.current {
		fill: var(--series-2);
	}
	.band {
		fill: color-mix(in srgb, var(--series-2) 20%, transparent);
	}
	.keys {
		display: flex;
		flex-wrap: wrap;
		gap: 0.25rem 1rem;
		list-style: none;
		margin: 0.25rem 0 0;
		padding: 0;
		font-size: 0.85rem;
		color: var(--ink-2);
	}
	.keys li {
		display: flex;
		align-items: center;
		gap: 0.4rem;
	}
	.readout {
		background: var(--surface-2);
		border-radius: 8px;
		padding: 0.8rem 1rem;
		display: grid;
		gap: 0.5rem;
	}
	.rows {
		display: grid;
		grid-template-columns: 1fr auto;
		gap: 0.25rem 1rem;
		margin: 0;
		font-size: 0.9rem;
	}
	.rows dt {
		color: var(--ink-2);
	}
	.rows dd {
		margin: 0;
		font-weight: 700;
		text-align: right;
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
	.title {
		font-weight: 600;
	}
	@media (max-width: 720px) {
		.main {
			grid-template-columns: minmax(0, 1fr);
		}
	}
</style>

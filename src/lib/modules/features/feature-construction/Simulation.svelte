<script lang="ts">
	import { untrack } from 'svelte';
	import { extent, scaleLinear, ticks as d3ticks } from 'd3';
	import { currentLang, fmt, t } from '#lib/i18n/index.ts';
	import {
		beats,
		buildScore,
		constructColumn,
		fitBuildModel,
		OP_SYMBOL,
		OPS,
		sameConstruct,
		searchConstructs,
		withConstructs,
		type BuildModel,
		type Construct,
		type FittedBuild,
		type Op,
		type Task
	} from '#lib/ml/features.ts';
	import { leafCount, nodesOf } from '#lib/ml/tree.ts';
	import {
		carpets,
		carpetTruth,
		CONSTRUCT_TRAIN_SIZE,
		courierTrips,
		courierTruth,
		hotelStays,
		hotelTruth,
		loanApplicants,
		type ConstructData
	} from '#lib/data/features.ts';
	import Chart from '#lib/viz/Chart.svelte';
	import AxisX from '#lib/viz/AxisX.svelte';
	import AxisY from '#lib/viz/AxisY.svelte';
	import Line from '#lib/viz/Line.svelte';
	import Legend from '#lib/viz/Legend.svelte';
	import DecisionRegion from '#lib/viz/DecisionRegion.svelte';
	import Slider from '#lib/ui/Slider.svelte';
	import Button from '#lib/ui/Button.svelte';
	import SegmentedControl from '#lib/ui/SegmentedControl.svelte';
	import Scoreboard from '#lib/ui/Scoreboard.svelte';
	import PlayControls from '#lib/ui/PlayControls.svelte';
	import { Stepper } from '#lib/ui/stepper.svelte.ts';
	import PythonPanel from '#lib/python/PythonPanel.svelte';
	import PredictionMap from './PredictionMap.svelte';
	import { bandOf, pointColor } from './bands.ts';
	import { python } from './python.ts';

	type ExampleId = 'loan' | 'courier' | 'carpet' | 'hotel';
	type Lang = 'en' | 'de';
	type Words = Record<Lang, string>;

	interface Column {
		name: Words;
		unit: Words;
		py: string;
	}
	interface Example {
		task: Task;
		data: ConstructData;
		cols: [Column, Column, Column];
		/** Columns on the x and y axis of the raw plane; the third is held at its median. */
		axes: [number, number];
		target: Words;
		/** Class names (classification only). */
		classes?: Record<Lang, [string, string]>;
		kind: 'tree' | 'linear';
		depth: number;
		/** The true rule: class or value from the three raw columns. */
		truth: (row: number[]) => number;
		comment: string;
	}

	const w = (en: string, de: string): Words => ({ en, de });
	const NONE = w('', '');

	const EXAMPLES: Record<ExampleId, Example> = {
		loan: {
			task: 'classification',
			data: loanApplicants(),
			cols: [
				{ name: w('income', 'Einkommen'), unit: w('€', '€'), py: 'income' },
				{ name: w('costs', 'Fixkosten'), unit: w('€', '€'), py: 'costs' },
				{ name: w('age', 'Alter'), unit: w('years', 'Jahre'), py: 'age' }
			],
			axes: [0, 1],
			target: w('repaid', 'zurückgezahlt'),
			classes: { en: ['not repaid', 'repaid'], de: ['nicht zurückgezahlt', 'zurückgezahlt'] },
			kind: 'tree',
			depth: 2,
			truth: (r) => (r[0] - r[1] > 400 ? 1 : 0),
			comment:
				'120 loan applications: net monthly income (€), monthly fixed costs (€), age; repaid (1) or not (0)'
		},
		courier: {
			task: 'regression',
			data: courierTrips(),
			cols: [
				{ name: w('distance', 'Strecke'), unit: w('km', 'km'), py: 'distance' },
				{ name: w('speed', 'Tempo'), unit: w('km/h', 'km/h'), py: 'speed' },
				{ name: w('stops', 'Stopps'), unit: NONE, py: 'stops' }
			],
			axes: [0, 1],
			target: w('minutes', 'Minuten'),
			kind: 'linear',
			depth: 3,
			truth: (r) => courierTruth(r[0], r[1], r[2]),
			comment:
				'120 courier trips: distance (km), average speed (km/h), stops; minutes the trip took'
		},
		carpet: {
			task: 'regression',
			data: carpets(),
			cols: [
				{ name: w('length', 'Länge'), unit: w('m', 'm'), py: 'length' },
				{ name: w('width', 'Breite'), unit: w('m', 'm'), py: 'width' },
				{ name: w('pile', 'Flor'), unit: w('mm', 'mm'), py: 'pile' }
			],
			axes: [0, 1],
			target: w('price in €', 'Preis in €'),
			kind: 'linear',
			depth: 3,
			truth: (r) => carpetTruth(r[0], r[1]),
			comment: '120 carpets: length (m), width (m), pile height (mm); price (€)'
		},
		hotel: {
			task: 'regression',
			data: hotelStays(),
			cols: [
				{ name: w('check-out', 'Abreise'), unit: w('day', 'Tag'), py: 'check_out' },
				{ name: w('check-in', 'Anreise'), unit: w('day', 'Tag'), py: 'check_in' },
				{ name: w('guests', 'Gäste'), unit: NONE, py: 'guests' }
			],
			axes: [1, 0],
			target: w('bill in €', 'Rechnung in €'),
			kind: 'tree',
			depth: 2,
			truth: (r) => hotelTruth(r[0], r[1], r[2]),
			comment:
				'120 hotel stays in January and February: check-out and check-in (day of the year), guests; the bill (€)'
		}
	};
	const EXAMPLE_IDS: ExampleId[] = ['loan', 'courier', 'carpet', 'hotel'];

	const text = {
		en: {
			examples: { loan: 'Loans', courier: 'Courier', carpet: 'Carpets', hotel: 'Hotel' },
			scenario: {
				loan: '120 loan applications: net monthly income, monthly fixed costs and age, and whether the loan was repaid. 80 rows train the model, 40 test it.',
				courier:
					'120 courier trips: distance, average speed and number of stops, and how many minutes the trip took. 80 rows train, 40 test.',
				carpet:
					'120 carpets: length, width and pile height, and the price. 80 rows train, 40 test.',
				hotel:
					'120 hotel stays in January and February: check-out and check-in as day of the year and the number of guests, and the bill. 80 rows train, 40 test.'
			},
			model: 'Model',
			tree: 'Decision tree',
			logistic: 'Logistic regression',
			linreg: 'Linear regression',
			depth: 'Max depth',
			build: 'Build a column',
			first: 'First column',
			op: 'Operation',
			second: 'Second column',
			add: 'Add column',
			remove: 'Remove {c}',
			sameCols: 'Choose two different columns.',
			already: 'This column is already in the model.',
			full: 'Two built columns are the limit here. Remove one to build another.',
			built: 'Your built columns',
			noneBuilt: 'none yet',
			keepRaw: 'Raw columns',
			keep: 'keep',
			drop: 'drop',
			truth: 'True rule',
			show: 'show',
			hide: 'hide',
			planeChart:
				'Scatter plot of the raw columns {x} and {y}. Training rows are circles, test rows squares. The background shows what the current model predicts at each point.',
			colChart:
				'Scatter plot of the target against the column {c}. Training rows are circles, test rows squares.',
			rankChart:
				'Bar chart of the cross-validated score of the raw columns plus each candidate column, with the test score as a ring.',
			median: '{c} is held at its median ({v}) for the background.',
			train: 'training row',
			test: 'test row',
			shapes: 'circle = training row, square = test row',
			lowHigh: 'light = low, strong = high {t}',
			yourLines: 'your model',
			algoLines: 'algorithm’s model',
			trueLines: 'true rule',
			metricAcc: 'Test accuracy',
			metricRmse: 'Test RMSE ({t})',
			cvAcc: 'CV accuracy',
			cvRmse: 'CV RMSE',
			rawOnly: 'Raw columns only: test {v}',
			columns: 'Columns of the model: {c}',
			noColumns: 'no columns (the model predicts the {w})',
			majority: 'majority class',
			mean: 'mean',
			leaves: 'The tree has {n} leaves.',
			equation: '{t} ≈ {eq}',
			freeHint:
				'A linear model already has w₁·A + w₂·B, which includes A + B and A − B. The built column only moves the weights around; the predictions stay the same.',
			colTitle: 'The new column',
			colTitleAlgo: 'The column being tried',
			colEmpty: 'Build a column to see the target plotted against it.',
			colEmptyAlgo: 'The algorithm starts with the raw columns only.',
			splitsHere: 'Dashed: the tree’s splits on this column.',
			rankTitle: 'Every pair, scored by 5-fold CV on the 80 training rows',
			legCv: 'CV score',
			legTest: 'test score',
			legRaw: 'raw columns only',
			stepStart: 'Start: raw columns only, {m} {v}.',
			stepTry: 'Trying + {c}: {m} {v} (raw columns: {r}).',
			stepBest: 'Best: + {c}, {m} {v}. On the test rows: {s}.',
			stepNone:
				'No new column beats the raw columns ({m} {r}): this model already gets what the pairs offer.',
			modelLabel: 'Algorithm'
		},
		de: {
			examples: { loan: 'Kredite', courier: 'Kurier', carpet: 'Teppiche', hotel: 'Hotel' },
			scenario: {
				loan: '120 Kreditanträge: monatliches Nettoeinkommen, monatliche Fixkosten und Alter, und ob der Kredit zurückgezahlt wurde. 80 Zeilen trainieren das Modell, 40 testen es.',
				courier:
					'120 Kurierfahrten: Strecke, Durchschnittstempo und Zahl der Stopps, und wie viele Minuten die Fahrt dauerte. 80 Zeilen trainieren, 40 testen.',
				carpet:
					'120 Teppiche: Länge, Breite und Florhöhe, und der Preis. 80 Zeilen trainieren, 40 testen.',
				hotel:
					'120 Hotelaufenthalte im Januar und Februar: Abreise- und Anreisetag als Tag des Jahres und die Zahl der Gäste, und die Rechnung. 80 Zeilen trainieren, 40 testen.'
			},
			model: 'Modell',
			tree: 'Entscheidungsbaum',
			logistic: 'Logistische Regression',
			linreg: 'Lineare Regression',
			depth: 'Maximale Tiefe',
			build: 'Eine Spalte bauen',
			first: 'Erste Spalte',
			op: 'Rechenart',
			second: 'Zweite Spalte',
			add: 'Spalte hinzufügen',
			remove: '{c} entfernen',
			sameCols: 'Wähle zwei verschiedene Spalten.',
			already: 'Diese Spalte ist schon im Modell.',
			full: 'Mehr als zwei gebaute Spalten gehen hier nicht. Entferne eine, um eine neue zu bauen.',
			built: 'Deine gebauten Spalten',
			noneBuilt: 'noch keine',
			keepRaw: 'Rohe Spalten',
			keep: 'behalten',
			drop: 'weglassen',
			truth: 'Wahre Regel',
			show: 'zeigen',
			hide: 'ausblenden',
			planeChart:
				'Streudiagramm der rohen Spalten {x} und {y}. Trainingszeilen sind Kreise, Testzeilen Quadrate. Der Hintergrund zeigt, was das aktuelle Modell an jeder Stelle vorhersagt.',
			colChart:
				'Streudiagramm der Zielgröße gegen die Spalte {c}. Trainingszeilen sind Kreise, Testzeilen Quadrate.',
			rankChart:
				'Balkendiagramm des kreuzvalidierten Scores der rohen Spalten plus jeder Kandidatenspalte, mit dem Test-Score als Ring.',
			median: '{c} steht für den Hintergrund fest auf dem Median ({v}).',
			train: 'Trainingszeile',
			test: 'Testzeile',
			shapes: 'Kreis = Trainingszeile, Quadrat = Testzeile',
			lowHigh: 'hell = niedrige, kräftig = hohe {t}',
			yourLines: 'dein Modell',
			algoLines: 'Modell des Algorithmus',
			trueLines: 'wahre Regel',
			metricAcc: 'Test-Accuracy',
			metricRmse: 'Test-RMSE ({t})',
			cvAcc: 'CV-Accuracy',
			cvRmse: 'CV-RMSE',
			rawOnly: 'Nur rohe Spalten: Test {v}',
			columns: 'Spalten des Modells: {c}',
			noColumns: 'keine Spalten (das Modell sagt den {w} voraus)',
			majority: 'häufigste Klasse',
			mean: 'Mittelwert',
			leaves: 'Der Baum hat {n} Blätter.',
			equation: '{t} ≈ {eq}',
			freeHint:
				'Ein lineares Modell hat schon w₁·A + w₂·B, und darin stecken A + B und A − B. Die gebaute Spalte verschiebt nur die Gewichte; die Vorhersagen bleiben gleich.',
			colTitle: 'Die neue Spalte',
			colTitleAlgo: 'Die gerade getestete Spalte',
			colEmpty: 'Baue eine Spalte, dann siehst du hier die Zielgröße gegen sie aufgetragen.',
			colEmptyAlgo: 'Der Algorithmus beginnt nur mit den rohen Spalten.',
			splitsHere: 'Gestrichelt: die Splits des Baums auf dieser Spalte.',
			rankTitle: 'Jedes Paar, bewertet mit 5-facher CV auf den 80 Trainingszeilen',
			legCv: 'CV-Score',
			legTest: 'Test-Score',
			legRaw: 'nur rohe Spalten',
			stepStart: 'Start: nur rohe Spalten, {m} {v}.',
			stepTry: 'Teste + {c}: {m} {v} (rohe Spalten: {r}).',
			stepBest: 'Am besten: + {c}, {m} {v}. Auf den Testzeilen: {s}.',
			stepNone:
				'Keine neue Spalte schlägt die rohen Spalten ({m} {r}): Dieses Modell hat schon, was die Paare bieten.',
			modelLabel: 'Algorithmus'
		}
	};

	const lang = $derived(currentLang() as Lang);
	const L = $derived(text[lang]);
	const fill = (s: string, vars: Record<string, string | number>) =>
		s.replace(/\{(\w+)\}/g, (_, k) => String(vars[k]));

	let example = $state<ExampleId>('loan');
	let mode = $state<'manual' | 'model'>('manual');
	let kind = $state<'tree' | 'linear'>(EXAMPLES.loan.kind);
	let depth = $state(EXAMPLES.loan.depth);
	let built = $state<Construct[]>([]);
	let keepRaw = $state<'on' | 'off'>('on');
	let pickA = $state(0);
	let pickOp = $state<Op>('sub');
	let pickB = $state(1);
	let showTruth = $state<'off' | 'on'>('off');

	const ex = $derived(EXAMPLES[example]);
	const task = $derived(ex.task);
	const clf = $derived(task === 'classification');
	const N = CONSTRUCT_TRAIN_SIZE;
	const Xtr = $derived(ex.data.X.slice(0, N));
	const ytr = $derived(ex.data.y.slice(0, N));
	const Xte = $derived(ex.data.X.slice(N));
	const yte = $derived(ex.data.y.slice(N));
	const model = $derived<BuildModel>(
		kind === 'tree' ? { kind: 'tree', maxDepth: depth } : { kind: 'linear' }
	);

	const colName = (j: number) => ex.cols[j].name[lang];
	const constructLabel = (c: Construct) => `${colName(c.a)} ${OP_SYMBOL[c.op]} ${colName(c.b)}`;

	interface Fit {
		cols: Construct[];
		keep: boolean;
		fit: FittedBuild;
		test: number;
	}
	function fitWith(cols: Construct[], keep: boolean): Fit {
		const fit = fitBuildModel(model, task, withConstructs(Xtr, cols, keep), ytr);
		return { cols, keep, fit, test: buildScore(fit, task, withConstructs(Xte, cols, keep), yte) };
	}

	const raw = $derived(fitWith([], true));
	const yours = $derived(fitWith(built, keepRaw === 'on'));
	const search = $derived(searchConstructs(model, task, Xtr, ytr));
	const algoBest = $derived(
		search.improves ? fitWith([search.trials[search.best].construct], true) : raw
	);

	// --- Algorithm mode: try the candidates one by one ------------------------------------------
	const stepper = new Stepper({ interval: 650 });
	$effect(() => () => stepper.pause());
	const steps = $derived(search.trials.length + 2);
	$effect(() => {
		// Restart the search when the example or the model changes, or on entering the mode
		void [example, kind, depth];
		if (mode !== 'model') {
			untrack(() => stepper.pause());
			return;
		}
		untrack(() => stepper.load(steps));
	});
	const stepIdx = $derived(Math.min(stepper.index, steps - 1));
	const atEnd = $derived(stepIdx === steps - 1);
	const trying = $derived(
		stepIdx >= 1 && stepIdx <= search.trials.length ? search.trials[stepIdx - 1] : null
	);
	/** Index of the best trial among those tried so far (−1 if none beats the raw columns yet). */
	const bestSoFar = $derived.by(() => {
		const upto = atEnd ? search.trials.length : stepIdx;
		let b = -1;
		for (let i = 0; i < upto; i++) {
			const v = search.trials[i].cv;
			if (
				b < 0 ? beats(task, v, search.raw) : clf ? v > search.trials[b].cv : v < search.trials[b].cv
			)
				b = i;
		}
		return b;
	});
	const algoNow = $derived(atEnd ? algoBest : trying ? fitWith([trying.construct], true) : raw);
	/** Test score of raw + each candidate, for the rings in the ranking chart. */
	const trialTests = $derived(search.trials.map((tr) => fitWith([tr.construct], true).test));

	const shown = $derived(mode === 'manual' ? yours : algoNow);
	const lineColor = $derived(mode === 'manual' ? 'var(--series-3)' : 'var(--series-2)');

	// --- The builder ----------------------------------------------------------------------------
	const pick = $derived<Construct>({ a: pickA, op: pickOp, b: pickB });
	const pickProblem = $derived(
		pickA === pickB
			? L.sameCols
			: built.some((c) => sameConstruct(c, pick))
				? L.already
				: built.length >= 2
					? L.full
					: ''
	);
	function addColumn() {
		if (pickProblem) return;
		built = [...built, { ...pick }];
	}
	function removeColumn(i: number) {
		built = built.filter((_, k) => k !== i);
	}
	function setExample(next: ExampleId) {
		if (next === example) return;
		example = next;
		built = [];
		keepRaw = 'on';
		pickA = 0;
		pickOp = 'sub';
		pickB = 1;
		kind = EXAMPLES[next].kind;
		depth = EXAMPLES[next].depth;
		showTruth = 'off';
	}
	function reset() {
		built = [];
		keepRaw = 'on';
		pickA = 0;
		pickOp = 'sub';
		pickB = 1;
		kind = ex.kind;
		depth = ex.depth;
		showTruth = 'off';
	}

	// --- The raw plane -------------------------------------------------------------------------
	const median = (v: number[]) => {
		const s = [...v].sort((a, b) => a - b);
		const m = s.length >> 1;
		return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
	};
	const otherCol = $derived(3 - ex.axes[0] - ex.axes[1]);
	const otherMedian = $derived(median(Xtr.map((r) => r[otherCol])));
	const pad = (lo: number, hi: number): [number, number] => {
		const d = (hi - lo) * 0.05;
		return scaleLinear()
			.domain([lo - d, hi + d])
			.nice()
			.domain() as [number, number];
	};
	const domX = $derived(pad(...(extent(ex.data.X, (r) => r[ex.axes[0]]) as [number, number])));
	const domY = $derived(pad(...(extent(ex.data.X, (r) => r[ex.axes[1]]) as [number, number])));
	const rowAt = (x: number, y: number) => {
		const r = [0, 0, 0];
		r[ex.axes[0]] = x;
		r[ex.axes[1]] = y;
		r[otherCol] = otherMedian;
		return r;
	};
	const modelRow = (f: Fit, x: number, y: number) =>
		withConstructs([rowAt(x, y)], f.cols, f.keep)[0];
	const thresholds = $derived.by(() => {
		if (clf) return [];
		const [lo, hi] = extent(ex.data.y) as [number, number];
		return d3ticks(lo, hi, 6).filter((v) => v > lo && v < hi);
	});
	const nBands = $derived(thresholds.length + 1);

	// --- The new column ------------------------------------------------------------------------
	const featured = $derived<Construct | null>(
		mode === 'manual'
			? (built[built.length - 1] ?? null)
			: atEnd
				? search.improves
					? search.trials[search.best].construct
					: null
				: (trying?.construct ?? null)
	);
	const featuredValues = $derived(featured ? constructColumn(ex.data.X, featured) : []);
	const featuredDom = $derived(
		featured ? pad(...(extent(featuredValues) as [number, number])) : ([0, 1] as [number, number])
	);
	const yDomCol = $derived<[number, number]>(
		clf ? [-0.5, 1.5] : pad(...(extent(ex.data.y) as [number, number]))
	);
	/** Thresholds of the tree's splits on the featured column. */
	const featuredSplits = $derived.by(() => {
		if (!featured || !shown.fit.tree) return [];
		const k = shown.cols.findIndex((c) => sameConstruct(c, featured));
		if (k < 0) return [];
		const fi = (shown.keep ? 3 : 0) + k;
		return nodesOf(shown.fit.tree)
			.filter((n) => n.feature === fi && n.left)
			.map((n) => n.threshold!);
	});
	const jitter = (i: number) => (((i * 37) % 11) - 5) / 28;

	// --- Formatting ------------------------------------------------------------------------------
	const fmtScore = (v: number) => (clf ? fmt(lang, v, 3) : fmt(lang, v, 1));
	const cvLabel = $derived(clf ? L.cvAcc : L.cvRmse);
	const fmtVal = (v: number) => fmt(lang, v, Math.abs(v) >= 100 ? 0 : Number.isInteger(v) ? 0 : 1);
	function fmtCoef(v: number) {
		const a = Math.abs(v);
		if (a === 0) return '0';
		const e = Math.floor(Math.log10(a));
		if (e <= -5) return v < 0 ? '−0' : '0';
		if (e >= 2) return fmt(lang, a, 0);
		return fmt(lang, a, Math.max(0, 2 - e));
	}
	function modelNames(f: Fit) {
		return [...(f.keep ? [0, 1, 2].map(colName) : []), ...f.cols.map(constructLabel)];
	}
	function equation(f: Fit) {
		const m = f.fit.linear!;
		const names = modelNames(f);
		const first = (m.intercept < 0 ? '−' : '') + fmtCoef(m.intercept).replace('−', '');
		const terms = m.weights.map(
			(wt, j) => `${wt < 0 ? '−' : '+'} ${fmtCoef(wt).replace('−', '')}·(${names[j]})`
		);
		return [first, ...terms].join(' ');
	}
	const modelOptions = $derived([
		{ value: 'tree' as const, label: L.tree },
		{ value: 'linear' as const, label: clf ? L.logistic : L.linreg }
	]);
	const modeOptions = $derived([
		{ value: 'manual' as const, label: t(lang, 'fit.manual') },
		{ value: 'model' as const, label: t(lang, 'fit.model') }
	]);
	const exampleOptions = $derived(EXAMPLE_IDS.map((id) => ({ value: id, label: L.examples[id] })));
	const colOptions = $derived([0, 1, 2].map((j) => ({ value: j, label: colName(j) })));
	const opOptions = OPS.map((op) => ({ value: op, label: OP_SYMBOL[op] }));
	const keepOptions = $derived([
		{ value: 'on' as const, label: L.keep },
		{ value: 'off' as const, label: L.drop }
	]);
	const truthOptions = $derived([
		{ value: 'off' as const, label: L.hide },
		{ value: 'on' as const, label: L.show }
	]);
	const axisLabel = (j: number) =>
		ex.cols[j].unit[lang] ? `${colName(j)} (${ex.cols[j].unit[lang]})` : colName(j);

	const freeHint = $derived(
		mode === 'manual' &&
			kind === 'linear' &&
			keepRaw === 'on' &&
			built.some((c) => c.op === 'add' || c.op === 'sub')
	);

	const legendItems = $derived([
		...(clf
			? [
					{ label: ex.classes![lang][0], color: 'var(--series-1)', kind: 'dot' as const },
					{ label: ex.classes![lang][1], color: 'var(--series-2)', kind: 'dot' as const }
				]
			: [
					{
						label: mode === 'manual' ? L.yourLines : L.algoLines,
						color: lineColor
					}
				]),
		...(showTruth === 'on' ? [{ label: L.trueLines, color: 'var(--ink-2)', dashed: true }] : [])
	]);

	let boxWidth = $state(0);
	const planeHeight = $derived(Math.round(Math.min(Math.max(boxWidth * 0.75, 280), 420)));
	const SQ = 4;
	const trainIdx = Array.from({ length: CONSTRUCT_TRAIN_SIZE }, (_, i) => i);
	const testIdx = $derived(
		Array.from({ length: ex.data.X.length - CONSTRUCT_TRAIN_SIZE }, (_, i) => i + N)
	);
	const pointFill = (i: number) =>
		clf
			? ex.data.y[i] === 1
				? 'var(--series-2)'
				: 'var(--series-1)'
			: pointColor(bandOf(ex.data.y[i], thresholds), nBands);

	const rankDomain = $derived.by((): [number, number] => {
		const all = [search.raw, ...search.trials.map((tr) => tr.cv), ...trialTests];
		if (clf) return [Math.min(0.5, Math.floor(Math.min(...all) * 10) / 10), 1];
		return [0, Math.max(...all) * 1.08];
	});
	const ROW = 19;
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
		<p class="note scenario">{L.scenario[example]}</p>
	</div>

	<div class="controls">
		<div class="field">
			<span class="label">{t(lang, 'fit.mode')}</span>
			<SegmentedControl label={t(lang, 'fit.mode')} options={modeOptions} bind:value={mode} />
		</div>
		<div class="field">
			<span class="label">{L.model}</span>
			<SegmentedControl label={L.model} options={modelOptions} bind:value={kind} />
		</div>
		{#if kind === 'tree'}
			<Slider
				label={L.depth}
				bind:value={depth}
				min={1}
				max={4}
				step={1}
				format={(v) => String(v)}
			/>
		{/if}
	</div>

	{#if mode === 'manual'}
		<fieldset class="builder">
			<legend class="label">{L.build}</legend>
			<div class="pickers">
				<div class="field">
					<span class="label">{L.first}</span>
					<SegmentedControl label={L.first} options={colOptions} bind:value={pickA} />
				</div>
				<div class="field">
					<span class="label">{L.op}</span>
					<SegmentedControl label={L.op} options={opOptions} bind:value={pickOp} />
				</div>
				<div class="field">
					<span class="label">{L.second}</span>
					<SegmentedControl label={L.second} options={colOptions} bind:value={pickB} />
				</div>
				<div class="add">
					<Button onclick={addColumn} disabled={!!pickProblem}
						>{L.add}: {constructLabel(pick)}</Button
					>
				</div>
			</div>
			{#if pickProblem}<p class="hint">{pickProblem}</p>{/if}
			<div class="builtrow">
				<span class="label">{L.built}:</span>
				{#if built.length === 0}<span class="hint">{L.noneBuilt}</span>{/if}
				{#each built as c, i (constructLabel(c))}
					<span class="chip">
						{constructLabel(c)}
						<button
							type="button"
							class="x"
							aria-label={fill(L.remove, { c: constructLabel(c) })}
							onclick={() => removeColumn(i)}>×</button
						>
					</span>
				{/each}
				<div class="inline">
					<span class="label">{L.keepRaw}</span>
					<SegmentedControl label={L.keepRaw} options={keepOptions} bind:value={keepRaw} />
				</div>
			</div>
		</fieldset>
	{:else}
		<PlayControls {stepper} />
	{/if}

	<div class="buttons">
		<Button onclick={reset}>{t(lang, 'controls.reset')}</Button>
		<div class="inline">
			<span class="label">{L.truth}</span>
			<SegmentedControl label={L.truth} options={truthOptions} bind:value={showTruth} />
		</div>
	</div>

	<div class="main">
		<div class="plot" bind:clientWidth={boxWidth}>
			<Chart
				label={fill(L.planeChart, { x: colName(ex.axes[0]), y: colName(ex.axes[1]) })}
				height={planeHeight}
				margin={{ top: 12, right: 16, bottom: 44, left: 74 }}
			>
				{#snippet children({ innerWidth, innerHeight })}
					{@const x = scaleLinear().domain(domX).range([0, innerWidth])}
					{@const yy = scaleLinear().domain(domY).range([innerHeight, 0])}
					{#if clf}
						<DecisionRegion
							probabilities={(px, py) => {
								const p = shown.fit.proba!(modelRow(shown, px, py));
								return [1 - p, p];
							}}
							xScale={x}
							yScale={yy}
							{innerWidth}
							{innerHeight}
						/>
					{:else}
						<PredictionMap
							predict={(px, py) => shown.fit.predict(modelRow(shown, px, py))}
							{thresholds}
							xScale={x}
							yScale={yy}
							{innerWidth}
							{innerHeight}
							{lineColor}
						/>
					{/if}
					{#if showTruth === 'on'}
						{#if clf}
							<Line
								points={domX.map((v) => ({ x: v, y: v - 400 }))}
								xScale={x}
								yScale={yy}
								color="var(--ink-2)"
								width={1.5}
								dashed
							/>
						{:else}
							<PredictionMap
								predict={(px, py) => ex.truth(rowAt(px, py))}
								{thresholds}
								xScale={x}
								yScale={yy}
								{innerWidth}
								{innerHeight}
								lineColor="var(--ink-2)"
								fill={false}
								dashed
							/>
						{/if}
					{/if}
					<AxisY scale={yy} {innerWidth} label={axisLabel(ex.axes[1])} labelOffset={56} />
					<AxisX scale={x} {innerHeight} label={axisLabel(ex.axes[0])} ticks={6} />
					{#each trainIdx as i (i)}
						<circle
							class="pt"
							cx={x(ex.data.X[i][ex.axes[0]])}
							cy={yy(ex.data.X[i][ex.axes[1]])}
							r={SQ}
							fill={pointFill(i)}
						/>
					{/each}
					{#each testIdx as i (i)}
						<rect
							class="pt"
							x={x(ex.data.X[i][ex.axes[0]]) - SQ}
							y={yy(ex.data.X[i][ex.axes[1]]) - SQ}
							width={2 * SQ}
							height={2 * SQ}
							fill={pointFill(i)}
						/>
					{/each}
				{/snippet}
			</Chart>
			<Legend items={legendItems} />
			<p class="note">
				{L.shapes}{#if !clf}. {fill(L.lowHigh, { t: ex.target[lang] })}{/if}.
				{fill(L.median, { c: colName(otherCol), v: fmtVal(otherMedian) })}
			</p>
		</div>

		<div class="readout">
			{#if mode === 'manual'}
				<Scoreboard
					metric={clf ? L.metricAcc : fill(L.metricRmse, { t: ex.target[lang] })}
					yours={yours.test}
					best={algoBest.test}
					bestLabel={t(lang, 'fit.model')}
					higherIsBetter={clf}
					showGap={false}
					format={fmtScore}
				/>
			{:else}
				<Scoreboard
					metric={clf ? L.metricAcc : fill(L.metricRmse, { t: ex.target[lang] })}
					yours={algoNow.test}
					yoursLabel={L.modelLabel}
					yoursColor="var(--series-2)"
					best={null}
					higherIsBetter={clf}
					format={fmtScore}
				/>
				<p class="step">
					{#if stepIdx === 0}
						{fill(L.stepStart, { m: cvLabel, v: fmtScore(search.raw) })}
					{:else if trying}
						{fill(L.stepTry, {
							c: constructLabel(trying.construct),
							m: cvLabel,
							v: fmtScore(trying.cv),
							r: fmtScore(search.raw)
						})}
					{:else if search.improves}
						{fill(L.stepBest, {
							c: constructLabel(search.trials[search.best].construct),
							m: cvLabel,
							v: fmtScore(search.trials[search.best].cv),
							s: fmtScore(algoBest.test)
						})}
					{:else}
						{fill(L.stepNone, { m: cvLabel, r: fmtScore(search.raw) })}
					{/if}
				</p>
			{/if}
			<p class="note">{fill(L.rawOnly, { v: fmtScore(raw.test) })}</p>
			<p class="note">
				{fill(L.columns, {
					c: modelNames(shown).length
						? modelNames(shown).join(', ')
						: fill(L.noColumns, { w: clf ? L.majority : L.mean })
				})}
			</p>
			{#if shown.fit.tree}
				<p class="note">{fill(L.leaves, { n: leafCount(shown.fit.tree) })}</p>
			{:else if !clf && shown.fit.linear && modelNames(shown).length}
				<p class="eq tabular">
					{fill(L.equation, { t: ex.target[lang], eq: equation(shown) })}
				</p>
			{/if}
			{#if freeHint}<p class="note hintbox">{L.freeHint}</p>{/if}
		</div>
	</div>

	<div class="lower" class:two={mode === 'model'}>
		<div class="colbox">
			<p class="note title">{mode === 'manual' ? L.colTitle : L.colTitleAlgo}</p>
			{#if featured}
				<Chart
					label={fill(L.colChart, { c: constructLabel(featured) })}
					height={240}
					margin={{ top: 10, right: 16, bottom: 44, left: clf ? 110 : 60 }}
				>
					{#snippet children({ innerWidth, innerHeight })}
						{@const x = scaleLinear().domain(featuredDom).range([0, innerWidth])}
						{@const yy = scaleLinear().domain(yDomCol).range([innerHeight, 0])}
						{#if clf}
							<AxisY
								scale={yy}
								{innerWidth}
								tickValues={[0, 1]}
								format={(v) => ex.classes![lang][v]}
							/>
						{:else}
							<AxisY scale={yy} {innerWidth} label={ex.target[lang]} labelOffset={46} grid />
						{/if}
						<AxisX scale={x} {innerHeight} label={constructLabel(featured)} ticks={5} />
						{#each featuredSplits as s, k (k)}
							<line class="split" x1={x(s)} x2={x(s)} y1={0} y2={innerHeight} stroke={lineColor} />
						{/each}
						{#each featuredValues as v, i (i)}
							{@const cy = yy(clf ? ex.data.y[i] + jitter(i) : ex.data.y[i])}
							{#if i < N}
								<circle class="pt" cx={x(v)} {cy} r={SQ} fill={pointFill(i)} />
							{:else}
								<rect
									class="pt"
									x={x(v) - SQ}
									y={cy - SQ}
									width={2 * SQ}
									height={2 * SQ}
									fill={pointFill(i)}
								/>
							{/if}
						{/each}
					{/snippet}
				</Chart>
				{#if featuredSplits.length}<p class="note">{L.splitsHere}</p>{/if}
			{:else}
				<p class="hint empty">{mode === 'manual' ? L.colEmpty : L.colEmptyAlgo}</p>
			{/if}
		</div>

		{#if mode === 'model'}
			<div class="rankbox">
				<p class="note title">{L.rankTitle}</p>
				<Chart
					label={L.rankChart}
					height={search.trials.length * ROW + 52}
					margin={{ top: 6, right: 16, bottom: 40, left: 150 }}
				>
					{#snippet children({ innerWidth, innerHeight })}
						{@const x = scaleLinear().domain(rankDomain).range([0, innerWidth])}
						{@const shownUpTo = atEnd ? search.trials.length : stepIdx}
						<AxisX scale={x} {innerHeight} label={cvLabel} ticks={5} />
						{#each search.trials as tr, i (i)}
							{@const yRow = i * ROW + 3}
							<text class="rlabel" x={-8} y={yRow + ROW / 2} text-anchor="end"
								>+ {constructLabel(tr.construct)}</text
							>
							{#if i < shownUpTo}
								<rect
									class="bar"
									class:best={i === bestSoFar}
									class:now={trying && i === stepIdx - 1}
									x={x(rankDomain[0])}
									y={yRow + 2}
									width={Math.max(0, x(tr.cv) - x(rankDomain[0]))}
									height={ROW - 6}
								/>
								<circle class="ring" cx={x(trialTests[i])} cy={yRow + ROW / 2 - 1} r="4" />
							{/if}
						{/each}
						<line
							class="rawline"
							x1={x(search.raw)}
							x2={x(search.raw)}
							y1={0}
							y2={search.trials.length * ROW + 4}
						/>
					{/snippet}
				</Chart>
				<Legend
					items={[
						{ label: L.legCv, color: 'var(--series-2)', kind: 'swatch' },
						{ label: L.legTest, color: 'var(--ink-2)', kind: 'ring' },
						{ label: L.legRaw, color: 'var(--ink-2)', dashed: true }
					]}
				/>
			</div>
		{/if}
	</div>
</div>

<PythonPanel
	code={python({
		comment: ex.comment,
		task,
		names: ex.cols.map((c) => c.py),
		columns: [0, 1, 2].map((j) => ex.data.X.map((r) => r[j])),
		y: ex.data.y,
		trainSize: N,
		yours: built,
		keepRaw: keepRaw === 'on',
		model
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
	.controls :global(.slider) {
		min-width: 200px;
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
	.builder {
		border: 1px solid var(--border);
		border-radius: 8px;
		padding: 0.6rem 0.9rem 0.8rem;
		margin: 0;
		display: grid;
		gap: 0.6rem;
	}
	.builder legend {
		padding: 0 0.3rem;
	}
	.pickers {
		display: flex;
		flex-wrap: wrap;
		gap: 0.6rem 1.25rem;
		align-items: end;
	}
	.builtrow {
		display: flex;
		flex-wrap: wrap;
		gap: 0.4rem 0.6rem;
		align-items: center;
	}
	.builtrow .inline {
		margin-left: auto;
	}
	.chip {
		display: inline-flex;
		align-items: center;
		gap: 0.3rem;
		font-family: ui-monospace, monospace;
		font-size: 0.9rem;
		padding: 0.15rem 0.3rem 0.15rem 0.7rem;
		border-radius: 999px;
		background: var(--accent-fill);
		color: var(--accent-ink);
		font-weight: 600;
	}
	.x {
		font: inherit;
		border: none;
		background: transparent;
		color: inherit;
		cursor: pointer;
		padding: 0 0.35rem;
		border-radius: 999px;
		line-height: 1.2;
	}
	.x:focus-visible {
		outline: 2px solid var(--accent-ink);
	}
	.buttons {
		display: flex;
		flex-wrap: wrap;
		gap: 0.6rem 1.5rem;
		align-items: center;
	}
	.inline {
		display: flex;
		align-items: center;
		gap: 0.5rem;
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
	.lower {
		display: grid;
		grid-template-columns: minmax(0, 1fr);
		gap: 1rem 1.5rem;
		align-items: start;
	}
	.lower.two {
		grid-template-columns: minmax(0, 1fr) minmax(0, 1fr);
	}
	.colbox,
	.rankbox {
		min-width: 0;
	}
	.hint {
		margin: 0;
		font-size: 0.85rem;
		color: var(--ink-2);
	}
	.empty {
		padding: 1.5rem 0;
	}
	.pt {
		stroke: var(--ink-2);
		stroke-width: 0.75;
	}
	.split {
		stroke-width: 2;
		stroke-dasharray: 5 4;
	}
	.readout {
		background: var(--surface-2);
		border-radius: 8px;
		padding: 0.8rem 1rem;
		display: grid;
		gap: 0.5rem;
	}
	.step {
		margin: 0;
		font-weight: 600;
	}
	.eq {
		font-weight: 700;
		margin: 0.25rem 0 0;
		overflow-wrap: anywhere;
		font-size: 0.9rem;
	}
	.note {
		font-size: 0.85rem;
		color: var(--ink-2);
		margin: 0;
	}
	.hintbox {
		border-left: 3px solid var(--series-3);
		padding-left: 0.6rem;
	}
	.title {
		font-weight: 600;
		margin-bottom: 0.25rem;
	}
	.rlabel {
		font-family: ui-monospace, monospace;
		font-size: 11px;
		fill: var(--ink);
		dominant-baseline: middle;
	}
	.bar {
		fill: color-mix(in oklab, var(--series-2) 35%, var(--surface));
	}
	.bar.best {
		fill: var(--series-2);
	}
	.bar.now {
		stroke: var(--ink);
		stroke-width: 1.5;
	}
	.ring {
		fill: var(--surface);
		stroke: var(--ink-2);
		stroke-width: 1.75;
	}
	.rawline {
		stroke: var(--ink-2);
		stroke-width: 1.5;
		stroke-dasharray: 4 3;
	}
	@media (max-width: 720px) {
		.main,
		.lower.two {
			grid-template-columns: minmax(0, 1fr);
		}
	}
</style>

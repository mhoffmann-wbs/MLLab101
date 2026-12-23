<script lang="ts">
	import { untrack } from 'svelte';
	import { scaleLinear } from 'd3';
	import { currentLang, fmt, t } from '#lib/i18n/index.ts';
	import { leaves, LENGTH_DOMAIN, WIDTH_DOMAIN } from '#lib/data/classes.ts';
	import { HOUR_DOMAIN, TEMP_DOMAIN, tempsTest, tempsTrain } from '#lib/data/synthetic.ts';
	import {
		addStage,
		boostLoss,
		boostPredict,
		boostResiduals,
		emptyBooster,
		fitBoosting,
		fitForest,
		forestProba,
		forestRegress,
		type Booster,
		type BoostLoss
	} from '#lib/ml/ensemble.ts';
	import { accuracy, pointsToXY } from '#lib/ml/metrics.ts';
	import {
		growTree,
		isLeaf,
		nodesOf,
		treePredict,
		treeProba,
		type SplitSpec,
		type TreeNode
	} from '#lib/ml/tree.ts';
	import Chart from '#lib/viz/Chart.svelte';
	import AxisX from '#lib/viz/AxisX.svelte';
	import AxisY from '#lib/viz/AxisY.svelte';
	import Line from '#lib/viz/Line.svelte';
	import DecisionRegion from '#lib/viz/DecisionRegion.svelte';
	import Legend from '#lib/viz/Legend.svelte';
	import Slider from '#lib/ui/Slider.svelte';
	import Button from '#lib/ui/Button.svelte';
	import SegmentedControl from '#lib/ui/SegmentedControl.svelte';
	import Scoreboard from '#lib/ui/Scoreboard.svelte';
	import PlayControls from '#lib/ui/PlayControls.svelte';
	import { Stepper } from '#lib/ui/stepper.svelte.ts';
	import PythonPanel from '#lib/python/PythonPanel.svelte';
	import { python, type Stump } from './python.ts';

	const STEP = 0.05;
	const MAX_STUMPS = 30;
	const ALGO_STAGES = 50;
	const MAX_TREES = 50;
	/** The depth slider's last position means "grow until every leaf is pure". */
	const FULL = 8;
	const SMALL = 6;
	const START_LR = 0.3;

	const text = {
		en: {
			part: 'Part',
			boost: 'Boosting',
			forest: 'Forest',
			exLeaves: 'Leaves',
			exTemps: 'Temperature curve',
			legA: 'variety A',
			legB: 'variety B',
			legRes: 'ring = residual y − p (bigger ring, bigger mistake)',
			legBag: 'in the sample (bigger = drawn twice or more)',
			legOob: 'not drawn (faded)',
			legReading: 'reading',
			legYours: 'your model',
			legNext: 'with the next stump',
			legAlgo: 'boosted model',
			legBar: 'residual y − ŷ',
			legTree: 'model',
			lr: 'Learning rate η',
			feature: 'Next stump asks about',
			threshold: 'Threshold',
			best: 'Use the best stump',
			add: 'Add stump',
			undo: 'Undo',
			full: 'full',
			handle: 'Threshold handle: {q}',
			scoreSame: 'sklearn-style boosting with the same number of stumps',
			acc: 'Accuracy',
			previewTitle: 'The stump you are about to add',
			yes: 'yes',
			no: 'no',
			after: '{m} with this stump: {a} (now {b}).',
			nowAcc: 'Accuracy of your model: {a}.',
			listTitle: 'Your stumps',
			stumpLine: '{q}: yes {y}, no {n}',
			cap: 'That is the maximum of {n} stumps.',
			stage: 'Stage {i} of {n}',
			train: 'Train',
			test: 'Test',
			stageAxis: 'stage',
			algoNote:
				'Each stage adds the best stump for the current residuals. The learning rate scales every step.',
			nTrees: 'Number of trees',
			depth: 'Maximum depth',
			perSplit: 'Features tried per split',
			oneRandom: '1 random',
			both: 'both',
			newRun: 'New random run',
			on: 'show',
			off: 'hide',
			oneTree: 'One deep tree',
			theForest: 'Forest of {n} trees (average)',
			smallTitle: 'The first trees of the forest, each grown on its own bootstrap sample',
			treeN: 'Tree {i}',
			rowTree: 'One deep tree',
			rowForest: 'Forest',
			leaves: {
				scenario:
					'28 leaves of two plant varieties, measured by length and width (cm), and 100 test leaves.',
				features: ['length', 'width'],
				units: ['Leaf length (cm)', 'Leaf width (cm)'],
				chart:
					'Scatter plot of leaf length against leaf width for two plant varieties. The shading shows the probability of variety B from the boosted stumps; rings show how far each leaf is from its label. A dashed line with a round handle marks the stump you are about to add.',
				chartAlgo:
					'Scatter plot of leaf length against leaf width for two plant varieties, shaded by the probability of variety B after the current boosting step.',
				metric: 'Mean log loss',
				metricShort: 'Log loss',
				leafLine: '{side} ({n} leaves): mean residual {r}, step {s}',
				shading: 'Shading: P(variety B) of your boosted model. White means 50 : 50.',
				listNone: 'No stumps yet: the model is a constant, the overall share of variety B.',
				listNote: 'Steps are added to the log-odds of variety B (learning rate included).',
				hintBoost:
					'Drag the round handle to place the next stump, or pick the feature and threshold with the controls.',
				lossChart:
					'Line chart of the mean log loss on the training and on the test leaves after every boosting stage.',
				lossTitle: 'Log loss after each stage',
				showTest: 'Test leaves',
				legTest: 'test leaf',
				chartTree: 'Decision regions of one fully grown tree.',
				chartForest: 'Decision regions of the averaged forest.',
				chartSmall: 'Decision regions of tree {i}, grown on its own bootstrap sample.',
				sampleStat: '{k} of {n} leaves drawn',
				tTrain: 'Train accuracy',
				tTest: 'Test accuracy',
				forestNote:
					'The single tree fits the training leaves perfectly and follows their noise. The trees of the forest each do that too, but on different samples, so their mistakes differ and the average is smoother.'
			},
			temps: {
				scenario:
					'30 temperature readings over one day, about one every 48 minutes, and 40 test readings from a day just like it.',
				features: ['hour'],
				units: ['Time of day (h)', 'Temperature (°C)'],
				chart:
					'Temperature readings over one day. A green step line shows your boosted model, a dashed one the model with the stump you are about to add, and vertical bars the residuals. A dashed vertical line with a round handle marks the threshold of that stump.',
				chartAlgo:
					'Temperature readings over one day with the step line of the boosted model after the current stage and vertical bars for the residuals.',
				metric: 'Mean squared error (°C²)',
				metricShort: 'MSE',
				leafLine: '{side} ({n} readings): mean residual {r} °C, step {s} °C',
				shading:
					'The bars are the residuals y − ŷ. A stump moves the line by the mean residual on each side, times η.',
				listNone: 'No stumps yet: the model is a constant, the mean temperature.',
				listNote: 'Steps are added to the predicted temperature in °C (learning rate included).',
				hintBoost:
					'Drag the round handle along the time axis to place the next stump, or use the threshold slider.',
				lossChart:
					'Line chart of the mean squared error on the training and on the test readings after every boosting stage.',
				lossTitle: 'Mean squared error after each stage',
				showTest: 'Test readings',
				legTest: 'test reading',
				chartTree:
					'Prediction of one fully grown regression tree: a step line through every reading.',
				chartForest: 'Prediction of the averaged forest.',
				chartSmall: 'Prediction of tree {i}, grown on its own bootstrap sample.',
				sampleStat: '{k} of {n} readings drawn',
				tTrain: 'Train MSE',
				tTest: 'Test MSE',
				forestNote:
					'The single tree hits every training reading and jumps with their noise. The trees of the forest jump too, but at different places, so the average is a smoother staircase.'
			}
		},
		de: {
			part: 'Teil',
			boost: 'Boosting',
			forest: 'Wald',
			exLeaves: 'Blätter',
			exTemps: 'Temperaturkurve',
			legA: 'Sorte A',
			legB: 'Sorte B',
			legRes: 'Ring = Residuum y − p (größerer Ring, größerer Fehler)',
			legBag: 'in der Stichprobe (größer = mehrfach gezogen)',
			legOob: 'nicht gezogen (blass)',
			legReading: 'Messung',
			legYours: 'dein Modell',
			legNext: 'mit dem nächsten Stumpf',
			legAlgo: 'geboostetes Modell',
			legBar: 'Residuum y − ŷ',
			legTree: 'Modell',
			lr: 'Lernrate η',
			feature: 'Der nächste Stumpf fragt nach',
			threshold: 'Schwellenwert',
			best: 'Besten Stumpf nehmen',
			add: 'Stumpf hinzufügen',
			undo: 'Rückgängig',
			full: 'voll',
			handle: 'Griff für den Schwellenwert: {q}',
			scoreSame: 'Boosting wie in sklearn mit gleich vielen Stümpfen',
			acc: 'Genauigkeit',
			previewTitle: 'Der Stumpf, den du gleich hinzufügst',
			yes: 'ja',
			no: 'nein',
			after: '{m} mit diesem Stumpf: {a} (jetzt {b}).',
			nowAcc: 'Genauigkeit deines Modells: {a}.',
			listTitle: 'Deine Stümpfe',
			stumpLine: '{q}: ja {y}, nein {n}',
			cap: 'Mehr als {n} Stümpfe sind hier nicht möglich.',
			stage: 'Stufe {i} von {n}',
			train: 'Training',
			test: 'Test',
			stageAxis: 'Stufe',
			algoNote:
				'Jede Stufe fügt den besten Stumpf für die aktuellen Residuen hinzu. Die Lernrate skaliert jeden Schritt.',
			nTrees: 'Anzahl Bäume',
			depth: 'Maximale Tiefe',
			perSplit: 'Merkmale pro Teilung',
			oneRandom: '1 zufälliges',
			both: 'beide',
			newRun: 'Neuer Zufallslauf',
			on: 'zeigen',
			off: 'verbergen',
			oneTree: 'Ein tiefer Baum',
			theForest: 'Wald aus {n} Bäumen (Mittel)',
			smallTitle:
				'Die ersten Bäume des Waldes, jeder auf seiner eigenen Bootstrap-Stichprobe gewachsen',
			treeN: 'Baum {i}',
			rowTree: 'Ein tiefer Baum',
			rowForest: 'Wald',
			leaves: {
				scenario:
					'28 Blätter zweier Pflanzensorten, gemessen nach Länge und Breite (cm), dazu 100 Testblätter.',
				features: ['Länge', 'Breite'],
				units: ['Blattlänge (cm)', 'Blattbreite (cm)'],
				chart:
					'Streudiagramm von Blattlänge gegen Blattbreite für zwei Pflanzensorten. Die Färbung zeigt die Wahrscheinlichkeit für Sorte B nach den geboosteten Stümpfen; Ringe zeigen, wie weit jedes Blatt von seinem Label entfernt ist. Eine gestrichelte Linie mit rundem Griff markiert den Stumpf, den du gleich hinzufügst.',
				chartAlgo:
					'Streudiagramm von Blattlänge gegen Blattbreite für zwei Pflanzensorten, eingefärbt nach der Wahrscheinlichkeit für Sorte B nach dem aktuellen Boosting-Schritt.',
				metric: 'Mittlerer Log-Loss',
				metricShort: 'Log-Loss',
				leafLine: '{side} ({n} Blätter): mittleres Residuum {r}, Schritt {s}',
				shading: 'Färbung: P(Sorte B) deines geboosteten Modells. Weiß heißt 50 : 50.',
				listNone:
					'Noch keine Stümpfe: Das Modell ist eine Konstante, der Gesamtanteil von Sorte B.',
				listNote: 'Die Schritte werden zu den Log-Odds von Sorte B addiert (inklusive Lernrate).',
				hintBoost:
					'Zieh den runden Griff, um den nächsten Stumpf zu setzen, oder wähle Merkmal und Schwellenwert mit den Reglern.',
				lossChart:
					'Liniendiagramm des mittleren Log-Loss auf den Trainings- und den Testblättern nach jeder Boosting-Stufe.',
				lossTitle: 'Log-Loss nach jeder Stufe',
				showTest: 'Testblätter',
				legTest: 'Testblatt',
				chartTree: 'Entscheidungsbereiche eines voll gewachsenen Baums.',
				chartForest: 'Entscheidungsbereiche des gemittelten Waldes.',
				chartSmall:
					'Entscheidungsbereiche von Baum {i}, gewachsen auf seiner eigenen Bootstrap-Stichprobe.',
				sampleStat: '{k} von {n} Blättern gezogen',
				tTrain: 'Genauigkeit Training',
				tTest: 'Genauigkeit Test',
				forestNote:
					'Der einzelne Baum trifft die Trainingsblätter perfekt und folgt ihrem Rauschen. Das tut jeder Baum des Waldes auch, aber auf anderen Stichproben. Ihre Fehler sind verschieden, und das Mittel ist glatter.'
			},
			temps: {
				scenario:
					'30 Temperaturmessungen über einen Tag, etwa alle 48 Minuten eine, dazu 40 Testmessungen von einem ganz ähnlichen Tag.',
				features: ['Uhrzeit'],
				units: ['Uhrzeit (h)', 'Temperatur (°C)'],
				chart:
					'Temperaturmessungen über einen Tag. Eine grüne Stufenlinie zeigt dein geboostetes Modell, eine gestrichelte das Modell mit dem Stumpf, den du gleich hinzufügst, und senkrechte Balken die Residuen. Eine gestrichelte senkrechte Linie mit rundem Griff markiert den Schwellenwert dieses Stumpfs.',
				chartAlgo:
					'Temperaturmessungen über einen Tag mit der Stufenlinie des geboosteten Modells nach der aktuellen Stufe und senkrechten Balken für die Residuen.',
				metric: 'Mittlerer quadratischer Fehler (°C²)',
				metricShort: 'MSE',
				leafLine: '{side} ({n} Messungen): mittleres Residuum {r} °C, Schritt {s} °C',
				shading:
					'Die Balken sind die Residuen y − ŷ. Ein Stumpf verschiebt die Linie auf jeder Seite um das mittlere Residuum, mal η.',
				listNone: 'Noch keine Stümpfe: Das Modell ist eine Konstante, die mittlere Temperatur.',
				listNote:
					'Die Schritte werden zur vorhergesagten Temperatur in °C addiert (inklusive Lernrate).',
				hintBoost:
					'Zieh den runden Griff entlang der Zeitachse, um den nächsten Stumpf zu setzen, oder nimm den Regler für den Schwellenwert.',
				lossChart:
					'Liniendiagramm des mittleren quadratischen Fehlers auf den Trainings- und den Testmessungen nach jeder Boosting-Stufe.',
				lossTitle: 'Mittlerer quadratischer Fehler nach jeder Stufe',
				showTest: 'Testmessungen',
				legTest: 'Testmessung',
				chartTree:
					'Vorhersage eines voll gewachsenen Regressionsbaums: eine Stufenlinie durch jede Messung.',
				chartForest: 'Vorhersage des gemittelten Waldes.',
				chartSmall: 'Vorhersage von Baum {i}, gewachsen auf seiner eigenen Bootstrap-Stichprobe.',
				sampleStat: '{k} von {n} Messungen gezogen',
				tTrain: 'MSE Training',
				tTest: 'MSE Test',
				forestNote:
					'Der einzelne Baum trifft jede Trainingsmessung und springt mit ihrem Rauschen. Die Bäume des Waldes springen auch, aber an anderen Stellen. Das Mittel ist darum eine glattere Treppe.'
			}
		}
	};

	const lang = $derived(currentLang());
	const L = $derived(text[lang]);
	const fill = (s: string, vars: Record<string, string | number>) =>
		s.replace(/\{(\w+)\}/g, (_, k) => String(vars[k]));

	// ---- Examples ------------------------------------------------------------------------------
	type Example = 'leaves' | 'temps';
	const leafTrain = leaves();
	const leafTest = leaves(77, 100);
	const toTemp = (pts: typeof tempsTrain) => ({
		X: pts.map((p) => [p.hour]),
		y: pts.map((p) => p.temp)
	});
	const sets = {
		leaves: {
			train: pointsToXY(leafTrain),
			test: pointsToXY(leafTest),
			loss: 'log_loss' as BoostLoss,
			domains: [LENGTH_DOMAIN, WIDTH_DOMAIN],
			start: 5
		},
		temps: {
			train: toTemp(tempsTrain),
			test: toTemp(tempsTest),
			loss: 'squared_error' as BoostLoss,
			domains: [HOUR_DOMAIN],
			start: 12
		}
	};

	let example = $state<Example>('leaves');
	const ds = $derived(sets[example]);
	const E = $derived(L[example]);
	const isCurve = $derived(example === 'temps');
	const X = $derived(ds.train.X);
	const y = $derived(ds.train.y);
	const Xt = $derived(ds.test.X);
	const yt = $derived(ds.test.y);
	const n = $derived(X.length);
	const DOMAINS = $derived(ds.domains);

	let part = $state<'boost' | 'forest'>('boost');
	let mode = $state<'manual' | 'model'>('manual');
	let learningRate = $state(START_LR);

	// ---- Boosting: you -------------------------------------------------------------------------
	let specs = $state<SplitSpec[]>([]);
	let dFeature = $state<0 | 1>(0);
	let dThr = $state(5);
	let dragging = $state(false);
	let plotArea = $state<SVGRectElement>();

	const snap = (v: number) => Number((Math.round(v / STEP) * STEP).toFixed(2));
	const yours = $derived.by(() => {
		let b: Booster = emptyBooster(y, ds.loss, learningRate);
		for (const s of specs) b = addStage(b, X, y, { spec: s });
		return b;
	});
	const yourLoss = $derived(boostLoss(yours, X, y));
	const yourAcc = $derived(
		accuracy(
			y,
			X.map((r) => (boostPredict(yours, r) >= 0.5 ? 1 : 0))
		)
	);
	const sameCount = $derived(
		specs.length ? fitBoosting(X, y, { loss: ds.loss, nStages: specs.length, learningRate }) : null
	);
	const sameLoss = $derived(sameCount ? boostLoss(sameCount, X, y) : null);

	const draftSpec = $derived<SplitSpec>({ feature: dFeature, threshold: dThr });
	const withDraft = $derived(addStage(yours, X, y, { spec: draftSpec }));
	const preview = $derived.by(() => {
		const tree = withDraft.stages[withDraft.stages.length - 1] as TreeNode;
		const res = boostResiduals(yours, X, y);
		const side = (leaf: TreeNode, isYes: boolean) => {
			const idx = X.map((_, i) => i).filter((i) => X[i][dFeature] <= dThr === isYes);
			const mean = idx.length ? idx.reduce((s, i) => s + res[i], 0) / idx.length : 0;
			return { n: idx.length, mean, step: learningRate * leaf.value[0] };
		};
		return {
			yes: side(tree.left as TreeNode, true),
			no: side(tree.right as TreeNode, false),
			loss: boostLoss(withDraft, X, y)
		};
	});

	const stumps = $derived<Stump[]>(
		yours.stages.map((tree) => ({
			feature: tree.feature as 0 | 1,
			threshold: tree.threshold!,
			yes: learningRate * tree.left!.value[0],
			no: learningRate * tree.right!.value[0]
		}))
	);

	function bestStump() {
		const r = boostResiduals(yours, X, y);
		const tree = growTree(X, r, { criterion: 'squared_error', maxDepth: 1 });
		if (isLeaf(tree)) return;
		dFeature = tree.feature as 0 | 1;
		dThr = Number(tree.threshold!.toFixed(2));
	}
	function addStump() {
		if (specs.length >= MAX_STUMPS) return;
		specs = [...specs, { feature: dFeature, threshold: dThr }];
	}
	function undo() {
		specs = specs.slice(0, -1);
	}
	function setFeature(f: 0 | 1) {
		dFeature = f;
		const [lo, hi] = DOMAINS[f];
		dThr = snap(lo + 0.5 * (hi - lo));
	}

	// ---- Boosting: the algorithm ---------------------------------------------------------------
	const fb = $derived(fitBoosting(X, y, { loss: ds.loss, nStages: ALGO_STAGES, learningRate }));
	const trainCurve = $derived(
		Array.from({ length: ALGO_STAGES + 1 }, (_, s) => boostLoss(fb, X, y, s))
	);
	const testCurve = $derived(
		Array.from({ length: ALGO_STAGES + 1 }, (_, s) => boostLoss(fb, Xt, yt, s))
	);
	const stepper = new Stepper({ interval: 90 });
	const stage = $derived(stepper.index);
	$effect(() => () => stepper.pause());
	$effect(() => {
		if (part === 'boost' && mode === 'model') {
			void fb;
			untrack(() => stepper.load(ALGO_STAGES + 1));
		} else untrack(() => stepper.pause());
	});

	const showAlgo = $derived(part === 'boost' && mode === 'model');
	const predict = $derived((row: number[]) =>
		showAlgo ? boostPredict(fb, row, stage) : boostPredict(yours, row)
	);
	const residuals = $derived(X.map((r, i) => y[i] - predict(r)));
	const algoAcc = $derived(
		accuracy(
			y,
			X.map((r) => (boostPredict(fb, r, stage) >= 0.5 ? 1 : 0))
		)
	);

	// ---- Forest --------------------------------------------------------------------------------
	let nTrees = $state(25);
	let maxDepth = $state(FULL);
	let perSplit = $state<'one' | 'both'>('one');
	let seed = $state(3);
	let showTest = $state<'on' | 'off'>('off');

	const criterion = $derived(isCurve ? 'squared_error' : 'gini');
	const forest = $derived(
		fitForest(X, y, {
			criterion,
			nTrees: MAX_TREES,
			maxDepth: maxDepth >= FULL ? Infinity : maxDepth,
			maxFeatures: perSplit === 'one' ? 'sqrt' : 'all',
			seed
		})
	);
	const oneTree = $derived(growTree(X, y, { criterion, nClasses: 2 }));
	const forestP = (row: number[]) => forestProba(forest, row, nTrees)[1];
	const forestY = (row: number[]) => forestRegress(forest, row, nTrees);
	const mse = (f: (r: number[]) => number, Xs: number[][], ys: number[]) =>
		Xs.reduce((s, r, i) => s + (ys[i] - f(r)) ** 2, 0) / Xs.length;
	const forestScore = (Xs: number[][], ys: number[]) =>
		isCurve
			? mse(forestY, Xs, ys)
			: accuracy(
					ys,
					Xs.map((r) => (forestP(r) >= 0.5 ? 1 : 0))
				);
	const treeScore = (Xs: number[][], ys: number[]) =>
		isCurve
			? mse((r) => treePredict(oneTree, r, true), Xs, ys)
			: accuracy(
					ys,
					Xs.map((r) => treePredict(oneTree, r))
				);
	const fTrain = $derived(forestScore(X, y));
	const fTest = $derived(forestScore(Xt, yt));
	const tTrain = $derived(treeScore(X, y));
	const tTest = $derived(treeScore(Xt, yt));
	const small = $derived(Math.min(SMALL, nTrees));
	const bagCounts = $derived(
		Array.from({ length: small }, (_, k) => {
			const c = new Array<number>(n).fill(0);
			for (const i of forest.samples[k]) c[i]++;
			return c;
		})
	);

	/** Points of a step line for a piecewise-constant 1-D model whose jumps sit at `trees`' thresholds. */
	function stepLine(trees: TreeNode[], f: (v: number) => number) {
		const [lo, hi] = HOUR_DOMAIN;
		const cuts = [
			...new Set(
				trees.flatMap((t) =>
					nodesOf(t)
						.filter((nd) => !isLeaf(nd))
						.map((nd) => nd.threshold!)
				)
			)
		]
			.filter((c) => c > lo && c < hi)
			.sort((a, b) => a - b);
		const edges = [lo, ...cuts, hi];
		const pts: { x: number; y: number }[] = [];
		for (let i = 0; i < edges.length - 1; i++) {
			const v = f((edges[i] + edges[i + 1]) / 2);
			pts.push({ x: edges[i], y: v }, { x: edges[i + 1], y: v });
		}
		return pts;
	}

	function resetBoost() {
		stepper.pause();
		specs = [];
		dFeature = 0;
		dThr = ds.start;
	}
	function reset() {
		resetBoost();
		learningRate = START_LR;
		nTrees = 25;
		maxDepth = FULL;
		perSplit = 'one';
		seed = 3;
	}
	function setExample(next: Example) {
		if (next === example) return;
		example = next;
		resetBoost();
	}

	// ---- Layout --------------------------------------------------------------------------------
	let boxWidth = $state(0);
	const chartHeight = $derived(Math.round(Math.min(Math.max(boxWidth * 0.75, 300), 440)));
	const q = (f: number, th: number) =>
		`${E.features[f]} ≤ ${fmt(lang, th, 2)}${isCurve ? ' h' : ''}`;
	const fmtLoss = $derived((v: number) => fmt(lang, v, isCurve ? 2 : 3));
	const pct = (v: number) => `${fmt(lang, v * 100, 1)} %`;
	const fmtScore = $derived((v: number) => (isCurve ? fmt(lang, v, 2) : pct(v)));
	const signed = (v: number) => (v < 0 ? '−' : '+') + fmt(lang, Math.abs(v), 2);

	const exampleOptions = $derived([
		{ value: 'leaves' as const, label: L.exLeaves },
		{ value: 'temps' as const, label: L.exTemps }
	]);
	const partOptions = $derived([
		{ value: 'boost' as const, label: L.boost },
		{ value: 'forest' as const, label: L.forest }
	]);
	const modeOptions = $derived([
		{ value: 'manual' as const, label: t(lang, 'fit.manual') },
		{ value: 'model' as const, label: t(lang, 'fit.model') }
	]);
	const featureOptions = $derived([
		{ value: 0 as const, label: E.features[0] },
		{ value: 1 as const, label: E.features[1] }
	]);
	const splitOptions = $derived([
		{ value: 'one' as const, label: L.oneRandom },
		{ value: 'both' as const, label: L.both }
	]);
	const testOptions = $derived([
		{ value: 'on' as const, label: L.on },
		{ value: 'off' as const, label: L.off }
	]);
	const boostLegend = $derived(
		isCurve
			? [
					{ label: L.legReading, color: 'var(--series-1)', kind: 'dot' as const },
					...(showAlgo
						? [{ label: L.legAlgo, color: 'var(--series-2)' }]
						: [
								{ label: L.legYours, color: 'var(--series-3)' },
								{ label: L.legNext, color: 'var(--series-3)', dashed: true }
							]),
					{ label: L.legBar, color: 'var(--ink-2)' }
				]
			: [
					{ label: L.legA, color: 'var(--series-1)', kind: 'dot' as const },
					{ label: L.legB, color: 'var(--series-2)', kind: 'dot' as const },
					{ label: L.legRes, color: 'var(--ink)', kind: 'dot' as const }
				]
	);
	const forestLegend = $derived([
		...(isCurve
			? [
					{ label: L.legReading, color: 'var(--series-1)', kind: 'dot' as const },
					{ label: L.legTree, color: 'var(--series-2)' }
				]
			: [
					{ label: L.legA, color: 'var(--series-1)', kind: 'dot' as const },
					{ label: L.legB, color: 'var(--series-2)', kind: 'dot' as const }
				]),
		...(showTest === 'on'
			? [
					{
						label: E.legTest,
						color: 'var(--ink-2)',
						kind: (isCurve ? 'ring' : 'dot') as 'ring' | 'dot'
					}
				]
			: [])
	]);
	const smallLegend = $derived([
		{ label: L.legBag, color: 'var(--ink-2)', kind: 'dot' as const },
		{ label: L.legOob, color: 'var(--ink-2)', kind: 'dot' as const, opacity: 0.3 }
	]);
	const probs = (p: number) => [1 - p, p];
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
	<div class="controls">
		<div class="field">
			<span class="label">{L.part}</span>
			<SegmentedControl label={L.part} options={partOptions} bind:value={part} />
		</div>
		{#if part === 'boost'}
			<div class="field">
				<span class="label">{t(lang, 'fit.mode')}</span>
				<SegmentedControl label={t(lang, 'fit.mode')} options={modeOptions} bind:value={mode} />
			</div>
		{/if}
	</div>

	{#if part === 'boost'}
		<div class="controls">
			<Slider
				label={L.lr}
				bind:value={learningRate}
				min={0.1}
				max={1}
				step={0.05}
				format={(v) => fmt(lang, v, 2)}
			/>
			{#if mode === 'manual'}
				{#if !isCurve}
					<div class="field">
						<span class="label">{L.feature}</span>
						<SegmentedControl
							label={L.feature}
							options={featureOptions}
							bind:value={() => dFeature, setFeature}
						/>
					</div>
				{/if}
				<Slider
					label={L.threshold}
					bind:value={dThr}
					min={DOMAINS[dFeature][0]}
					max={DOMAINS[dFeature][1]}
					step={STEP}
					format={(v) => fmt(lang, v, 2)}
				/>
			{/if}
		</div>
		{#if mode === 'manual'}
			<div class="buttons">
				<Button variant="primary" onclick={addStump} disabled={specs.length >= MAX_STUMPS}
					>{L.add}</Button
				>
				<Button onclick={bestStump}>{L.best}</Button>
				<Button onclick={undo} disabled={specs.length === 0}>{L.undo}</Button>
				<Button onclick={reset}>{t(lang, 'controls.reset')}</Button>
			</div>
		{:else}
			<PlayControls {stepper} />
		{/if}

		<div class="main">
			<div class="plot" bind:clientWidth={boxWidth}>
				<Chart label={showAlgo ? E.chartAlgo : E.chart} height={chartHeight}>
					{#snippet children({ innerWidth, innerHeight })}
						{@const x = scaleLinear()
							.domain(isCurve ? HOUR_DOMAIN : LENGTH_DOMAIN)
							.range([0, innerWidth])}
						{@const yS = scaleLinear()
							.domain(isCurve ? TEMP_DOMAIN : WIDTH_DOMAIN)
							.range([innerHeight, 0])}
						{@const lo = DOMAINS[dFeature][0]}
						{@const hi = DOMAINS[dFeature][1]}
						{@const dragTo = (e: PointerEvent, box: DOMRect) => {
							const raw =
								dFeature === 0
									? x.invert(((e.clientX - box.left) / box.width) * innerWidth)
									: yS.invert(((e.clientY - box.top) / box.height) * innerHeight);
							dThr = Math.min(hi, Math.max(lo, snap(raw)));
						}}
						{#if isCurve}
							<AxisY scale={yS} {innerWidth} label={E.units[1]} grid ticks={6} />
							<AxisX scale={x} {innerHeight} label={E.units[0]} ticks={8} />
							<rect class="area" bind:this={plotArea} width={innerWidth} height={innerHeight} />
							{#each X as row, i (i)}
								<line
									class="bar"
									x1={x(row[0])}
									x2={x(row[0])}
									y1={yS(y[i])}
									y2={yS(y[i] - residuals[i])}
								/>
							{/each}
							{#if showAlgo}
								<Line
									points={stepLine(fb.stages.slice(0, stage), (v) => boostPredict(fb, [v], stage))}
									xScale={x}
									yScale={yS}
									color="var(--series-2)"
									width={2.5}
								/>
							{:else}
								<Line
									points={stepLine(withDraft.stages, (v) => boostPredict(withDraft, [v]))}
									xScale={x}
									yScale={yS}
									color="var(--series-3)"
									dashed
								/>
								<Line
									points={stepLine(yours.stages, (v) => boostPredict(yours, [v]))}
									xScale={x}
									yScale={yS}
									color="var(--series-3)"
									width={2.5}
								/>
							{/if}
							{#each X as row, i (i)}
								<circle class="pt" cx={x(row[0])} cy={yS(y[i])} r="4.5" fill="var(--series-1)" />
							{/each}
						{:else}
							<DecisionRegion
								probabilities={(px, py) => probs(predict([px, py]))}
								xScale={x}
								yScale={yS}
								{innerWidth}
								{innerHeight}
								cells={48}
								maxOpacity={0.3}
							/>
							<AxisY scale={yS} {innerWidth} label={E.units[1]} grid ticks={5} />
							<AxisX scale={x} {innerHeight} label={E.units[0]} ticks={6} />
							<rect class="area" bind:this={plotArea} width={innerWidth} height={innerHeight} />
							{#each leafTrain as d, i (i)}
								<circle
									class="ring"
									cx={x(d.x1)}
									cy={yS(d.x2)}
									r={4.5 + 9 * Math.abs(residuals[i])}
								/>
								<circle
									class="pt"
									cx={x(d.x1)}
									cy={yS(d.x2)}
									r="4.5"
									fill={d.label === 1 ? 'var(--series-2)' : 'var(--series-1)'}
								/>
							{/each}
						{/if}
						{#if mode === 'manual'}
							{@const hx = dFeature === 0 ? x(dThr) : innerWidth / 2}
							{@const hy =
								dFeature === 0 ? (isCurve ? innerHeight - 14 : innerHeight / 2) : yS(dThr)}
							<line
								class="draft"
								class:cut={isCurve}
								x1={dFeature === 0 ? hx : 0}
								x2={dFeature === 0 ? hx : innerWidth}
								y1={dFeature === 0 ? 0 : hy}
								y2={dFeature === 0 ? innerHeight : hy}
							/>
							<circle
								class="handle"
								class:dragging
								cx={hx}
								cy={hy}
								r="9"
								tabindex="0"
								role="slider"
								aria-label={fill(L.handle, { q: q(dFeature, dThr) })}
								aria-valuemin={lo}
								aria-valuemax={hi}
								aria-valuenow={dThr}
								aria-valuetext={q(dFeature, dThr)}
								onpointerdown={(e) => {
									try {
										(e.currentTarget as SVGCircleElement).setPointerCapture(e.pointerId);
									} catch {
										// synthetic pointers cannot be captured
									}
									dragging = true;
								}}
								onpointermove={(e) => {
									if (dragging && plotArea) dragTo(e, plotArea.getBoundingClientRect());
								}}
								onpointerup={() => (dragging = false)}
								onpointercancel={() => (dragging = false)}
								onkeydown={(e) => {
									const k = e.shiftKey ? 10 * STEP : STEP;
									const d =
										e.key === 'ArrowRight' || e.key === 'ArrowUp'
											? k
											: e.key === 'ArrowLeft' || e.key === 'ArrowDown'
												? -k
												: 0;
									if (!d) return;
									e.preventDefault();
									dThr = Math.min(hi, Math.max(lo, snap(dThr + d)));
								}}
							/>
						{/if}
					{/snippet}
				</Chart>
				{#if mode === 'manual'}<p class="hint">{E.hintBoost}</p>{/if}
				<Legend items={boostLegend} />
			</div>

			<div class="readout">
				{#if mode === 'manual'}
					<Scoreboard metric={E.metric} yours={yourLoss} best={sameLoss} format={fmtLoss} />
					{#if specs.length}<p class="note">{L.scoreSame}</p>{/if}
					{#if !isCurve}<p class="note tabular">{fill(L.nowAcc, { a: pct(yourAcc) })}</p>{/if}
					<p class="note strong">{L.previewTitle}</p>
					<p class="note tabular strong">{q(dFeature, dThr)}</p>
					<p class="note tabular">
						{fill(E.leafLine, {
							side: L.yes,
							n: preview.yes.n,
							r: signed(preview.yes.mean),
							s: signed(preview.yes.step)
						})}
					</p>
					<p class="note tabular">
						{fill(E.leafLine, {
							side: L.no,
							n: preview.no.n,
							r: signed(preview.no.mean),
							s: signed(preview.no.step)
						})}
					</p>
					<p class="note tabular">
						{fill(L.after, {
							m: E.metricShort,
							a: fmtLoss(preview.loss),
							b: fmtLoss(yourLoss)
						})}
					</p>
					{#if specs.length >= MAX_STUMPS}<p class="note">{fill(L.cap, { n: MAX_STUMPS })}</p>{/if}
					<p class="note strong">{L.listTitle}</p>
					{#if stumps.length}
						<ol class="stumps tabular">
							{#each stumps as s, i (i)}
								<li>
									{fill(L.stumpLine, {
										q: q(s.feature, s.threshold),
										y: signed(s.yes),
										n: signed(s.no)
									})}
								</li>
							{/each}
						</ol>
						<p class="note">{E.listNote}</p>
					{:else}
						<p class="note">{E.listNone}</p>
					{/if}
					<p class="note">{E.shading}</p>
				{:else}
					<p class="note strong">{fill(L.stage, { i: stage, n: ALGO_STAGES })}</p>
					<Scoreboard
						metric={E.metric}
						yoursLabel={`${t(lang, 'fit.current')}: ${L.train}`}
						yoursColor="var(--series-2)"
						yours={trainCurve[stage]}
						best={null}
						format={fmtLoss}
					/>
					<p class="note tabular">
						{L.test}: {fmtLoss(testCurve[stage])}{#if !isCurve}
							· {L.acc}: {pct(algoAcc)}{/if}
					</p>
					<Chart
						label={E.lossChart}
						height={170}
						margin={{ top: 8, right: 8, bottom: 30, left: 52 }}
					>
						{#snippet children({ innerWidth, innerHeight })}
							{@const top = Math.max(trainCurve[0], testCurve[0])}
							{@const bottom = Math.min(...trainCurve, ...testCurve) * 0.9}
							{@const sx = scaleLinear().domain([0, ALGO_STAGES]).range([0, innerWidth])}
							{@const sy = scaleLinear().domain([bottom, top]).range([innerHeight, 0])}
							<AxisY
								scale={sy}
								{innerWidth}
								ticks={3}
								format={isCurve ? (v) => fmt(lang, v, 0) : fmtLoss}
							/>
							<AxisX scale={sx} {innerHeight} ticks={5} label={L.stageAxis} />
							<Line
								points={trainCurve.slice(0, stage + 1).map((v, i) => ({ x: i, y: v }))}
								xScale={sx}
								yScale={sy}
								color="var(--series-2)"
							/>
							<Line
								points={testCurve.slice(0, stage + 1).map((v, i) => ({ x: i, y: v }))}
								xScale={sx}
								yScale={sy}
								color="var(--series-2)"
								dashed
							/>
						{/snippet}
					</Chart>
					<Legend
						items={[
							{ label: L.train, color: 'var(--series-2)' },
							{ label: L.test, color: 'var(--series-2)', dashed: true }
						]}
					/>
					<p class="note">{E.lossTitle}. {L.algoNote}</p>
				{/if}
			</div>
		</div>
	{:else}
		<div class="controls">
			<Slider
				label={L.nTrees}
				bind:value={nTrees}
				min={1}
				max={MAX_TREES}
				step={1}
				format={(v) => String(v)}
			/>
			<Slider
				label={L.depth}
				bind:value={maxDepth}
				min={1}
				max={FULL}
				step={1}
				format={(v) => (v >= FULL ? L.full : String(v))}
			/>
			{#if !isCurve}
				<div class="field">
					<span class="label">{L.perSplit}</span>
					<SegmentedControl label={L.perSplit} options={splitOptions} bind:value={perSplit} />
				</div>
			{/if}
			<div class="field">
				<span class="label">{E.showTest}</span>
				<SegmentedControl label={E.showTest} options={testOptions} bind:value={showTest} />
			</div>
		</div>
		<div class="buttons">
			<Button onclick={() => (seed += 1)}>{L.newRun}</Button>
			<Button onclick={reset}>{t(lang, 'controls.reset')}</Button>
		</div>

		{#snippet scatter(
			x: (v: number) => number,
			yS: (v: number) => number,
			rr: number,
			bag?: number[]
		)}
			{#each leafTrain as d, i (i)}
				<circle
					class="pt"
					cx={x(d.x1)}
					cy={yS(d.x2)}
					r={bag ? (bag[i] ? rr + 1.2 * (bag[i] - 1) : rr) : rr}
					opacity={bag && !bag[i] ? 0.3 : 1}
					fill={d.label === 1 ? 'var(--series-2)' : 'var(--series-1)'}
				/>
			{/each}
			{#if !bag && showTest === 'on'}
				{#each leafTest as d, i (i)}
					<circle
						class="test"
						cx={x(d.x1)}
						cy={yS(d.x2)}
						r={rr - 1}
						stroke={d.label === 1 ? 'var(--series-2)' : 'var(--series-1)'}
					/>
				{/each}
			{/if}
		{/snippet}

		{#snippet readings(
			x: (v: number) => number,
			yS: (v: number) => number,
			rr: number,
			bag?: number[]
		)}
			{#if !bag && showTest === 'on'}
				{#each Xt as row, i (i)}
					<circle class="test" cx={x(row[0])} cy={yS(yt[i])} r={rr - 1} stroke="var(--ink-2)" />
				{/each}
			{/if}
			{#each X as row, i (i)}
				<circle
					class="pt"
					cx={x(row[0])}
					cy={yS(y[i])}
					r={bag ? (bag[i] ? rr + 1.2 * (bag[i] - 1) : rr) : rr}
					opacity={bag && !bag[i] ? 0.3 : 1}
					fill="var(--series-1)"
				/>
			{/each}
		{/snippet}

		{#snippet panel(
			label: string,
			height: number,
			margin: { top: number; right: number; bottom: number; left: number },
			trees: TreeNode[],
			proba: (row: number[]) => number[],
			value: (row: number[]) => number,
			axes: boolean,
			rr: number,
			bag?: number[]
		)}
			<Chart {label} {height} {margin}>
				{#snippet children({ innerWidth, innerHeight })}
					{@const x = scaleLinear()
						.domain(isCurve ? HOUR_DOMAIN : LENGTH_DOMAIN)
						.range([0, innerWidth])}
					{@const yS = scaleLinear()
						.domain(isCurve ? TEMP_DOMAIN : WIDTH_DOMAIN)
						.range([innerHeight, 0])}
					{#if isCurve}
						{#if axes}
							<AxisY scale={yS} {innerWidth} label={E.units[1]} ticks={4} />
							<AxisX scale={x} {innerHeight} label={E.units[0]} ticks={5} />
						{/if}
						{@render readings(x, yS, rr, bag)}
						<Line
							points={stepLine(trees, (v) => value([v]))}
							xScale={x}
							yScale={yS}
							color="var(--series-2)"
							width={axes ? 2.5 : 1.75}
						/>
					{:else}
						<DecisionRegion
							probabilities={(px, py) => proba([px, py])}
							xScale={x}
							yScale={yS}
							{innerWidth}
							{innerHeight}
							cells={axes ? 48 : 24}
							maxOpacity={0.3}
						/>
						{#if axes}
							<AxisY scale={yS} {innerWidth} label={E.units[1]} ticks={4} />
							<AxisX scale={x} {innerHeight} label={E.units[0]} ticks={5} />
						{/if}
						{@render scatter(x, yS, rr, bag)}
					{/if}
				{/snippet}
			</Chart>
		{/snippet}

		<div class="pair">
			<div>
				<h3>{L.oneTree}</h3>
				{@render panel(
					E.chartTree,
					280,
					{ top: 8, right: 8, bottom: 40, left: 46 },
					[oneTree],
					(r) => treeProba(oneTree, r),
					(r) => treePredict(oneTree, r, true),
					true,
					4
				)}
			</div>
			<div>
				<h3>{fill(L.theForest, { n: nTrees })}</h3>
				{@render panel(
					E.chartForest,
					280,
					{ top: 8, right: 8, bottom: 40, left: 46 },
					forest.trees.slice(0, nTrees),
					(r) => probs(forestP(r)),
					forestY,
					true,
					4
				)}
			</div>
		</div>
		<Legend items={forestLegend} />

		<div class="readout">
			<table class="tabular">
				<thead>
					<tr><th></th><th>{E.tTrain}</th><th>{E.tTest}</th></tr>
				</thead>
				<tbody>
					<tr
						><th scope="row">{L.rowTree}</th><td>{fmtScore(tTrain)}</td><td>{fmtScore(tTest)}</td
						></tr
					>
					<tr
						><th scope="row">{L.rowForest} ({nTrees})</th><td>{fmtScore(fTrain)}</td><td
							>{fmtScore(fTest)}</td
						></tr
					>
				</tbody>
			</table>
			<p class="note">{E.forestNote}</p>
		</div>

		<h3>{L.smallTitle}</h3>
		<div class="small">
			{#each bagCounts as bag, k (k)}
				{@const tree = forest.trees[k] as TreeNode}
				<div>
					<p class="note strong">
						{fill(L.treeN, { i: k + 1 })} · {fill(E.sampleStat, {
							k: bag.filter((c) => c > 0).length,
							n
						})}
					</p>
					{@render panel(
						fill(E.chartSmall, { i: k + 1 }),
						150,
						{ top: 4, right: 4, bottom: 4, left: 4 },
						[tree],
						(r) => treeProba(tree, r),
						(r) => treePredict(tree, r, true),
						false,
						3,
						bag
					)}
				</div>
			{/each}
		</div>
		<Legend items={smallLegend} />
	{/if}
</div>

<PythonPanel
	code={python({
		example,
		learningRate,
		stumps,
		nTrees,
		maxDepth: maxDepth >= FULL ? null : maxDepth,
		maxFeatures: perSplit === 'one' ? 'sqrt' : 'all'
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
		grid-template-columns: minmax(0, 1.5fr) minmax(240px, 1fr);
		gap: 1rem 1.5rem;
		align-items: start;
	}
	.plot,
	.pair > div,
	.small > div {
		min-width: 0;
	}
	.hint {
		margin: 0.25rem 0 0.5rem;
		font-size: 0.85rem;
		color: var(--ink-2);
	}
	h3 {
		margin: 0 0 0.25rem;
		font-size: 1rem;
	}
	.pair {
		display: grid;
		grid-template-columns: repeat(2, minmax(0, 1fr));
		gap: 1rem 1.5rem;
	}
	.small {
		display: grid;
		grid-template-columns: repeat(3, minmax(0, 1fr));
		gap: 0.75rem 1rem;
	}
	.small .note {
		margin-bottom: 0.2rem;
	}
	.pt {
		stroke: var(--surface);
		stroke-width: 1;
	}
	.ring {
		fill: none;
		stroke: var(--ink);
		stroke-width: 1.5;
		opacity: 0.75;
		pointer-events: none;
	}
	.test {
		fill: var(--surface);
		fill-opacity: 0.6;
		stroke-width: 2;
	}
	.area {
		fill: transparent;
		pointer-events: none;
	}
	.draft {
		stroke: var(--series-3);
		stroke-width: 3;
		stroke-dasharray: 6 4;
		pointer-events: none;
	}
	.draft.cut {
		stroke: var(--ink-2);
		stroke-width: 1.5;
		stroke-dasharray: 4 4;
	}
	.bar {
		stroke: var(--ink-2);
		stroke-width: 2;
		opacity: 0.8;
		pointer-events: none;
	}
	.handle {
		fill: var(--series-3);
		stroke: var(--surface);
		stroke-width: 2.5;
		cursor: grab;
		touch-action: none;
	}
	.handle:hover,
	.handle:focus-visible,
	.handle.dragging {
		stroke: var(--ink);
	}
	.handle:focus {
		outline: none;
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
		color: var(--ink);
		font-weight: 600;
	}
	.stumps {
		margin: 0;
		padding-left: 1.4rem;
		font-size: 0.85rem;
		max-height: 11rem;
		overflow-y: auto;
	}
	table {
		border-collapse: collapse;
		font-size: 0.9rem;
	}
	th,
	td {
		text-align: left;
		padding: 0.25rem 1rem 0.25rem 0;
		font-weight: 400;
	}
	thead th,
	tbody th {
		font-weight: 600;
	}
	@media (max-width: 720px) {
		.main,
		.pair {
			grid-template-columns: minmax(0, 1fr);
		}
		.small {
			grid-template-columns: repeat(2, minmax(0, 1fr));
		}
	}
</style>

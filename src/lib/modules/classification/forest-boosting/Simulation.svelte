<script lang="ts">
	import { untrack } from 'svelte';
	import { scaleLinear } from 'd3';
	import { currentLang, fmt, t } from '#lib/i18n/index.ts';
	import { leaves, LENGTH_DOMAIN, WIDTH_DOMAIN } from '#lib/data/classes.ts';
	import {
		addStage,
		boostLoss,
		boostPredict,
		boostResiduals,
		emptyBooster,
		fitBoosting,
		fitForest,
		forestProba,
		type Booster
	} from '#lib/ml/ensemble.ts';
	import { accuracy, pointsToXY } from '#lib/ml/metrics.ts';
	import {
		growTree,
		isLeaf,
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

	const DOMAINS = [LENGTH_DOMAIN, WIDTH_DOMAIN];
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
			features: ['length', 'width'],
			units: ['Leaf length (cm)', 'Leaf width (cm)'],
			legA: 'variety A',
			legB: 'variety B',
			legRes: 'ring = residual y − p (bigger ring, bigger mistake)',
			legTest: 'test leaf',
			legBag: 'in the sample (bigger = drawn twice or more)',
			legOob: 'not drawn (faded)',
			lr: 'Learning rate η',
			feature: 'Next stump asks about',
			threshold: 'Threshold',
			best: 'Use the best stump',
			add: 'Add stump',
			undo: 'Undo',
			full: 'full',
			chart:
				'Scatter plot of leaf length against leaf width for two plant varieties. The shading shows the probability of variety B from the boosted stumps; rings show how far each leaf is from its label. A dashed line with a round handle marks the stump you are about to add.',
			chartAlgo:
				'Scatter plot of leaf length against leaf width for two plant varieties, shaded by the probability of variety B after the current boosting step.',
			handle: 'Threshold handle: {q}',
			logLoss: 'Mean log loss',
			scoreSame: 'sklearn-style boosting with the same number of stumps',
			acc: 'Accuracy',
			previewTitle: 'The stump you are about to add',
			yes: 'yes',
			no: 'no',
			leafLine: '{side} ({n} leaves): mean residual {r}, step {s}',
			after: 'Log loss with this stump: {a} (now {b}).',
			shading: 'Shading: P(variety B) of your boosted model. White means 50 : 50.',
			nowAcc: 'Accuracy of your model: {a}.',
			listTitle: 'Your stumps',
			listNone: 'No stumps yet: the model is a constant, the overall share of variety B.',
			stumpLine: '{q}: yes {y}, no {n}',
			listNote: 'Steps are added to the log-odds of variety B (learning rate included).',
			cap: 'That is the maximum of {n} stumps.',
			hintBoost:
				'Drag the round handle to place the next stump, or pick the feature and threshold with the controls.',
			stage: 'Stage {i} of {n}',
			train: 'Train',
			test: 'Test',
			lossChart:
				'Line chart of the mean log loss on the training and on the test leaves after every boosting stage.',
			lossTitle: 'Log loss after each stage',
			stageAxis: 'stage',
			algoNote:
				'Each stage adds the best stump for the current residuals. The learning rate scales every step.',
			nTrees: 'Number of trees',
			depth: 'Maximum depth',
			perSplit: 'Features tried per split',
			oneRandom: '1 random',
			both: 'both',
			newRun: 'New random run',
			showTest: 'Test leaves',
			on: 'show',
			off: 'hide',
			oneTree: 'One deep tree',
			theForest: 'Forest of {n} trees (average)',
			chartTree: 'Decision regions of one fully grown tree.',
			chartForest: 'Decision regions of the averaged forest.',
			chartSmall: 'Decision regions of tree {i}, grown on its own bootstrap sample.',
			smallTitle: 'The first trees of the forest, each grown on its own bootstrap sample',
			treeN: 'Tree {i}',
			sampleStat: '{k} of {n} leaves drawn',
			tTrain: 'Train accuracy',
			tTest: 'Test accuracy',
			rowTree: 'One deep tree',
			rowForest: 'Forest',
			forestNote:
				'The single tree fits the training leaves perfectly and follows their noise. The trees of the forest each do that too, but on different samples, so their mistakes differ and the average is smoother.'
		},
		de: {
			part: 'Teil',
			boost: 'Boosting',
			forest: 'Wald',
			features: ['Länge', 'Breite'],
			units: ['Blattlänge (cm)', 'Blattbreite (cm)'],
			legA: 'Sorte A',
			legB: 'Sorte B',
			legRes: 'Ring = Residuum y − p (größerer Ring, größerer Fehler)',
			legTest: 'Testblatt',
			legBag: 'in der Stichprobe (größer = mehrfach gezogen)',
			legOob: 'nicht gezogen (blass)',
			lr: 'Lernrate η',
			feature: 'Der nächste Stumpf fragt nach',
			threshold: 'Schwellenwert',
			best: 'Besten Stumpf nehmen',
			add: 'Stumpf hinzufügen',
			undo: 'Rückgängig',
			full: 'voll',
			chart:
				'Streudiagramm von Blattlänge gegen Blattbreite für zwei Pflanzensorten. Die Färbung zeigt die Wahrscheinlichkeit für Sorte B nach den geboosteten Stümpfen; Ringe zeigen, wie weit jedes Blatt von seinem Label entfernt ist. Eine gestrichelte Linie mit rundem Griff markiert den Stumpf, den du gleich hinzufügst.',
			chartAlgo:
				'Streudiagramm von Blattlänge gegen Blattbreite für zwei Pflanzensorten, eingefärbt nach der Wahrscheinlichkeit für Sorte B nach dem aktuellen Boosting-Schritt.',
			handle: 'Griff für den Schwellenwert: {q}',
			logLoss: 'Mittlerer Log-Loss',
			scoreSame: 'Boosting wie in sklearn mit gleich vielen Stümpfen',
			acc: 'Genauigkeit',
			previewTitle: 'Der Stumpf, den du gleich hinzufügst',
			yes: 'ja',
			no: 'nein',
			leafLine: '{side} ({n} Blätter): mittleres Residuum {r}, Schritt {s}',
			after: 'Log-Loss mit diesem Stumpf: {a} (jetzt {b}).',
			shading: 'Färbung: P(Sorte B) deines geboosteten Modells. Weiß heißt 50 : 50.',
			nowAcc: 'Genauigkeit deines Modells: {a}.',
			listTitle: 'Deine Stümpfe',
			listNone: 'Noch keine Stümpfe: Das Modell ist eine Konstante, der Gesamtanteil von Sorte B.',
			stumpLine: '{q}: ja {y}, nein {n}',
			listNote: 'Die Schritte werden zu den Log-Odds von Sorte B addiert (inklusive Lernrate).',
			cap: 'Mehr als {n} Stümpfe sind hier nicht möglich.',
			hintBoost:
				'Zieh den runden Griff, um den nächsten Stumpf zu setzen, oder wähle Merkmal und Schwellenwert mit den Reglern.',
			stage: 'Stufe {i} von {n}',
			train: 'Training',
			test: 'Test',
			lossChart:
				'Liniendiagramm des mittleren Log-Loss auf den Trainings- und den Testblättern nach jeder Boosting-Stufe.',
			lossTitle: 'Log-Loss nach jeder Stufe',
			stageAxis: 'Stufe',
			algoNote:
				'Jede Stufe fügt den besten Stumpf für die aktuellen Residuen hinzu. Die Lernrate skaliert jeden Schritt.',
			nTrees: 'Anzahl Bäume',
			depth: 'Maximale Tiefe',
			perSplit: 'Merkmale pro Teilung',
			oneRandom: '1 zufälliges',
			both: 'beide',
			newRun: 'Neuer Zufallslauf',
			showTest: 'Testblätter',
			on: 'zeigen',
			off: 'verbergen',
			oneTree: 'Ein tiefer Baum',
			theForest: 'Wald aus {n} Bäumen (Mittel)',
			chartTree: 'Entscheidungsbereiche eines voll gewachsenen Baums.',
			chartForest: 'Entscheidungsbereiche des gemittelten Waldes.',
			chartSmall:
				'Entscheidungsbereiche von Baum {i}, gewachsen auf seiner eigenen Bootstrap-Stichprobe.',
			smallTitle:
				'Die ersten Bäume des Waldes, jeder auf seiner eigenen Bootstrap-Stichprobe gewachsen',
			treeN: 'Baum {i}',
			sampleStat: '{k} von {n} Blättern gezogen',
			tTrain: 'Genauigkeit Training',
			tTest: 'Genauigkeit Test',
			rowTree: 'Ein tiefer Baum',
			rowForest: 'Wald',
			forestNote:
				'Der einzelne Baum trifft die Trainingsblätter perfekt und folgt ihrem Rauschen. Das tut jeder Baum des Waldes auch, aber auf anderen Stichproben. Ihre Fehler sind verschieden, und das Mittel ist glatter.'
		}
	};

	const lang = $derived(currentLang());
	const L = $derived(text[lang]);
	const fill = (s: string, vars: Record<string, string | number>) =>
		s.replace(/\{(\w+)\}/g, (_, k) => String(vars[k]));

	const trainData = leaves();
	const testData = leaves(77, 100);
	const { X, y } = pointsToXY(trainData);
	const { X: Xt, y: yt } = pointsToXY(testData);
	const n = X.length;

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
		let b: Booster = emptyBooster(y, 'log_loss', learningRate);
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
		specs.length ? fitBoosting(X, y, { nStages: specs.length, learningRate }) : null
	);
	const sameLoss = $derived(sameCount ? boostLoss(sameCount, X, y) : null);

	const draftSpec = $derived<SplitSpec>({ feature: dFeature, threshold: dThr });
	const preview = $derived.by(() => {
		const b = addStage(yours, X, y, { spec: draftSpec });
		const tree = b.stages[b.stages.length - 1] as TreeNode;
		const res = boostResiduals(yours, X, y);
		const side = (leaf: TreeNode, isYes: boolean) => {
			const idx = X.map((_, i) => i).filter((i) => X[i][dFeature] <= dThr === isYes);
			const mean = idx.length ? idx.reduce((s, i) => s + res[i], 0) / idx.length : 0;
			return { n: idx.length, mean, step: learningRate * leaf.value[0] };
		};
		return {
			yes: side(tree.left as TreeNode, true),
			no: side(tree.right as TreeNode, false),
			loss: boostLoss(b, X, y)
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
	const fb = $derived(fitBoosting(X, y, { nStages: ALGO_STAGES, learningRate }));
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
	const proba = $derived((row: number[]) =>
		showAlgo ? boostPredict(fb, row, stage) : boostPredict(yours, row)
	);
	const residuals = $derived(X.map((r, i) => y[i] - proba(r)));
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

	const forest = $derived(
		fitForest(X, y, {
			nTrees: MAX_TREES,
			maxDepth: maxDepth >= FULL ? Infinity : maxDepth,
			maxFeatures: perSplit === 'one' ? 'sqrt' : 'all',
			seed
		})
	);
	const oneTree = growTree(X, y, { criterion: 'gini', nClasses: 2 });
	const forestP = (row: number[]) => forestProba(forest, row, nTrees)[1];
	const forestAcc = (Xs: number[][], ys: number[]) =>
		accuracy(
			ys,
			Xs.map((r) => (forestP(r) >= 0.5 ? 1 : 0))
		);
	const treeAcc = (Xs: number[][], ys: number[]) =>
		accuracy(
			ys,
			Xs.map((r) => treePredict(oneTree, r))
		);
	const fTrain = $derived(forestAcc(X, y));
	const fTest = $derived(forestAcc(Xt, yt));
	const tTrain = treeAcc(X, y);
	const tTest = treeAcc(Xt, yt);
	const small = $derived(Math.min(SMALL, nTrees));
	const bagCounts = $derived(
		Array.from({ length: small }, (_, k) => {
			const c = new Array<number>(n).fill(0);
			for (const i of forest.samples[k]) c[i]++;
			return c;
		})
	);

	function reset() {
		stepper.pause();
		specs = [];
		learningRate = START_LR;
		dFeature = 0;
		dThr = 5;
		nTrees = 25;
		maxDepth = FULL;
		perSplit = 'one';
		seed = 3;
	}

	// ---- Layout --------------------------------------------------------------------------------
	let boxWidth = $state(0);
	const chartHeight = $derived(Math.round(Math.min(Math.max(boxWidth * 0.75, 300), 440)));
	const q = (f: number, th: number) => `${L.features[f]} ≤ ${fmt(lang, th, 2)}`;
	const fmtLoss = (v: number) => fmt(lang, v, 3);
	const pct = (v: number) => `${fmt(lang, v * 100, 1)} %`;
	const signed = (v: number) => (v < 0 ? '−' : '+') + fmt(lang, Math.abs(v), 2);

	const partOptions = $derived([
		{ value: 'boost' as const, label: L.boost },
		{ value: 'forest' as const, label: L.forest }
	]);
	const modeOptions = $derived([
		{ value: 'manual' as const, label: t(lang, 'fit.manual') },
		{ value: 'model' as const, label: t(lang, 'fit.model') }
	]);
	const featureOptions = $derived([
		{ value: 0 as const, label: L.features[0] },
		{ value: 1 as const, label: L.features[1] }
	]);
	const splitOptions = $derived([
		{ value: 'one' as const, label: L.oneRandom },
		{ value: 'both' as const, label: L.both }
	]);
	const testOptions = $derived([
		{ value: 'on' as const, label: L.on },
		{ value: 'off' as const, label: L.off }
	]);
	const boostLegend = $derived([
		{ label: L.legA, color: 'var(--series-1)', kind: 'dot' as const },
		{ label: L.legB, color: 'var(--series-2)', kind: 'dot' as const },
		{ label: L.legRes, color: 'var(--ink)', kind: 'dot' as const }
	]);
	const forestLegend = $derived([
		{ label: L.legA, color: 'var(--series-1)', kind: 'dot' as const },
		{ label: L.legB, color: 'var(--series-2)', kind: 'dot' as const },
		...(showTest === 'on'
			? [{ label: L.legTest, color: 'var(--ink-2)', kind: 'dot' as const }]
			: [])
	]);
	const smallLegend = $derived([
		{ label: L.legBag, color: 'var(--ink-2)', kind: 'dot' as const },
		{ label: L.legOob, color: 'var(--ink-2)', kind: 'dot' as const, opacity: 0.3 }
	]);
	const probs = (p: number) => [1 - p, p];
</script>

<div class="panel sim">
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
				<div class="field">
					<span class="label">{L.feature}</span>
					<SegmentedControl
						label={L.feature}
						options={featureOptions}
						bind:value={() => dFeature, setFeature}
					/>
				</div>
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
				<Chart label={showAlgo ? L.chartAlgo : L.chart} height={chartHeight}>
					{#snippet children({ innerWidth, innerHeight })}
						{@const x = scaleLinear().domain(LENGTH_DOMAIN).range([0, innerWidth])}
						{@const yS = scaleLinear().domain(WIDTH_DOMAIN).range([innerHeight, 0])}
						{@const lo = DOMAINS[dFeature][0]}
						{@const hi = DOMAINS[dFeature][1]}
						{@const dragTo = (e: PointerEvent, box: DOMRect) => {
							const raw =
								dFeature === 0
									? x.invert(((e.clientX - box.left) / box.width) * innerWidth)
									: yS.invert(((e.clientY - box.top) / box.height) * innerHeight);
							dThr = Math.min(hi, Math.max(lo, snap(raw)));
						}}
						<DecisionRegion
							probabilities={(px, py) => probs(proba([px, py]))}
							xScale={x}
							yScale={yS}
							{innerWidth}
							{innerHeight}
							cells={48}
							maxOpacity={0.3}
						/>
						<AxisY scale={yS} {innerWidth} label={L.units[1]} grid ticks={5} />
						<AxisX scale={x} {innerHeight} label={L.units[0]} ticks={6} />
						<rect class="area" bind:this={plotArea} width={innerWidth} height={innerHeight} />
						{#each trainData as d, i (i)}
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
						{#if mode === 'manual'}
							{@const hx = dFeature === 0 ? x(dThr) : innerWidth / 2}
							{@const hy = dFeature === 0 ? innerHeight / 2 : yS(dThr)}
							<line
								class="draft"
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
				{#if mode === 'manual'}<p class="hint">{L.hintBoost}</p>{/if}
				<Legend items={boostLegend} />
			</div>

			<div class="readout">
				{#if mode === 'manual'}
					<Scoreboard metric={L.logLoss} yours={yourLoss} best={sameLoss} format={fmtLoss} />
					{#if specs.length}<p class="note">{L.scoreSame}</p>{/if}
					<p class="note tabular">{fill(L.nowAcc, { a: pct(yourAcc) })}</p>
					<p class="note strong">{L.previewTitle}</p>
					<p class="note tabular strong">{q(dFeature, dThr)}</p>
					<p class="note tabular">
						{fill(L.leafLine, {
							side: L.yes,
							n: preview.yes.n,
							r: signed(preview.yes.mean),
							s: signed(preview.yes.step)
						})}
					</p>
					<p class="note tabular">
						{fill(L.leafLine, {
							side: L.no,
							n: preview.no.n,
							r: signed(preview.no.mean),
							s: signed(preview.no.step)
						})}
					</p>
					<p class="note tabular">
						{fill(L.after, { a: fmtLoss(preview.loss), b: fmtLoss(yourLoss) })}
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
						<p class="note">{L.listNote}</p>
					{:else}
						<p class="note">{L.listNone}</p>
					{/if}
					<p class="note">{L.shading}</p>
				{:else}
					<p class="note strong">{fill(L.stage, { i: stage, n: ALGO_STAGES })}</p>
					<Scoreboard
						metric={L.logLoss}
						yoursLabel={`${t(lang, 'fit.current')}: ${L.train}`}
						yoursColor="var(--series-2)"
						yours={trainCurve[stage]}
						best={null}
						format={fmtLoss}
					/>
					<p class="note tabular">
						{L.test}: {fmtLoss(testCurve[stage])} · {L.acc}: {pct(algoAcc)}
					</p>
					<Chart
						label={L.lossChart}
						height={170}
						margin={{ top: 8, right: 8, bottom: 30, left: 52 }}
					>
						{#snippet children({ innerWidth, innerHeight })}
							{@const top = Math.max(trainCurve[0], testCurve[0])}
							{@const bottom = Math.min(...trainCurve, ...testCurve) * 0.9}
							{@const sx = scaleLinear().domain([0, ALGO_STAGES]).range([0, innerWidth])}
							{@const sy = scaleLinear().domain([bottom, top]).range([innerHeight, 0])}
							<AxisY scale={sy} {innerWidth} ticks={3} format={fmtLoss} />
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
					<p class="note">{L.lossTitle}. {L.algoNote}</p>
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
			<div class="field">
				<span class="label">{L.perSplit}</span>
				<SegmentedControl label={L.perSplit} options={splitOptions} bind:value={perSplit} />
			</div>
			<div class="field">
				<span class="label">{L.showTest}</span>
				<SegmentedControl label={L.showTest} options={testOptions} bind:value={showTest} />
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
			{#each trainData as d, i (i)}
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
				{#each testData as d, i (i)}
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

		<div class="pair">
			<div>
				<h3>{L.oneTree}</h3>
				<Chart label={L.chartTree} height={280} margin={{ top: 8, right: 8, bottom: 40, left: 46 }}>
					{#snippet children({ innerWidth, innerHeight })}
						{@const x = scaleLinear().domain(LENGTH_DOMAIN).range([0, innerWidth])}
						{@const yS = scaleLinear().domain(WIDTH_DOMAIN).range([innerHeight, 0])}
						<DecisionRegion
							probabilities={(px, py) => treeProba(oneTree, [px, py])}
							xScale={x}
							yScale={yS}
							{innerWidth}
							{innerHeight}
							cells={48}
							maxOpacity={0.3}
						/>
						<AxisY scale={yS} {innerWidth} label={L.units[1]} ticks={4} />
						<AxisX scale={x} {innerHeight} label={L.units[0]} ticks={5} />
						{@render scatter(x, yS, 4)}
					{/snippet}
				</Chart>
			</div>
			<div>
				<h3>{fill(L.theForest, { n: nTrees })}</h3>
				<Chart
					label={L.chartForest}
					height={280}
					margin={{ top: 8, right: 8, bottom: 40, left: 46 }}
				>
					{#snippet children({ innerWidth, innerHeight })}
						{@const x = scaleLinear().domain(LENGTH_DOMAIN).range([0, innerWidth])}
						{@const yS = scaleLinear().domain(WIDTH_DOMAIN).range([innerHeight, 0])}
						<DecisionRegion
							probabilities={(px, py) => probs(forestP([px, py]))}
							xScale={x}
							yScale={yS}
							{innerWidth}
							{innerHeight}
							cells={48}
							maxOpacity={0.3}
						/>
						<AxisY scale={yS} {innerWidth} label={L.units[1]} ticks={4} />
						<AxisX scale={x} {innerHeight} label={L.units[0]} ticks={5} />
						{@render scatter(x, yS, 4)}
					{/snippet}
				</Chart>
			</div>
		</div>
		<Legend items={forestLegend} />

		<div class="readout">
			<table class="tabular">
				<thead>
					<tr><th></th><th>{L.tTrain}</th><th>{L.tTest}</th></tr>
				</thead>
				<tbody>
					<tr><th scope="row">{L.rowTree}</th><td>{pct(tTrain)}</td><td>{pct(tTest)}</td></tr>
					<tr
						><th scope="row">{L.rowForest} ({nTrees})</th><td>{pct(fTrain)}</td><td>{pct(fTest)}</td
						></tr
					>
				</tbody>
			</table>
			<p class="note">{L.forestNote}</p>
		</div>

		<h3>{L.smallTitle}</h3>
		<div class="small">
			{#each bagCounts as bag, k (k)}
				<div>
					<p class="note strong">
						{fill(L.treeN, { i: k + 1 })} · {fill(L.sampleStat, {
							k: bag.filter((c) => c > 0).length,
							n
						})}
					</p>
					<Chart
						label={fill(L.chartSmall, { i: k + 1 })}
						height={150}
						margin={{ top: 4, right: 4, bottom: 4, left: 4 }}
					>
						{#snippet children({ innerWidth, innerHeight })}
							{@const x = scaleLinear().domain(LENGTH_DOMAIN).range([0, innerWidth])}
							{@const yS = scaleLinear().domain(WIDTH_DOMAIN).range([innerHeight, 0])}
							<DecisionRegion
								probabilities={(px, py) => treeProba(forest.trees[k] as TreeNode, [px, py])}
								xScale={x}
								yScale={yS}
								{innerWidth}
								{innerHeight}
								cells={24}
								maxOpacity={0.3}
							/>
							{@render scatter(x, yS, 3, bag)}
						{/snippet}
					</Chart>
				</div>
			{/each}
		</div>
		<Legend items={smallLegend} />
	{/if}
</div>

<PythonPanel
	code={python({
		train: trainData,
		test: testData,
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

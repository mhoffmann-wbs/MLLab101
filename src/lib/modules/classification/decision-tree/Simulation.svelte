<script lang="ts">
	import { untrack } from 'svelte';
	import { scaleLinear } from 'd3';
	import { SvelteMap } from 'svelte/reactivity';
	import { currentLang, fmt, t } from '#lib/i18n/index.ts';
	import {
		printsTest,
		printsTrain,
		PRINT_BOUNDS,
		seedsTest,
		seedsTrain,
		SEED_BOUNDS
	} from '#lib/data/seeds.ts';
	import { accuracy, pointsToXY } from '#lib/ml/metrics.ts';
	import {
		bestSplit,
		evaluateSplit,
		growTree,
		impurityDecrease,
		isLeaf,
		treeDepth,
		treeFromSpec,
		treeGeometry,
		treePredict,
		type SplitSpec,
		type TreeNode
	} from '#lib/ml/tree.ts';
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
	import PythonPanel from '#lib/python/PythonPanel.svelte';
	import TreeDiagram from '#lib/viz/TreeDiagram.svelte';
	import { python } from './python.ts';

	/** Your tree may have at most this many levels of questions. */
	const MAX_YOU_DEPTH = 3;
	/** The depth slider's last position means "grow until every leaf is pure". */
	const FULL = 7;
	const CLASS_COLORS = ['var(--series-1)', 'var(--series-2)', 'var(--series-3)'];

	const text = {
		en: {
			exSeeds: 'Seeds',
			exPrints: 'Photo prints',
			seeds: {
				scenario: '60 seeds of three kinds, measured by length and width (mm).',
				classes: ['poppy', 'sesame', 'flax'],
				features: ['seed length', 'seed width'],
				units: ['Seed length (mm)', 'Seed width (mm)'],
				items: 'seeds',
				plot: 'Scatter plot of seed length against seed width for three kinds of seeds. Split lines divide the plane into rectangles tinted with the majority kind.',
				legTest: 'test seed (held out)',
				showTest: 'Test seeds',
				accTrain: 'Accuracy on the training seeds'
			},
			prints: {
				scenario:
					'60 photo prints by width and height (cm): landscape or portrait. The true boundary is the diagonal height = width.',
				classes: ['landscape', 'portrait'],
				features: ['width', 'height'],
				units: ['Width (cm)', 'Height (cm)'],
				items: 'prints',
				plot: 'Scatter plot of photo prints, width against height, landscape and portrait. A dashed diagonal marks height = width. Split lines divide the plane into rectangles tinted with the majority orientation.',
				legTest: 'test print (held out)',
				showTest: 'Test prints',
				accTrain: 'Accuracy on the training prints'
			},
			truth: 'true boundary: height = width',
			staircase:
				'CART can only cut parallel to an axis, so it builds the diagonal as a staircase: {l} leaves. Train accuracy {a}, test accuracy {b}: new prints close to the diagonal land on the wrong step.',
			criterion: 'Impurity measure',
			gini: 'Gini',
			entropy: 'Entropy',
			hintPick: 'Click a region or a box in the tree to choose the tree leaf you want to split.',
			hintDrag: 'Drag the round handle, or focus it and use the arrow keys.',
			on: 'show',
			off: 'hide',
			selectedLeaf: 'Selected tree leaf: {n} {items}, impurity {i}',
			noneSelected: 'Select a tree leaf to split it.',
			selectedSplit: 'Selected split: {q}',
			feature: 'Ask about',
			threshold: 'Threshold',
			question: '{f} ≤ {t}?',
			gain: 'Impurity decrease (gain)',
			cartHere: 'CART’s best question here: {q} (gain {g})',
			cartMatch: 'That is CART’s best question.',
			yes: 'yes',
			no: 'no',
			childYes: 'Yes (≤ {t}): {n} {items}',
			childNo: 'No (> {t}): {n} {items}',
			split: 'Split here',
			useCart: 'Use CART’s question',
			remove: 'Remove this split',
			undo: 'Undo',
			depthLimit: 'Your tree may ask {n} questions in a row.',
			pure: 'This leaf is already pure: nothing left to split.',
			emptySide: 'One side would be empty: move the threshold between two points.',
			accTable: 'Accuracy',
			model: 'Model',
			train: 'Train',
			test: 'Test',
			rowYours: 'Your tree',
			rowCart3: 'CART, at most {d} levels',
			rowStep: 'CART, this step',
			rowFinal: 'CART, final tree',
			diagram: 'The tree: boxes are nodes, the colour bar shows the class counts.',
			diagramLegend: 'Left = yes, right = no. Bold outline = selected.',
			maxDepth: 'Max depth of CART',
			full: 'full',
			grow: 'Grow the tree',
			regrow: 'Grow it again',
			step0: 'Start: one leaf, no question yet.',
			stepN: 'Step {i} of {n}: CART splits on {q} with gain {g}.',
			sameAsFinal: 'CART has finished: no leaf can be improved within this depth.',
			overfit:
				'Train accuracy {a}, test accuracy {b}: the deeper tree has memorised the training seeds, including their noise.',
			curveChart:
				'Line chart of train and test accuracy against the maximum depth, with a vertical line at the chosen depth.',
			curveTitle: 'Accuracy for every depth',
			depthAxis: 'max depth',
			legTrainAcc: 'train',
			legTestAcc: 'test',
			legYours: 'your split',
			caption: 'Final tree: {l} leaves, depth {d}.'
		},
		de: {
			exSeeds: 'Samen',
			exPrints: 'Fotoabzüge',
			seeds: {
				scenario: '60 Samen von drei Sorten, gemessen nach Länge und Breite (mm).',
				classes: ['Mohn', 'Sesam', 'Lein'],
				features: ['Samenlänge', 'Samenbreite'],
				units: ['Samenlänge (mm)', 'Samenbreite (mm)'],
				items: 'Samen',
				plot: 'Streudiagramm von Samenlänge gegen Samenbreite für drei Samensorten. Trennlinien teilen die Ebene in Rechtecke, die in der Farbe der häufigsten Sorte getönt sind.',
				legTest: 'Testsamen (zurückgehalten)',
				showTest: 'Testsamen',
				accTrain: 'Genauigkeit auf den Trainingssamen'
			},
			prints: {
				scenario:
					'60 Fotoabzüge nach Breite und Höhe (cm): Querformat oder Hochformat. Die wahre Grenze ist die Diagonale Höhe = Breite.',
				classes: ['Querformat', 'Hochformat'],
				features: ['Breite', 'Höhe'],
				units: ['Breite (cm)', 'Höhe (cm)'],
				items: 'Abzüge',
				plot: 'Streudiagramm von Fotoabzügen, Breite gegen Höhe, Quer- und Hochformat. Eine gestrichelte Diagonale markiert Höhe = Breite. Trennlinien teilen die Ebene in Rechtecke, die in der Farbe des häufigeren Formats getönt sind.',
				legTest: 'Testabzug (zurückgehalten)',
				showTest: 'Testabzüge',
				accTrain: 'Genauigkeit auf den Trainingsabzügen'
			},
			truth: 'wahre Grenze: Höhe = Breite',
			staircase:
				'CART kann nur parallel zu einer Achse schneiden, also baut es die Diagonale als Treppe: {l} Blätter. Trainingsgenauigkeit {a}, Testgenauigkeit {b}: Neue Abzüge nahe der Diagonale landen auf der falschen Stufe.',
			criterion: 'Unreinheitsmaß',
			gini: 'Gini',
			entropy: 'Entropie',
			hintPick:
				'Klick auf eine Fläche oder einen Kasten im Baum, um das Blatt des Baums zu wählen, das du teilen willst.',
			hintDrag: 'Zieh den runden Griff, oder fokussiere ihn und nutze die Pfeiltasten.',
			on: 'zeigen',
			off: 'ausblenden',
			selectedLeaf: 'Gewähltes Baumblatt: {n} {items}, Unreinheit {i}',
			noneSelected: 'Wähle ein Baumblatt, um es zu teilen.',
			selectedSplit: 'Gewählte Teilung: {q}',
			feature: 'Frage nach',
			threshold: 'Schwellenwert',
			question: '{f} ≤ {t}?',
			gain: 'Unreinheitsabnahme (Gewinn)',
			cartHere: 'Die beste Frage von CART hier: {q} (Gewinn {g})',
			cartMatch: 'Das ist die beste Frage von CART.',
			yes: 'ja',
			no: 'nein',
			childYes: 'Ja (≤ {t}): {n} {items}',
			childNo: 'Nein (> {t}): {n} {items}',
			split: 'Hier teilen',
			useCart: 'Frage von CART übernehmen',
			remove: 'Diese Teilung entfernen',
			undo: 'Rückgängig',
			depthLimit: 'Dein Baum darf {n} Fragen hintereinander stellen.',
			pure: 'Dieses Blatt ist schon rein: Es gibt nichts mehr zu teilen.',
			emptySide: 'Eine Seite wäre leer: Schiebe den Schwellenwert zwischen zwei Punkte.',
			accTable: 'Genauigkeit',
			model: 'Modell',
			train: 'Training',
			test: 'Test',
			rowYours: 'Dein Baum',
			rowCart3: 'CART, höchstens {d} Ebenen',
			rowStep: 'CART, dieser Schritt',
			rowFinal: 'CART, fertiger Baum',
			diagram: 'Der Baum: Kästen sind Knoten, der Farbbalken zeigt die Klassenzahlen.',
			diagramLegend: 'Links = ja, rechts = nein. Dicker Rand = gewählt.',
			maxDepth: 'Maximale Tiefe von CART',
			full: 'voll',
			grow: 'Baum wachsen lassen',
			regrow: 'Noch einmal wachsen lassen',
			step0: 'Start: ein Blatt, noch keine Frage.',
			stepN: 'Schritt {i} von {n}: CART teilt nach {q} mit Gewinn {g}.',
			sameAsFinal: 'CART ist fertig: Innerhalb dieser Tiefe lässt sich kein Blatt mehr verbessern.',
			overfit:
				'Trainingsgenauigkeit {a}, Testgenauigkeit {b}: Der tiefere Baum hat die Trainingssamen samt ihrem Rauschen auswendig gelernt.',
			curveChart:
				'Liniendiagramm der Trainings- und Testgenauigkeit gegen die maximale Tiefe, mit einer senkrechten Linie bei der gewählten Tiefe.',
			curveTitle: 'Genauigkeit für jede Tiefe',
			depthAxis: 'maximale Tiefe',
			legTrainAcc: 'Training',
			legTestAcc: 'Test',
			legYours: 'deine Teilung',
			caption: 'Fertiger Baum: {l} Blätter, Tiefe {d}.'
		}
	};

	const lang = $derived(currentLang());
	const L = $derived(text[lang]);
	const fill = (s: string, vars: Record<string, string | number>) =>
		s.replace(/\{(\w+)\}/g, (_, k) => String(vars[k]));

	type Example = 'seeds' | 'prints';
	const sets = {
		seeds: { train: seedsTrain, test: seedsTest, bounds: SEED_BOUNDS, k: 3, step: 0.05 },
		prints: { train: printsTrain, test: printsTest, bounds: PRINT_BOUNDS, k: 2, step: 0.1 }
	};
	let example = $state<Example>('seeds');
	const ds = $derived(sets[example]);
	const E = $derived(L[example]);
	const K = $derived(ds.k);
	const STEP = $derived(ds.step);
	const BOUNDS = $derived(ds.bounds);
	const train = $derived(pointsToXY(ds.train));
	const test = $derived(pointsToXY(ds.test));
	const X = $derived(train.X);
	const y = $derived(train.y);
	const ALL = $derived(Array.from({ length: X.length }, (_, i) => i));

	let mode = $state<'manual' | 'model'>('manual');
	let criterion = $state<'gini' | 'entropy'>('gini');
	let showTest = $state<'on' | 'off'>('off');

	// ---- You: your splits -------------------------------------------------------------------
	let spec = $state<SplitSpec | null>(null);
	let history = $state<(SplitSpec | null)[]>([]);
	/** Path of the selected node from the root: '' = root, 'L'/'R' = answer yes/no. */
	let selPath = $state<string | null>('');
	let dFeature = $state<0 | 1>(0);
	let dThr = $state(7);
	let plotArea = $state<SVGRectElement>();
	let dragging = $state(false);

	const yours = $derived(treeFromSpec(X, y, spec, criterion, K));
	const nodePaths = $derived.by(() => {
		const m = new SvelteMap<TreeNode, string>();
		const walk = (n: TreeNode, p: string) => {
			m.set(n, p);
			if (n.left && n.right) {
				walk(n.left, p + 'L');
				walk(n.right, p + 'R');
			}
		};
		walk(yours, '');
		return m;
	});
	const nodeAt = (tree: TreeNode, path: string) =>
		[...path].reduce<TreeNode>((n, c) => (c === 'L' ? n.left! : n.right!), tree);
	const indicesAt = (tree: TreeNode, path: string) => {
		let node = tree;
		let idx = ALL;
		for (const c of path) {
			const f = node.feature!;
			const th = node.threshold!;
			idx = idx.filter((i) => (c === 'L' ? X[i][f] <= th : X[i][f] > th));
			node = c === 'L' ? node.left! : node.right!;
		}
		return idx;
	};
	function replaceAt(
		s: SplitSpec | null | undefined,
		path: string,
		sub: SplitSpec | null
	): SplitSpec | null {
		if (path === '') return sub;
		const node = s!;
		const rest = path.slice(1);
		return path[0] === 'L'
			? { ...node, left: replaceAt(node.left, rest, sub) }
			: { ...node, right: replaceAt(node.right, rest, sub) };
	}
	const snap = (v: number) => Number((Math.round(v / STEP) * STEP).toFixed(2));

	/** Threshold to start from: 30 % into the range of the leaf's samples along the feature. */
	function defaultThreshold(tree: TreeNode, path: string, f: 0 | 1) {
		const vals = indicesAt(tree, path).map((i) => X[i][f]);
		if (!vals.length) return snap(BOUNDS[f][1] / 2);
		const lo = Math.min(...vals);
		return snap(lo + 0.3 * (Math.max(...vals) - lo));
	}
	function choose(path: string | null, f: 0 | 1 = dFeature, specNow: SplitSpec | null = spec) {
		selPath = path;
		dFeature = f;
		if (path !== null) {
			const tree = treeFromSpec(X, y, specNow, criterion, K);
			dThr = defaultThreshold(tree, path, f);
		}
	}

	const selNode = $derived(selPath === null ? null : nodeAt(yours, selPath));
	const selIdx = $derived(selPath === null ? [] : indicesAt(yours, selPath));
	const selLeaf = $derived(selNode && isLeaf(selNode) ? selNode : null);
	const geo = $derived(treeGeometry(yours, BOUNDS));
	const selBox = $derived(
		selLeaf ? (geo.leaves.find((l) => l.node === selLeaf)?.box ?? null) : null
	);
	const draft = $derived(
		selLeaf && selLeaf.n > 0 ? evaluateSplit(X, y, selIdx, dFeature, dThr, criterion, K) : null
	);
	const cartHere = $derived(
		selLeaf && selLeaf.n > 1 ? bestSplit(X, y, selIdx, { criterion, nClasses: K }) : null
	);
	const splitProblem = $derived.by(() => {
		if (!selLeaf) return null;
		if (selLeaf.depth >= MAX_YOU_DEPTH) return 'depth';
		if (selLeaf.impurity <= 1e-12) return 'pure';
		if (!draft || draft.left.n === 0 || draft.right.n === 0) return 'empty';
		return null;
	});
	const matchesCart = $derived(
		!!cartHere && !!draft && Math.abs(cartHere.gain - draft.gain) < 1e-9
	);

	const q = (f: number, th: number) => fill(L.question, { f: E.features[f], t: fmt(lang, th, 2) });

	function commit() {
		const d = draft;
		if (selPath === null || splitProblem || !d) return;
		const path = selPath;
		history = [...history, spec];
		spec = replaceAt(spec, path, {
			feature: dFeature,
			threshold: dThr,
			left: null,
			right: null
		});
		// Continue with the child that has the most left to learn.
		const next = [
			{ p: path + 'L', s: d.left },
			{ p: path + 'R', s: d.right }
		]
			.filter((c) => c.s.impurity > 1e-12 && c.p.length < MAX_YOU_DEPTH)
			.sort((a, b) => b.s.n * b.s.impurity - a.s.n * a.s.impurity)[0];
		choose(next?.p ?? null, dFeature, spec);
	}
	function useCart() {
		if (!cartHere) return;
		dFeature = cartHere.feature as 0 | 1;
		dThr = Number(cartHere.threshold.toFixed(3));
	}
	function removeSplit() {
		if (selPath === null || !selNode || isLeaf(selNode)) return;
		history = [...history, spec];
		spec = replaceAt(spec, selPath, null);
		choose(selPath, dFeature, spec);
	}
	function undo() {
		if (!history.length) return;
		spec = history[history.length - 1];
		history = history.slice(0, -1);
		choose('', dFeature, spec);
	}
	function resetYou() {
		spec = null;
		history = [];
		choose('', 0, null);
	}
	function setExample(next: Example) {
		if (next === example) return;
		example = next;
		resetYou();
	}
	function selectNode(node: TreeNode) {
		const p = nodePaths.get(node);
		if (p !== undefined) choose(p);
	}
	function setFeature(f: 0 | 1) {
		choose(selPath, f);
	}

	// ---- Algorithm: CART grows one split per step --------------------------------------------
	let depthSetting = $state(3);
	const limit = $derived(depthSetting >= FULL ? Infinity : depthSetting);
	const cart = $derived(growTree(X, y, { criterion, nClasses: K, maxDepth: limit }));
	const cartRef = $derived(growTree(X, y, { criterion, nClasses: K, maxDepth: MAX_YOU_DEPTH }));
	const fullDepth = $derived(treeDepth(growTree(X, y, { criterion, nClasses: K })));

	/** Inner nodes in breadth-first order: the order in which the steps expand them. */
	const expansion = $derived.by(() => {
		const out: TreeNode[] = [];
		const queue = [cart];
		while (queue.length) {
			const n = queue.shift()!;
			if (n.left && n.right) {
				out.push(n);
				queue.push(n.left, n.right);
			}
		}
		return out;
	});
	/** Every state is a real CART tree: the final tree with all but the first k splits turned back into leaves. */
	const states = $derived.by(() => {
		const copy = (n: TreeNode, allowed: Set<TreeNode>, map: Map<TreeNode, TreeNode>): TreeNode => {
			const c: TreeNode = { n: n.n, value: n.value, impurity: n.impurity, depth: n.depth };
			map.set(n, c);
			if (n.left && n.right && allowed.has(n)) {
				c.feature = n.feature;
				c.threshold = n.threshold;
				c.left = copy(n.left, allowed, map);
				c.right = copy(n.right, allowed, map);
			}
			return c;
		};
		return Array.from({ length: expansion.length + 1 }, (_, k) => {
			const map = new SvelteMap<TreeNode, TreeNode>();
			const tree = copy(cart, new Set(expansion.slice(0, k)), map);
			const just = k > 0 ? expansion[k - 1] : null;
			return {
				tree,
				expanded: just ? map.get(just)! : null,
				gain: just ? impurityDecrease(just, just.left!, just.right!) : 0,
				split: just
			};
		});
	});
	const stepper = new Stepper({ interval: 450 });
	$effect(() => {
		const n = states.length;
		untrack(() => {
			stepper.load(n, { play: false });
			stepper.seek(n - 1);
		});
	});
	$effect(() => () => stepper.pause());
	function grow() {
		stepper.load(states.length);
	}
	const cur = $derived(states[Math.min(stepper.index, states.length - 1)]);

	// ---- Scores --------------------------------------------------------------------------------
	const acc = (tree: TreeNode, d: { X: number[][]; y: number[] }) =>
		accuracy(
			d.y,
			d.X.map((r) => treePredict(tree, r))
		);
	const pct = (v: number) => `${fmt(lang, v * 100, 1)} %`;

	const yoursTrain = $derived(acc(yours, train));
	const yoursTest = $derived(acc(yours, test));
	const refTrain = $derived(acc(cartRef, train));
	const refTest = $derived(acc(cartRef, test));
	const stepTrain = $derived(acc(cur.tree, train));
	const stepTest = $derived(acc(cur.tree, test));
	const finalTrain = $derived(acc(cart, train));
	const finalTest = $derived(acc(cart, test));

	const curve = $derived(
		Array.from({ length: fullDepth }, (_, i) => {
			const tr = growTree(X, y, { criterion, nClasses: K, maxDepth: i + 1 });
			return { d: i + 1, train: acc(tr, train), test: acc(tr, test) };
		})
	);

	// ---- What is shown -------------------------------------------------------------------------
	const shown = $derived(mode === 'manual' ? yours : cur.tree);
	const shownGeo = $derived(mode === 'manual' ? geo : treeGeometry(cur.tree, BOUNDS));
	const diagramSelected = $derived(mode === 'manual' ? selNode : cur.expanded);

	let boxWidth = $state(0);
	const chartHeight = $derived(Math.round(Math.min(Math.max(boxWidth * 0.78, 300), 440)));
	const modeOptions = $derived([
		{ value: 'manual' as const, label: t(lang, 'fit.manual') },
		{ value: 'model' as const, label: t(lang, 'fit.model') }
	]);
	const critOptions = $derived([
		{ value: 'gini' as const, label: L.gini },
		{ value: 'entropy' as const, label: L.entropy }
	]);
	const featureOptions = $derived([
		{ value: 0 as const, label: E.features[0] },
		{ value: 1 as const, label: E.features[1] }
	]);
	const testOptions = $derived([
		{ value: 'off' as const, label: L.off },
		{ value: 'on' as const, label: L.on }
	]);
	const legendItems = $derived([
		...E.classes.map((c, k) => ({ label: c, color: CLASS_COLORS[k], kind: 'dot' as const })),
		...(showTest === 'on'
			? [{ label: E.legTest, color: 'var(--ink-2)', kind: 'ring' as const }]
			: []),
		...(example === 'prints' ? [{ label: L.truth, color: 'var(--ink-2)', dashed: true }] : [])
	]);
	const exampleOptions = $derived([
		{ value: 'seeds' as const, label: L.exSeeds },
		{ value: 'prints' as const, label: L.exPrints }
	]);
	const curveLegend = $derived([
		{ label: L.legTrainAcc, color: 'var(--series-1)' },
		{ label: L.legTestAcc, color: 'var(--series-4)' }
	]);
	const impLabel = $derived(criterion === 'gini' ? L.gini : L.entropy);
	const fmtImp = (v: number) => fmt(lang, v, 2);
	const chipText = (v: number[]) => v.map((c, k) => `${E.classes[k]} ${c}`).join(' · ');
	const stepQuestion = $derived(cur.split ? q(cur.split.feature!, cur.split.threshold!) : '');
	const pyDepth = $derived(mode === 'manual' ? MAX_YOU_DEPTH : limit === Infinity ? null : limit);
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
	<div class="field">
		<span class="label">{t(lang, 'fit.mode')}</span>
		<SegmentedControl label={t(lang, 'fit.mode')} options={modeOptions} bind:value={mode} />
	</div>

	<div class="controls">
		<div class="field">
			<span class="label">{L.criterion}</span>
			<SegmentedControl label={L.criterion} options={critOptions} bind:value={criterion} />
		</div>
		<div class="field">
			<span class="label">{E.showTest}</span>
			<SegmentedControl label={E.showTest} options={testOptions} bind:value={showTest} />
		</div>
		{#if mode === 'model'}
			<Slider
				label={L.maxDepth}
				bind:value={depthSetting}
				min={1}
				max={FULL}
				step={1}
				format={(v) => (v >= FULL ? L.full : String(v))}
			/>
		{/if}
	</div>
	{#if mode === 'model'}
		<div class="buttons">
			<Button variant="primary" onclick={grow}>{stepper.index > 0 ? L.regrow : L.grow}</Button>
		</div>
		<PlayControls {stepper} />
	{:else}
		<div class="buttons">
			<Button onclick={undo} disabled={history.length === 0}>{L.undo}</Button>
			<Button onclick={resetYou}>{t(lang, 'controls.reset')}</Button>
		</div>
	{/if}

	<div class="main">
		<div class="plot" bind:clientWidth={boxWidth}>
			<Chart label={E.plot} height={chartHeight}>
				{#snippet children({ innerWidth, innerHeight })}
					{@const x = scaleLinear().domain(BOUNDS[0]).range([0, innerWidth])}
					{@const yy = scaleLinear().domain(BOUNDS[1]).range([innerHeight, 0])}
					{@const dragTo = (e: PointerEvent, box: DOMRect) => {
						if (!selBox) return;
						const f = dFeature;
						const raw =
							f === 0
								? x.invert(((e.clientX - box.left) / box.width) * innerWidth)
								: yy.invert(((e.clientY - box.top) / box.height) * innerHeight);
						dThr = Math.min(selBox[f][1], Math.max(selBox[f][0], snap(raw)));
					}}
					<AxisY scale={yy} {innerWidth} label={E.units[1]} />
					<AxisX scale={x} {innerHeight} label={E.units[0]} />
					<rect class="area" bind:this={plotArea} width={innerWidth} height={innerHeight} />
					{#each shownGeo.leaves as leaf, i (i)}
						{@const b = leaf.box}
						{@const maj = leaf.node.value.indexOf(Math.max(...leaf.node.value))}
						<rect
							class="region"
							class:pickable={mode === 'manual'}
							class:chosen={mode === 'manual' && leaf.node === selLeaf}
							x={x(b[0][0])}
							y={yy(b[1][1])}
							width={x(b[0][1]) - x(b[0][0])}
							height={yy(b[1][0]) - yy(b[1][1])}
							style:fill={leaf.node.n > 0
								? `color-mix(in srgb, ${CLASS_COLORS[maj]} 22%, transparent)`
								: 'none'}
							role="presentation"
							onclick={() => mode === 'manual' && selectNode(leaf.node)}
						/>
					{/each}
					<g class="overlay">
						{#each shownGeo.segments as s, i (i)}
							<line class="split" x1={x(s.x1)} y1={yy(s.y1)} x2={x(s.x2)} y2={yy(s.y2)} />
						{/each}
						{#if example === 'prints'}
							<line
								class="truth"
								x1={x(BOUNDS[0][0])}
								y1={yy(BOUNDS[0][0])}
								x2={x(BOUNDS[0][1])}
								y2={yy(BOUNDS[0][1])}
							/>
						{/if}
						{#each ds.train as p, i (i)}
							<circle class="pt" cx={x(p.x1)} cy={yy(p.x2)} r="5" fill={CLASS_COLORS[p.label]} />
						{/each}
						{#if showTest === 'on'}
							{#each ds.test as p, i (i)}
								<circle
									class="pt-test"
									cx={x(p.x1)}
									cy={yy(p.x2)}
									r="4.5"
									stroke={CLASS_COLORS[p.label]}
								/>
							{/each}
						{/if}
					</g>
					{#if mode === 'manual' && selBox && draft && !(selLeaf && selLeaf.depth >= MAX_YOU_DEPTH)}
						{@const f = dFeature}
						{@const hx = f === 0 ? x(dThr) : (x(selBox[0][0]) + x(selBox[0][1])) / 2}
						{@const hy = f === 0 ? (yy(selBox[1][0]) + yy(selBox[1][1])) / 2 : yy(dThr)}
						<line
							class="draft"
							x1={f === 0 ? hx : x(selBox[0][0])}
							x2={f === 0 ? hx : x(selBox[0][1])}
							y1={f === 0 ? yy(selBox[1][0]) : hy}
							y2={f === 0 ? yy(selBox[1][1]) : hy}
						/>
						<circle
							class="handle"
							class:dragging
							cx={hx}
							cy={hy}
							r="9"
							tabindex="0"
							role="slider"
							aria-label={q(f, dThr)}
							aria-valuemin={selBox[f][0]}
							aria-valuemax={selBox[f][1]}
							aria-valuenow={dThr}
							aria-valuetext={q(f, dThr)}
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
								dThr = Math.min(selBox[f][1], Math.max(selBox[f][0], snap(dThr + d)));
							}}
						/>
					{/if}
				{/snippet}
			</Chart>
			{#if mode === 'manual'}
				<p class="hint">{L.hintPick} {selLeaf && !splitProblem ? L.hintDrag : ''}</p>
			{/if}
			<Legend items={legendItems} />
		</div>

		<div class="readout">
			<Scoreboard
				metric={E.accTrain}
				yours={mode === 'manual' ? yoursTrain : stepTrain}
				yoursLabel={mode === 'manual' ? undefined : t(lang, 'fit.current')}
				yoursColor={mode === 'manual' ? 'var(--series-3)' : 'var(--series-2)'}
				best={mode === 'manual' ? refTrain : finalTrain}
				matchedText={mode === 'manual' ? undefined : ''}
				format={pct}
				higherIsBetter
			/>
			<table class="acc tabular">
				<caption>{L.accTable}</caption>
				<thead>
					<tr
						><th scope="col"><span class="visually-hidden">{L.model}</span></th><th scope="col"
							>{L.train}</th
						><th scope="col">{L.test}</th></tr
					>
				</thead>
				<tbody>
					{#if mode === 'manual'}
						<tr
							><th scope="row">{L.rowYours}</th><td>{pct(yoursTrain)}</td><td>{pct(yoursTest)}</td
							></tr
						>
						<tr>
							<th scope="row">{fill(L.rowCart3, { d: MAX_YOU_DEPTH })}</th>
							<td>{pct(refTrain)}</td><td>{pct(refTest)}</td>
						</tr>
					{:else}
						<tr
							><th scope="row">{L.rowStep}</th><td>{pct(stepTrain)}</td><td>{pct(stepTest)}</td></tr
						>
						<tr
							><th scope="row">{L.rowFinal}</th><td>{pct(finalTrain)}</td><td>{pct(finalTest)}</td
							></tr
						>
					{/if}
				</tbody>
			</table>

			{#if mode === 'manual'}
				{#if !selNode}
					<p class="note">{L.noneSelected}</p>
				{:else if selLeaf}
					<p class="note strong tabular">
						{fill(L.selectedLeaf, { n: selLeaf.n, items: E.items, i: fmtImp(selLeaf.impurity) })}
					</p>
					<p class="note">{chipText(selLeaf.value)}</p>
					{#if splitProblem === 'depth'}
						<p class="note">{fill(L.depthLimit, { n: MAX_YOU_DEPTH })}</p>
					{:else if splitProblem === 'pure'}
						<p class="note">{L.pure}</p>
					{/if}
					{#if splitProblem !== 'depth' && splitProblem !== 'pure' && selBox && draft}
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
							min={selBox[dFeature][0]}
							max={selBox[dFeature][1]}
							step={STEP}
							format={(v) => fmt(lang, v, 2)}
						/>
						<p class="note strong tabular">{q(dFeature, dThr)}</p>
						<p class="note tabular">
							<span class="gain">{L.gain}: {fmt(lang, draft.gain, 3)}</span>
						</p>
						<p class="note tabular">
							{fill(L.childYes, { t: fmt(lang, dThr, 2), n: draft.left.n, items: E.items })}
							({chipText(draft.left.value)}, {impLabel}
							{fmtImp(draft.left.impurity)})
						</p>
						<p class="note tabular">
							{fill(L.childNo, { t: fmt(lang, dThr, 2), n: draft.right.n, items: E.items })}
							({chipText(draft.right.value)}, {impLabel}
							{fmtImp(draft.right.impurity)})
						</p>
						{#if cartHere}
							<p class="note tabular">
								{#if matchesCart}{L.cartMatch}{:else}
									{fill(L.cartHere, {
										q: q(cartHere.feature, cartHere.threshold),
										g: fmt(lang, cartHere.gain, 3)
									})}
								{/if}
							</p>
						{/if}
						{#if splitProblem === 'empty'}<p class="note">{L.emptySide}</p>{/if}
						<div class="buttons">
							<Button variant="primary" onclick={commit} disabled={splitProblem !== null}
								>{L.split}</Button
							>
							<Button onclick={useCart} disabled={!cartHere || matchesCart}>{L.useCart}</Button>
						</div>
					{/if}
				{:else}
					<p class="note strong">
						{fill(L.selectedSplit, { q: q(selNode.feature!, selNode.threshold!) })}
					</p>
					<Button onclick={removeSplit}>{L.remove}</Button>
				{/if}
			{:else}
				<p class="note strong tabular">
					{#if cur.split}
						{fill(L.stepN, {
							i: stepper.index,
							n: states.length - 1,
							q: stepQuestion,
							g: fmt(lang, cur.gain, 3)
						})}
					{:else}
						{L.step0}
					{/if}
				</p>
				{#if stepper.atEnd && states.length > 1}<p class="note">{L.sameAsFinal}</p>{/if}
				{#if example === 'prints'}
					<p class="note">
						{fill(L.staircase, {
							l: expansion.length + 1,
							a: pct(finalTrain),
							b: pct(finalTest)
						})}
					</p>
				{:else if finalTrain - finalTest >= 0.05}
					<p class="note">{fill(L.overfit, { a: pct(finalTrain), b: pct(finalTest) })}</p>
				{/if}
				<p class="note">{fill(L.caption, { l: expansion.length + 1, d: treeDepth(cart) })}</p>
				<p class="note strong">{L.curveTitle}</p>
				<Chart
					label={L.curveChart}
					height={170}
					margin={{ top: 8, right: 12, bottom: 34, left: 48 }}
				>
					{#snippet children({ innerWidth, innerHeight })}
						{@const sx = scaleLinear()
							.domain([1, Math.max(2, fullDepth)])
							.range([0, innerWidth])}
						{@const sy = scaleLinear().domain([0.5, 1]).range([innerHeight, 0])}
						<AxisY
							scale={sy}
							{innerWidth}
							ticks={4}
							grid
							format={(v) => `${Math.round(v * 100)} %`}
						/>
						<AxisX
							scale={sx}
							{innerHeight}
							tickValues={curve.map((c) => c.d)}
							label={L.depthAxis}
						/>
						<Line
							points={curve.map((c) => ({ x: c.d, y: c.train }))}
							xScale={sx}
							yScale={sy}
							color="var(--series-1)"
						/>
						<Line
							points={curve.map((c) => ({ x: c.d, y: c.test }))}
							xScale={sx}
							yScale={sy}
							color="var(--series-4)"
						/>
						{#if limit !== Infinity}<RuleX
								value={Math.min(limit, fullDepth)}
								xScale={sx}
								{innerHeight}
							/>{/if}
					{/snippet}
				</Chart>
				<Legend items={curveLegend} />
			{/if}
		</div>
	</div>

	<div class="diagram">
		<TreeDiagram
			tree={shown}
			featureNames={E.features}
			classNames={E.classes}
			classColors={CLASS_COLORS}
			impurityLabel={impLabel}
			yesLabel={L.yes}
			noLabel={L.no}
			label={L.diagram}
			selected={diagramSelected}
			onselect={mode === 'manual' ? selectNode : undefined}
			format={fmtImp}
		/>
		<p class="hint">{L.diagramLegend}</p>
	</div>
</div>

<PythonPanel
	code={python({
		example,
		x1: ds.train.map((p) => p.x1),
		x2: ds.train.map((p) => p.x2),
		y,
		testX1: ds.test.map((p) => p.x1),
		testX2: ds.test.map((p) => p.x2),
		testY: test.y,
		classNames: text.en[example].classes,
		bounds: BOUNDS,
		criterion,
		maxDepth: pyDepth,
		yours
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
	.diagram {
		min-width: 0;
	}
	.hint {
		margin: 0.25rem 0 0.5rem;
		font-size: 0.85rem;
		color: var(--ink-2);
	}
	.area {
		fill: none;
		pointer-events: none;
	}
	.overlay {
		pointer-events: none;
	}
	.region {
		stroke: none;
	}
	.region.pickable {
		cursor: pointer;
	}
	.region.chosen {
		stroke: var(--ink);
		stroke-width: 2;
		stroke-dasharray: 5 4;
	}
	.truth {
		stroke: var(--ink-2);
		stroke-width: 1.5;
		stroke-dasharray: 6 5;
	}
	.split {
		stroke: var(--ink);
		stroke-width: 2.5;
		stroke-linecap: round;
	}
	.pt {
		stroke: var(--surface);
		stroke-width: 1.5;
	}
	.pt-test {
		fill: none;
		stroke-width: 2;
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
	.gain {
		color: var(--ink);
		font-weight: 700;
	}
	.acc {
		border-collapse: collapse;
		font-size: 0.85rem;
		width: 100%;
	}
	.acc caption {
		text-align: left;
		color: var(--ink-2);
		padding-bottom: 0.15rem;
	}
	.acc th,
	.acc td {
		padding: 0.15rem 0.3rem;
		text-align: right;
		font-weight: 400;
	}
	.acc td,
	.acc thead th {
		white-space: nowrap;
	}
	.acc th:first-child {
		text-align: left;
		padding-left: 0;
	}
	.acc thead th {
		color: var(--ink-2);
		border-bottom: 1px solid var(--border);
	}
	@media (max-width: 720px) {
		.main {
			grid-template-columns: minmax(0, 1fr);
		}
	}
</style>

<script lang="ts">
	import { scaleLinear } from 'd3';
	import { untrack } from 'svelte';
	import { currentLang, fmt, t } from '#lib/i18n/index.ts';
	import { dbscan, dbscanEvents, epsNeighborhoods, kDistances } from '#lib/ml/dbscan.ts';
	import { hdbscan, levelAt } from '#lib/ml/hdbscan.ts';
	import { optics, opticsCut, opticsXi } from '#lib/ml/optics.ts';
	import { adjustedRandIndex, fitKMeans } from '#lib/ml/kmeans.ts';
	import {
		DENSITY_BOUNDS,
		densityFixes,
		densityGroups,
		PATH_BOUNDS,
		pathFixGroups,
		pathFixes
	} from '#lib/data/clusters.ts';
	import Chart from '#lib/viz/Chart.svelte';
	import AxisX from '#lib/viz/AxisX.svelte';
	import AxisY from '#lib/viz/AxisY.svelte';
	import Line from '#lib/viz/Line.svelte';
	import RuleY from '#lib/viz/RuleY.svelte';
	import Slider from '#lib/ui/Slider.svelte';
	import Button from '#lib/ui/Button.svelte';
	import SegmentedControl from '#lib/ui/SegmentedControl.svelte';
	import Scoreboard from '#lib/ui/Scoreboard.svelte';
	import PlayControls from '#lib/ui/PlayControls.svelte';
	import { Stepper } from '#lib/ui/stepper.svelte.ts';
	import PythonPanel from '#lib/python/PythonPanel.svelte';
	import CondensedTree from './CondensedTree.svelte';
	import ReachabilityPlot from './ReachabilityPlot.svelte';
	import { python } from './python.ts';

	type Example = 'paths' | 'densities';
	const EXAMPLES = {
		paths: { fixes: pathFixes, groups: pathFixGroups, bounds: PATH_BOUNDS, eps: 0.12, min: 4 },
		densities: {
			fixes: densityFixes,
			groups: densityGroups,
			bounds: DENSITY_BOUNDS,
			eps: 0.08,
			min: 5
		}
	};
	/** ε values of the agreement curve in the densities example. */
	const EPS_GRID = Array.from({ length: 48 }, (_, i) => Number((0.03 + 0.01 * i).toFixed(2)));

	const text = {
		en: {
			eps: 'Radius ε (km)',
			minSamples: 'Min. samples (incl. the point itself)',
			xAxis: 'km east',
			yAxis: 'km north',
			chart:
				'Map of GPS fixes in a park, coloured by the clusters DBSCAN finds for your radius and minimum number of samples. Noise is drawn as grey crosses.',
			chartSteps:
				'Map of GPS fixes in a park. DBSCAN labels the points one after another; points not yet reached are hollow and grey.',
			fix: 'Fix {i}, {x} km east, {y} km north: {kind}',
			kindCore: 'core point',
			kindBorder: 'border point',
			kindNoise: 'noise',
			hintPick: 'Click a fix, or move between fixes with the arrow keys, to draw its ε circle.',
			hintNone: 'No fix selected.',
			picked: 'Fix {i}: {n} points within ε (itself included) → {kind}.',
			pickedCore: 'That is at least {m}, so it is a core point.',
			pickedBorder:
				'That is fewer than {m}, but a core point is within ε, so it is a border point.',
			pickedNoise: 'That is fewer than {m} and no core point is within ε, so it is noise.',
			legCore: 'core point',
			legBorder: 'border point',
			legNoise: 'noise',
			legOpen: 'not reached yet',
			legNote: 'Colour and shape = cluster',
			clusters: 'Clusters',
			noise: 'Noise points',
			cores: 'Core points',
			metric: 'Adjusted Rand index (1 = the true paths)',
			metricGroups: 'Adjusted Rand index (1 = the true groups)',
			kmeans: 'K-Means (k = 2)',
			capStart: 'Press play: DBSCAN starts at the first core point it finds.',
			capSeed: 'Cluster {c} starts at a core point.',
			capCore: 'A core point joins cluster {c}; its neighbours will follow.',
			capBorder: 'A border point joins cluster {c}: few neighbours, but next to a core point.',
			capNoise: 'Left over: no core point reaches this point. Noise.',
			capDone: 'Done: {c} clusters, {n} noise points.',
			stepCount: '{i} of {n} points labelled',
			kdist: 'k-distance plot',
			kdistChart:
				'Line chart of every fix’s distance to its min-samples-th nearest fix, sorted ascending, with a horizontal rule at your ε.',
			kdistX: 'fixes, sorted',
			kdistY: 'distance (km)',
			kdistNote:
				'Fixes below the ε rule are core points ({n} of {total}). The knee, where the curve turns steeply upward, suggests an ε.',
			exPaths: 'Two paths',
			exDensities: 'Different densities',
			scenarioPaths: 'GPS fixes along two curved paths in a park, plus stray fixes.',
			scenarioDensities:
				'A crowded playground right next to a café terrace, a wide meadow with fewer people, and stray fixes. Can one ε find all three?',
			bestEps: 'Best single ε (min. samples {m})',
			sweep: 'Agreement for every ε (min. samples {m})',
			sweepChart:
				'Line chart of the adjusted Rand index of DBSCAN against ε at your minimum number of samples, with your ε marked.',
			sweepY: 'adj. Rand index',
			sweepNote:
				'The best any single ε reaches here is {best}, at ε = {eps}. Small ε keeps playground and café apart but calls the meadow noise; large ε holds the meadow together but merges the two.',
			algo: 'Algorithm',
			algoDbscan: 'DBSCAN (your ε)',
			algoHdbscan: 'HDBSCAN (every ε)',
			algoOptics: 'OPTICS (ordering)',
			extract: 'Clusters from',
			extractXi: 'steepness ξ',
			extractCut: 'cut at your ε',
			xi: 'Steepness ξ',
			chartO:
				'Map of GPS fixes. OPTICS visits them one by one: grey dots are visited, hollow ones not yet; each line joins a fix to the fix it was reached from. At the end the colours are the extracted clusters.',
			legVisited: 'visited',
			legReach: 'reached from',
			oStart:
				'Press play: OPTICS starts at the first fix and always moves on to the unvisited fix that is easiest to reach. Each step adds one bar to the reachability plot.',
			oStep: 'Fix {i} visited ({k} of {n}): reachability {r} km.',
			oNew: 'Fix {i} visited ({k} of {n}): no visited fix reaches it, so it starts a new walk (bar ∞).',
			oDoneCut:
				'All fixes visited. Cut at your ε = {eps} km: each valley below the line is a cluster. Result: {c} clusters, {n} noise points.',
			oDoneXi:
				'All fixes visited. ξ = {xi}: a cluster starts where the plot drops by at least {pct} % and ends where it rises as steeply. Result: {c} clusters, {n} noise points.',
			oLabelCut: 'OPTICS, cut at ε',
			oLabelXi: 'OPTICS, ξ = {xi}',
			reach: 'Reachability plot',
			reachChart:
				'Bar chart of every fix’s reachability distance in OPTICS order. Low valleys are dense groups, peaks are the gaps between them; your ε is a dashed line.',
			reachAxis: 'reachability (km)',
			reachOrder: 'fixes in OPTICS order',
			reachNote:
				'Valleys are dense groups, peaks the gaps between them: a sparse group is a shallow, wide valley. Cutting at your ε (dashed) gives DBSCAN’s clusters.',
			reachNoteXi:
				'Under the plot: the nested clusters ξ finds. Inner ones come first, and each fix keeps the first cluster that claims it; those are coloured.',
			minClusterSize: 'Min. cluster size (= min. samples)',
			chartH:
				'Map of GPS fixes. HDBSCAN lowers ε step by step: grey lines are spanning-tree edges no longer than ε, colours are the clusters at that ε, crosses are fixes that have fallen out.',
			legIn: 'in a cluster',
			legRoot: 'not split yet',
			legOut: 'fallen out (noise)',
			legEdge: 'tree edge ≤ ε',
			hStart:
				'Press play: HDBSCAN starts at a large ε, where all fixes form one cluster, and lowers it.',
			hLevel: 'ε = {eps} km. Clusters of at least {m} fixes: {c}. Fallen out: {n}.',
			hSplit: 'A cluster has split into two parts of at least {m} fixes each.',
			hSelect:
				'Selection: HDBSCAN keeps the most stable clusters, each at its own ε. Result: {c} clusters, {n} noise points.',
			hdbLabel: 'HDBSCAN',
			tree: 'Condensed tree',
			treeChart:
				'Condensed tree of HDBSCAN. Every cluster is a bar that starts where it splits off its parent and narrows as fixes fall out; ε shrinks downward. The clusters HDBSCAN keeps are filled.',
			treeAxis: 'ε (km), log scale',
			treeYourEps: 'your ε',
			treeNote:
				'Each bar is a cluster: it narrows as fixes fall out and ends where it splits or empties. The dashed line is your ε; DBSCAN with that ε cuts the tree there.',
			treeNoteFinal:
				'Stability: every fix adds how long it stays in the cluster, measured in 1/ε, so staying while ε gets small counts most. From the bottom up, a cluster is kept if it is more stable than its sub-clusters together, otherwise they replace it. The numbers are the stabilities of the kept clusters.'
		},
		de: {
			eps: 'Radius ε (km)',
			minSamples: 'Mindestanzahl (Punkt selbst zählt mit)',
			xAxis: 'km nach Osten',
			yAxis: 'km nach Norden',
			chart:
				'Karte von GPS-Punkten in einem Park, eingefärbt nach den Clustern, die DBSCAN für deinen Radius und deine Mindestanzahl findet. Rauschen ist als graues Kreuz gezeichnet.',
			chartSteps:
				'Karte von GPS-Punkten in einem Park. DBSCAN beschriftet die Punkte nacheinander; noch nicht erreichte Punkte sind grau und hohl.',
			fix: 'Punkt {i}, {x} km östlich, {y} km nördlich: {kind}',
			kindCore: 'Kernpunkt',
			kindBorder: 'Randpunkt',
			kindNoise: 'Rauschen',
			hintPick:
				'Klick auf einen Punkt oder wechsle mit den Pfeiltasten zwischen den Punkten, um seinen ε-Kreis zu zeichnen.',
			hintNone: 'Kein Punkt gewählt.',
			picked: 'Punkt {i}: {n} Punkte innerhalb von ε (er selbst mitgezählt) → {kind}.',
			pickedCore: 'Das sind mindestens {m}, also ist er ein Kernpunkt.',
			pickedBorder:
				'Das sind weniger als {m}, aber ein Kernpunkt liegt innerhalb von ε, also ist er ein Randpunkt.',
			pickedNoise:
				'Das sind weniger als {m} und kein Kernpunkt liegt innerhalb von ε, also ist er Rauschen.',
			legCore: 'Kernpunkt',
			legBorder: 'Randpunkt',
			legNoise: 'Rauschen',
			legOpen: 'noch nicht erreicht',
			legNote: 'Farbe und Form = Cluster',
			clusters: 'Cluster',
			noise: 'Rauschpunkte',
			cores: 'Kernpunkte',
			metric: 'Adjusted Rand Index (1 = die wahren Wege)',
			metricGroups: 'Adjusted Rand Index (1 = die wahren Gruppen)',
			kmeans: 'K-Means (k = 2)',
			capStart: 'Drück auf Start: DBSCAN beginnt beim ersten Kernpunkt, den es findet.',
			capSeed: 'Cluster {c} beginnt an einem Kernpunkt.',
			capCore: 'Ein Kernpunkt kommt zu Cluster {c}; seine Nachbarn folgen.',
			capBorder:
				'Ein Randpunkt kommt zu Cluster {c}: wenige Nachbarn, aber direkt neben einem Kernpunkt.',
			capNoise: 'Übrig: Kein Kernpunkt erreicht diesen Punkt. Rauschen.',
			capDone: 'Fertig: {c} Cluster, {n} Rauschpunkte.',
			stepCount: '{i} von {n} Punkten beschriftet',
			kdist: 'k-Distanz-Diagramm',
			kdistChart:
				'Liniendiagramm: Abstand jedes Punkts zu seinem Mindestanzahl-ten nächsten Punkt, aufsteigend sortiert, mit einer waagerechten Linie bei deinem ε.',
			kdistX: 'Punkte, sortiert',
			kdistY: 'Abstand (km)',
			kdistNote:
				'Punkte unter der ε-Linie sind Kernpunkte ({n} von {total}). Das Knie, wo die Kurve steil ansteigt, deutet auf ein passendes ε.',
			exPaths: 'Zwei Wege',
			exDensities: 'Unterschiedliche Dichte',
			scenarioPaths:
				'GPS-Punkte entlang zweier geschwungener Wege in einem Park, dazu verstreute Punkte.',
			scenarioDensities:
				'Ein voller Spielplatz direkt neben einer Café-Terrasse, eine weite Wiese mit weniger Leuten und verstreute Punkte. Findet ein einziges ε alle drei?',
			bestEps: 'Bestes einzelnes ε (Mindestanzahl {m})',
			sweep: 'Übereinstimmung für jedes ε (Mindestanzahl {m})',
			sweepChart:
				'Liniendiagramm des Adjusted Rand Index von DBSCAN gegen ε bei deiner Mindestanzahl, mit deinem ε markiert.',
			sweepY: 'Adj. Rand Index',
			sweepNote:
				'Das Beste, was ein einzelnes ε hier erreicht, ist {best}, bei ε = {eps}. Kleines ε hält Spielplatz und Café getrennt, erklärt die Wiese aber zu Rauschen; großes ε hält die Wiese zusammen, verschmilzt aber die beiden.',
			algo: 'Algorithmus',
			algoDbscan: 'DBSCAN (dein ε)',
			algoHdbscan: 'HDBSCAN (jedes ε)',
			algoOptics: 'OPTICS (Reihenfolge)',
			extract: 'Cluster aus',
			extractXi: 'Steilheit ξ',
			extractCut: 'Schnitt bei deinem ε',
			xi: 'Steilheit ξ',
			chartO:
				'Karte von GPS-Punkten. OPTICS besucht sie einen nach dem anderen: Graue Punkte sind besucht, hohle noch nicht; jede Linie verbindet einen Punkt mit dem Punkt, von dem aus er erreicht wurde. Am Ende zeigen die Farben die gefundenen Cluster.',
			legVisited: 'besucht',
			legReach: 'erreicht von',
			oStart:
				'Drück auf Start: OPTICS beginnt beim ersten Punkt und geht immer zum unbesuchten Punkt weiter, der am leichtesten zu erreichen ist. Jeder Schritt fügt dem Erreichbarkeitsdiagramm einen Balken hinzu.',
			oStep: 'Punkt {i} besucht ({k} von {n}): Erreichbarkeit {r} km.',
			oNew: 'Punkt {i} besucht ({k} von {n}): Kein besuchter Punkt erreicht ihn, er beginnt also einen neuen Weg (Balken ∞).',
			oDoneCut:
				'Alle Punkte besucht. Schnitt bei deinem ε = {eps} km: Jedes Tal unter der Linie ist ein Cluster. Ergebnis: {c} Cluster, {n} Rauschpunkte.',
			oDoneXi:
				'Alle Punkte besucht. ξ = {xi}: Ein Cluster beginnt, wo das Diagramm um mindestens {pct} % fällt, und endet, wo es ebenso steil steigt. Ergebnis: {c} Cluster, {n} Rauschpunkte.',
			oLabelCut: 'OPTICS, Schnitt bei ε',
			oLabelXi: 'OPTICS, ξ = {xi}',
			reach: 'Erreichbarkeitsdiagramm',
			reachChart:
				'Balkendiagramm der Erreichbarkeitsdistanz jedes Punkts in OPTICS-Reihenfolge. Tiefe Täler sind dichte Gruppen, Spitzen die Lücken dazwischen; dein ε ist eine gestrichelte Linie.',
			reachAxis: 'Erreichbarkeit (km)',
			reachOrder: 'Punkte in OPTICS-Reihenfolge',
			reachNote:
				'Täler sind dichte Gruppen, Spitzen die Lücken dazwischen: Eine dünne Gruppe ist ein flaches, breites Tal. Ein Schnitt bei deinem ε (gestrichelt) ergibt die Cluster von DBSCAN.',
			reachNoteXi:
				'Unter dem Diagramm: die verschachtelten Cluster, die ξ findet. Innere kommen zuerst, und jeder Punkt behält den ersten Cluster, der ihn beansprucht; diese sind farbig.',
			minClusterSize: 'Mindestgröße Cluster (= Mindestanzahl)',
			chartH:
				'Karte von GPS-Punkten. HDBSCAN verkleinert ε Schritt für Schritt: Graue Linien sind Spannbaum-Kanten, die nicht länger als ε sind, Farben die Cluster bei diesem ε, Kreuze herausgefallene Punkte.',
			legIn: 'in einem Cluster',
			legRoot: 'noch nicht geteilt',
			legOut: 'herausgefallen (Rauschen)',
			legEdge: 'Baumkante ≤ ε',
			hStart:
				'Drück auf Start: HDBSCAN beginnt bei großem ε, wo alle Punkte ein Cluster bilden, und verkleinert es.',
			hLevel: 'ε = {eps} km. Cluster mit mindestens {m} Punkten: {c}. Herausgefallen: {n}.',
			hSplit: 'Ein Cluster ist in zwei Teile mit je mindestens {m} Punkten zerfallen.',
			hSelect:
				'Auswahl: HDBSCAN behält die stabilsten Cluster, jedes bei seinem eigenen ε. Ergebnis: {c} Cluster, {n} Rauschpunkte.',
			hdbLabel: 'HDBSCAN',
			tree: 'Verdichteter Baum',
			treeChart:
				'Verdichteter Baum von HDBSCAN. Jedes Cluster ist ein Balken, der beginnt, wo es sich vom Elterncluster abspaltet, und schmaler wird, wenn Punkte herausfallen; ε wird nach unten kleiner. Die Cluster, die HDBSCAN behält, sind gefüllt.',
			treeAxis: 'ε (km), logarithmisch',
			treeYourEps: 'dein ε',
			treeNote:
				'Jeder Balken ist ein Cluster: Er wird schmaler, wenn Punkte herausfallen, und endet, wo er sich teilt oder leer ist. Die gestrichelte Linie ist dein ε; DBSCAN mit diesem ε schneidet den Baum dort.',
			treeNoteFinal:
				'Stabilität: Jeder Punkt trägt bei, wie lange er im Cluster bleibt, gemessen in 1/ε; Bleiben bei kleinem ε zählt also am meisten. Von unten nach oben bleibt ein Cluster, wenn es stabiler ist als seine Teilcluster zusammen, sonst ersetzen sie es. Die Zahlen sind die Stabilitäten der behaltenen Cluster.'
		}
	};

	const lang = $derived(currentLang());
	const L = $derived(text[lang]);
	const fill = (s: string, vars: Record<string, string | number>) =>
		s.replace(/\{(\w+)\}/g, (_, k) => String(vars[k]));

	let example = $state<Example>('paths');
	const ex = $derived(EXAMPLES[example]);
	const groups = $derived(ex.groups);
	const X = $derived(ex.fixes.map((p) => [p.x, p.y]));
	const N = $derived(X.length);
	const XD = $derived(ex.bounds[0]);
	const YD = $derived(ex.bounds[1]);
	const kmAri = adjustedRandIndex(
		fitKMeans(
			pathFixes.map((p) => [p.x, p.y]),
			2,
			{ seed: 0, nInit: 10 }
		).labels,
		pathFixGroups
	);
	/** Point indices ordered left to right, for arrow-key navigation. */
	const order = $derived(X.map((_, i) => i).sort((a, b) => X[a][0] - X[b][0] || X[a][1] - X[b][1]));

	let mode = $state<'manual' | 'model'>('manual');
	/** Which algorithm Algorithm mode shows; kept when the example changes. */
	let algo = $state<'dbscan' | 'optics' | 'hdbscan'>('dbscan');
	/** OPTICS: how clusters are read off the reachability plot. */
	let extract = $state<'xi' | 'cut'>('xi');
	let xi = $state(0.05);
	let eps = $state(EXAMPLES.paths.eps);
	let minSamples = $state(EXAMPLES.paths.min);

	const exampleOptions = $derived([
		{ value: 'paths' as const, label: L.exPaths },
		{ value: 'densities' as const, label: L.exDensities }
	]);
	function setExample(next: Example) {
		if (next === example) return;
		example = next;
		reset();
	}

	/** Densities example: agreement with the true groups for every ε, at the current minimum. */
	const sweep = $derived(
		example === 'densities'
			? EPS_GRID.map((e) => adjustedRandIndex(dbscan(X, e, minSamples).labels, groups))
			: []
	);
	const sweepBest = $derived.by(() => {
		let b = 0;
		sweep.forEach((v, i) => {
			if (v > sweep[b] + 1e-12) b = i;
		});
		return { ari: sweep[b] ?? NaN, eps: EPS_GRID[b] };
	});
	let selected = $state<number | null>(null);
	const stepper = new Stepper({ interval: 90 });
	$effect(() => () => stepper.pause());

	const result = $derived(dbscan(X, eps, minSamples));
	const events = $derived(dbscanEvents(X, eps, minSamples));
	const hood = $derived(epsNeighborhoods(X, eps));
	const kd = $derived(kDistances(X, minSamples));
	const kdSorted = $derived([...kd].sort((a, b) => a - b));
	const nCore = $derived(result.kinds.filter((k) => k === 'core').length);

	// Algorithm mode: step i shows the first i events.
	$effect(() => {
		const n = events.length;
		untrack(() => stepper.load(n + 1, { play: false }));
	});
	$effect(() => {
		if (mode !== 'model') untrack(() => stepper.pause());
	});
	const step = $derived(stepper.index);
	const hd = $derived(mode === 'model' && algo === 'hdbscan');
	const op = $derived(mode === 'model' && algo === 'optics');
	const current = $derived(mode === 'model' && !hd && !op && step > 0 ? events[step - 1] : null);

	// ---- OPTICS: walk through the ordering one fix per step, then extract ----
	const opt = $derived(optics(X, minSamples));
	const oXi = $derived(opticsXi(opt, minSamples, xi));
	const oLabels = $derived(extract === 'xi' ? oXi.labels : opticsCut(opt, eps));
	const ostepper = new Stepper({ interval: 90 });
	$effect(() => () => ostepper.pause());
	$effect(() => {
		const n = opt.ordering.length + 1;
		untrack(() => ostepper.load(n, { play: false }));
	});
	$effect(() => {
		if (!op) untrack(() => ostepper.pause());
	});
	const oVisited = $derived(ostepper.index);
	const oFinal = $derived(oVisited >= opt.ordering.length);
	const oCurrent = $derived(oVisited > 0 && !oFinal ? opt.ordering[oVisited - 1] : null);
	const oVisitedSet = $derived(new Set(opt.ordering.slice(0, oVisited)));
	const oCount = $derived({
		c: new Set(oLabels.filter((l) => l >= 0)).size,
		n: oLabels.filter((l) => l < 0).length
	});
	const oCaption = $derived.by(() => {
		if (oFinal)
			return extract === 'xi'
				? fill(L.oDoneXi, { xi: fmt(lang, xi, 2), pct: Math.round(xi * 100), ...oCount })
				: fill(L.oDoneCut, { eps: fmtEps(eps), ...oCount });
		if (oCurrent === null) return L.oStart;
		const r = opt.reachability[oCurrent];
		const vars = { i: oCurrent + 1, k: oVisited, n: opt.ordering.length, r: fmtEps(r) };
		return fill(Number.isFinite(r) ? L.oStep : L.oNew, vars);
	});

	// ---- HDBSCAN: min. cluster size = min. samples = your minimum ----
	const hdb = $derived(hdbscan(X, minSamples));
	const LEVELS = 60;
	/** Bottom of the tree chart: where nearly all fixes have fallen out (ignores the few densest). */
	const lambdaMax = $derived.by(() => {
		const out = hdb.leaves.map((l) => l.lambda).sort((a, b) => a - b);
		return out[Math.floor(0.95 * (out.length - 1))] * 1.05;
	});
	/** Levels of the sweep: λ = 1/ε, log-spaced from just above the first split to the bottom. */
	const lambdas = $derived.by(() => {
		const lo = Math.min((hdb.clusters[0].death || lambdaMax) * 0.7, lambdaMax / 2);
		return Array.from({ length: LEVELS }, (_, i) => lo * (lambdaMax / lo) ** (i / (LEVELS - 1)));
	});
	const hstepper = new Stepper({ interval: 220 });
	$effect(() => () => hstepper.pause());
	$effect(() => {
		const n = lambdas.length + 1;
		untrack(() => hstepper.load(n, { play: false }));
	});
	$effect(() => {
		if (!hd) untrack(() => hstepper.pause());
	});
	const hFinal = $derived(hstepper.index >= LEVELS);
	const hLambda = $derived(hFinal ? null : lambdas[hstepper.index]);
	/** Condensed cluster per fix at the current level (−1 = fallen out); at the end, the kept one. */
	const hIds = $derived(
		hLambda === null ? hdb.labels.map((l) => (l < 0 ? -1 : hdb.selected[l])) : levelAt(hdb, hLambda)
	);
	/** Colour index per condensed cluster: kept ones in label order, then the others. */
	const hColour = $derived.by(() => {
		const order = [
			...hdb.selected,
			...hdb.clusters.filter((c) => c.id > 0 && !c.selected).map((c) => c.id)
		];
		const index: number[] = [];
		order.forEach((id, i) => (index[id] = i));
		return index;
	});
	const countClusters = (ids: number[]) => new Set(ids.filter((i) => i >= 0)).size;
	const hEdges = $derived(hLambda === null ? [] : hdb.mst.filter((e) => e.d * hLambda <= 1));
	const hCaption = $derived.by(() => {
		const out = hIds.filter((i) => i < 0).length;
		const c = countClusters(hIds);
		if (hLambda === null) return fill(L.hSelect, { c, n: out });
		const level = fill(L.hLevel, { eps: fmtEps(1 / hLambda), m: minSamples, c, n: out });
		const i = hstepper.index;
		if (i === 0) return `${L.hStart} ${level}`;
		const split = c > countClusters(levelAt(hdb, lambdas[i - 1]));
		return split ? `${fill(L.hSplit, { m: minSamples })} ${level}` : level;
	});
	const fmtEps = (v: number) => fmt(lang, v, v < 0.1 ? 3 : 2);

	/** Label of fixes still in the undivided root cluster (HDBSCAN). */
	const ROOT = -2;
	interface View {
		label: number | null;
		kind: 'core' | 'border' | 'noise' | null;
	}
	const view = $derived.by<View[]>(() => {
		if (op)
			return oFinal
				? oLabels.map((l) => (l < 0 ? { label: -1, kind: 'noise' } : { label: l, kind: 'core' }))
				: X.map((_, i) =>
						oVisitedSet.has(i) ? { label: ROOT, kind: 'core' } : { label: null, kind: null }
					);
		if (hd)
			return hIds.map((id) =>
				id < 0
					? { label: -1, kind: 'noise' }
					: id === 0
						? { label: ROOT, kind: 'core' }
						: { label: hColour[id], kind: 'core' }
			);
		if (mode === 'manual')
			return result.labels.map((label, i) => ({ label, kind: result.kinds[i] }));
		const v: View[] = X.map(() => ({ label: null, kind: null }));
		for (let s = 0; s < step; s++) {
			const e = events[s];
			v[e.index] = { label: e.label, kind: e.kind };
		}
		return v;
	});
	const viewLabels = $derived(view.map((v) => v.label ?? -1));
	const yourAri = $derived(adjustedRandIndex(op ? oLabels : viewLabels, groups));
	const nClusters = $derived(
		op ? oCount.c : new Set(viewLabels.filter((l) => l >= 0 || l === ROOT)).size
	);
	const nNoise = $derived(op ? oCount.n : view.filter((v) => v.kind === 'noise').length);
	/** The fix the current step is about (ringed on the map). */
	const focus = $derived(op ? oCurrent : (current?.index ?? null));
	/** Lines on the map: HDBSCAN's tree edges ≤ ε, or OPTICS' links to the predecessor. */
	const mapEdges = $derived(
		hd
			? hEdges
			: op && !oFinal
				? opt.ordering
						.slice(0, oVisited)
						.filter((p) => opt.predecessor[p] >= 0)
						.map((p) => ({ a: opt.predecessor[p], b: p }))
				: []
	);
	const labelled = $derived(view.filter((v) => v.label !== null).length);

	const circleAt = $derived(
		mode === 'manual' ? selected : hd || op ? null : (current?.index ?? null)
	);
	const selNeighbours = $derived(selected === null ? 0 : hood[selected].length);
	const selKind = $derived(selected === null ? null : result.kinds[selected]);

	const caption = $derived.by(() => {
		if (!current) return step === 0 ? L.capStart : '';
		const first = step === 1 || events[step - 2].label !== current.label;
		if (current.kind === 'noise') return L.capNoise;
		if (current.kind === 'core')
			return fill(first ? L.capSeed : L.capCore, { c: current.label + 1 });
		return fill(L.capBorder, { c: current.label + 1 });
	});
	const finished = $derived(mode === 'model' && step === events.length && events.length > 0);

	const kindName = (k: 'core' | 'border' | 'noise') =>
		k === 'core' ? L.kindCore : k === 'border' ? L.kindBorder : L.kindNoise;

	function reset() {
		stepper.pause();
		eps = ex.eps;
		minSamples = ex.min;
		selected = null;
		stepper.load(events.length + 1, { play: false });
	}

	// Plot geometry: equal km per pixel on both axes, so ε circles are true circles.
	const ASPECT = $derived((XD[1] - XD[0]) / (YD[1] - YD[0]));
	let boxWidth = $state(0);
	const chartHeight = $derived(Math.round((Math.max(boxWidth, 280) - 68) / ASPECT + 60));

	const clusterColor = (c: number) => `var(--series-${(c % 8) + 1})`;
	const algoOptions = $derived([
		{ value: 'dbscan' as const, label: L.algoDbscan },
		{ value: 'optics' as const, label: L.algoOptics },
		{ value: 'hdbscan' as const, label: L.algoHdbscan }
	]);
	const extractOptions = $derived([
		{ value: 'xi' as const, label: L.extractXi },
		{ value: 'cut' as const, label: L.extractCut }
	]);
	const modeOptions = $derived([
		{ value: 'manual' as const, label: t(lang, 'fit.manual') },
		{ value: 'model' as const, label: t(lang, 'fit.model') }
	]);

	let els: (SVGGElement | null)[] = $state([]);
	function onKey(e: KeyboardEvent, i: number) {
		if (e.key === 'Enter' || e.key === ' ') {
			e.preventDefault();
			selected = i;
			return;
		}
		const dir =
			e.key === 'ArrowRight' || e.key === 'ArrowUp'
				? 1
				: e.key === 'ArrowLeft' || e.key === 'ArrowDown'
					? -1
					: 0;
		if (!dir) return;
		e.preventDefault();
		const pos = order.indexOf(i) + dir;
		if (pos < 0 || pos >= N) return;
		selected = order[pos];
		els[order[pos]]?.focus();
	}
	const tabbable = $derived(selected ?? order[0]);
	const fmtKm = (v: number) => fmt(lang, v, 2);
</script>

{#snippet mark(c: number, kind: 'core' | 'border' | null, cx: number, cy: number)}
	{@const r = 4.6}
	{@const col = clusterColor(c)}
	{@const shape = c % 3}
	{@const hollow = kind === 'border'}
	{#if shape === 0}
		<circle class="pt" class:hollow style:--c={col} {cx} {cy} r={r + 0.4} />
	{:else if shape === 1}
		<rect
			class="pt"
			class:hollow
			style:--c={col}
			x={cx - r}
			y={cy - r}
			width={2 * r}
			height={2 * r}
		/>
	{:else}
		<path
			class="pt"
			class:hollow
			style:--c={col}
			d="M{cx},{cy - r - 1.5}L{cx + r + 1.5},{cy + r}L{cx - r - 1.5},{cy + r}Z"
		/>
	{/if}
{/snippet}

{#snippet cross(cx: number, cy: number)}
	<path
		class="cross"
		d="M{cx - 3.5},{cy - 3.5}L{cx + 3.5},{cy + 3.5}M{cx - 3.5},{cy + 3.5}L{cx + 3.5},{cy - 3.5}"
	/>
{/snippet}

{#snippet glyph(i: number, cx: number, cy: number)}
	{@const v = view[i]}
	{#if v.label === null}
		<circle class="open" {cx} {cy} r="4" />
	{:else if v.label === ROOT}
		<circle class="rootpt" {cx} {cy} r="3.6" />
	{:else if v.kind === 'noise'}
		{@render cross(cx, cy)}
	{:else}
		{@render mark(v.label, v.kind, cx, cy)}
	{/if}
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
		<p class="note scenario">
			{example === 'densities' ? L.scenarioDensities : L.scenarioPaths}
		</p>
	</div>
	<div class="top">
		<div class="field">
			<span class="label">{t(lang, 'fit.mode')}</span>
			<SegmentedControl label={t(lang, 'fit.mode')} options={modeOptions} bind:value={mode} />
		</div>
		{#if mode === 'model'}
			<div class="field">
				<span class="label">{L.algo}</span>
				<SegmentedControl label={L.algo} options={algoOptions} bind:value={algo} />
			</div>
		{/if}
		{#if op}
			<div class="field">
				<span class="label">{L.extract}</span>
				<SegmentedControl label={L.extract} options={extractOptions} bind:value={extract} />
			</div>
		{/if}
	</div>

	<div class="controls">
		{#if op && extract === 'xi'}
			<Slider
				label={L.xi}
				bind:value={xi}
				min={0.01}
				max={0.3}
				step={0.01}
				format={(v) => fmt(lang, v, 2)}
			/>
		{/if}
		<Slider
			label={L.eps}
			bind:value={eps}
			min={0.05}
			max={0.5}
			step={0.01}
			format={(v) => fmt(lang, v, 2)}
		/>
		<Slider
			label={hd ? L.minClusterSize : L.minSamples}
			bind:value={minSamples}
			min={2}
			max={10}
			step={1}
			format={(v) => String(v)}
		/>
		<div class="buttons">
			<Button onclick={reset}>{t(lang, 'controls.reset')}</Button>
		</div>
	</div>
	{#if mode === 'model'}<PlayControls stepper={hd ? hstepper : op ? ostepper : stepper} />{/if}

	<div class="main">
		<div class="plot" bind:clientWidth={boxWidth}>
			<Chart
				label={hd ? L.chartH : op ? L.chartO : mode === 'model' ? L.chartSteps : L.chart}
				height={chartHeight}
			>
				{#snippet children({ innerWidth, innerHeight })}
					{@const unit = Math.min(innerWidth / (XD[1] - XD[0]), innerHeight / (YD[1] - YD[0]))}
					{@const x = scaleLinear()
						.domain(XD)
						.range([0, unit * (XD[1] - XD[0])])}
					{@const y = scaleLinear()
						.domain(YD)
						.range([unit * (YD[1] - YD[0]), 0])}
					<AxisY scale={y} {innerWidth} label={L.yAxis} grid ticks={5} format={fmtKm} />
					<AxisX scale={x} {innerHeight} label={L.xAxis} ticks={6} format={fmtKm} />
					{#each mapEdges as e, k (k)}
						<line
							class="edge"
							x1={x(X[e.a][0])}
							y1={y(X[e.a][1])}
							x2={x(X[e.b][0])}
							y2={y(X[e.b][1])}
						/>
					{/each}
					{#if circleAt !== null}
						<circle class="reach" cx={x(X[circleAt][0])} cy={y(X[circleAt][1])} r={eps * unit} />
					{/if}
					{#each X as p, i (i)}
						{#if mode === 'manual'}
							<g
								bind:this={els[i]}
								class="hit"
								role="button"
								tabindex={i === tabbable ? 0 : -1}
								aria-pressed={selected === i}
								aria-label={fill(L.fix, {
									i: i + 1,
									x: fmtKm(p[0]),
									y: fmtKm(p[1]),
									kind: kindName(result.kinds[i])
								})}
								onclick={() => (selected = i)}
								onkeydown={(e) => onKey(e, i)}
							>
								<circle class="target" cx={x(p[0])} cy={y(p[1])} r="9" />
								{@render glyph(i, x(p[0]), y(p[1]))}
								{#if selected === i}<circle class="sel" cx={x(p[0])} cy={y(p[1])} r="9" />{/if}
							</g>
						{:else}
							<g class:now={focus === i}>
								{@render glyph(i, x(p[0]), y(p[1]))}
							</g>
							{#if focus === i}
								<circle class="sel" cx={x(p[0])} cy={y(p[1])} r="9" />
							{/if}
						{/if}
					{/each}
				{/snippet}
			</Chart>
			<ul class="legend">
				{#if op && !oFinal}
					<li>
						<svg width="14" height="14" viewBox="-7 -7 14 14" aria-hidden="true"
							><circle class="rootpt" r="3.6" /></svg
						>{L.legVisited}
					</li>
					<li>
						<svg width="14" height="14" viewBox="-7 -7 14 14" aria-hidden="true"
							><circle class="open" r="4" /></svg
						>{L.legOpen}
					</li>
					<li>
						<svg width="18" height="14" viewBox="-9 -7 18 14" aria-hidden="true"
							><line class="edge" x1="-8" x2="8" y1="0" y2="0" /></svg
						>{L.legReach}
					</li>
				{:else if hd || op}
					<li>
						<svg width="14" height="14" viewBox="-7 -7 14 14" aria-hidden="true"
							><circle class="pt" r="5" style="--c: var(--series-1)" /></svg
						>{L.legIn}
					</li>
					{#if hd && !hFinal}
						<li>
							<svg width="14" height="14" viewBox="-7 -7 14 14" aria-hidden="true"
								><circle class="rootpt" r="3.6" /></svg
							>{L.legRoot}
						</li>
						<li>
							<svg width="18" height="14" viewBox="-9 -7 18 14" aria-hidden="true"
								><line class="edge" x1="-8" x2="8" y1="0" y2="0" /></svg
							>{L.legEdge}
						</li>
					{/if}
					<li>
						<svg width="14" height="14" viewBox="-7 -7 14 14" aria-hidden="true">
							{@render cross(0, 0)}
						</svg>{L.legOut}
					</li>
				{:else}
					<li>
						<svg width="14" height="14" viewBox="-7 -7 14 14" aria-hidden="true"
							><circle class="pt" r="5" style="--c: var(--series-1)" /></svg
						>{L.legCore}
					</li>
					<li>
						<svg width="14" height="14" viewBox="-7 -7 14 14" aria-hidden="true"
							><circle class="pt hollow" r="5" style="--c: var(--series-1)" /></svg
						>{L.legBorder}
					</li>
					<li>
						<svg width="14" height="14" viewBox="-7 -7 14 14" aria-hidden="true">
							{@render cross(0, 0)}
						</svg>{L.legNoise}
					</li>
					{#if mode === 'model'}
						<li>
							<svg width="14" height="14" viewBox="-7 -7 14 14" aria-hidden="true"
								><circle class="open" r="4" /></svg
							>{L.legOpen}
						</li>
					{/if}
				{/if}
				<li class="note">{L.legNote}</li>
			</ul>
			{#if mode === 'manual'}
				<p class="hint" role="status">
					{#if selected === null}
						{L.hintPick}
					{:else}
						{fill(L.picked, {
							i: selected + 1,
							n: selNeighbours,
							kind: selKind ? kindName(selKind) : ''
						})}
						{selKind === 'core'
							? fill(L.pickedCore, { m: minSamples })
							: selKind === 'border'
								? fill(L.pickedBorder, { m: minSamples })
								: fill(L.pickedNoise, { m: minSamples })}
					{/if}
				</p>
			{:else if op}
				<p class="hint" role="status"><strong>{oCaption}</strong></p>
			{:else if hd}
				<p class="hint" role="status"><strong>{hCaption}</strong></p>
			{:else}
				<p class="hint" role="status">
					<strong>{caption}</strong>
					{#if finished}{fill(L.capDone, { c: nClusters, n: nNoise })}{/if}
					<span class="tabular">({fill(L.stepCount, { i: labelled, n: N })})</span>
				</p>
			{/if}
		</div>

		<div class="readout">
			<Scoreboard
				metric={example === 'densities' ? L.metricGroups : L.metric}
				yours={yourAri}
				yoursLabel={op
					? extract === 'xi'
						? fill(L.oLabelXi, { xi: fmt(lang, xi, 2) })
						: L.oLabelCut
					: hd && hFinal
						? L.hdbLabel
						: mode === 'model'
							? t(lang, 'fit.current')
							: undefined}
				yoursColor={mode === 'model' ? 'var(--series-2)' : undefined}
				best={example === 'densities' ? sweepBest.ari : kmAri}
				bestLabel={example === 'densities' ? fill(L.bestEps, { m: minSamples }) : L.kmeans}
				higherIsBetter
				matchedText=""
				showGap={false}
				format={(v) => fmt(lang, v, 2)}
			/>
			<dl class="stats tabular">
				<div>
					<dt>{L.clusters}</dt>
					<dd>{nClusters}</dd>
				</div>
				<div>
					<dt>{L.noise}</dt>
					<dd>{nNoise}</dd>
				</div>
				{#if !hd && !op}
					<div>
						<dt>{L.cores}</dt>
						<dd>{nCore}</dd>
					</div>
				{/if}
			</dl>
			{#if hd}
				<p class="label">{L.tree}</p>
				<CondensedTree
					result={hdb}
					lambda={hLambda}
					lambdaMin={lambdas[0] * 0.85}
					{lambdaMax}
					final={hFinal}
					colorOf={(id) => (id === 0 ? 'var(--ink-2)' : clusterColor(hColour[id] ?? 0))}
					{eps}
					label={L.treeChart}
					axisLabel={L.treeAxis}
					yourEps={L.treeYourEps}
					formatEps={(v) => fmt(lang, v, v < 0.1 ? 3 : v < 1 ? 2 : 0)}
					formatStability={(v) => fmt(lang, v, 0)}
				/>
				<p class="note">{hFinal ? L.treeNoteFinal : L.treeNote}</p>
			{:else if op}
				<p class="label">{L.reach}</p>
				<ReachabilityPlot
					result={opt}
					visited={oVisited}
					final={oFinal}
					labels={oLabels}
					colorOf={clusterColor}
					{eps}
					xi={extract === 'xi' ? oXi : null}
					label={L.reachChart}
					axisLabel={L.reachAxis}
					orderLabel={L.reachOrder}
					yourEps={L.treeYourEps}
					formatKm={(v) => fmt(lang, v, 2)}
				/>
				<p class="note">{oFinal && extract === 'xi' ? L.reachNoteXi : L.reachNote}</p>
			{:else if example === 'densities'}
				<p class="label">{fill(L.sweep, { m: minSamples })}</p>
				<Chart
					label={L.sweepChart}
					height={150}
					margin={{ top: 8, right: 10, bottom: 34, left: 44 }}
				>
					{#snippet children({ innerWidth, innerHeight })}
						{@const sx = scaleLinear()
							.domain([EPS_GRID[0], EPS_GRID.at(-1)!])
							.range([0, innerWidth])}
						{@const sy = scaleLinear().domain([0, 1]).range([innerHeight, 0])}
						<AxisY
							scale={sy}
							{innerWidth}
							ticks={3}
							label={L.sweepY}
							format={(v) => fmt(lang, v, 1)}
						/>
						<AxisX scale={sx} {innerHeight} ticks={4} label="ε (km)" format={fmtKm} />
						<Line
							points={sweep.map((v, i) => ({ x: EPS_GRID[i], y: v }))}
							xScale={sx}
							yScale={sy}
							color="var(--series-1)"
						/>
						<line class="epsmark" x1={sx(eps)} x2={sx(eps)} y1={0} y2={innerHeight} />
						<circle class="best" cx={sx(sweepBest.eps)} cy={sy(sweepBest.ari)} r="4.5" />
					{/snippet}
				</Chart>
				<p class="note">
					{fill(L.sweepNote, { best: fmt(lang, sweepBest.ari, 2), eps: fmtKm(sweepBest.eps) })}
				</p>
			{/if}
			{#if !hd && !op}
				<p class="label">{L.kdist}</p>
				<Chart
					label={L.kdistChart}
					height={170}
					margin={{ top: 8, right: 10, bottom: 34, left: 44 }}
				>
					{#snippet children({ innerWidth, innerHeight })}
						{@const top = Math.max(0.6, Math.ceil(Math.max(...kdSorted) * 10) / 10)}
						{@const sx = scaleLinear()
							.domain([0, N - 1])
							.range([0, innerWidth])}
						{@const sy = scaleLinear().domain([0, top]).range([innerHeight, 0]).clamp(true)}
						<AxisY scale={sy} {innerWidth} ticks={4} label={L.kdistY} format={fmtKm} />
						<AxisX scale={sx} {innerHeight} ticks={4} label={L.kdistX} />
						<Line
							points={kdSorted.map((v, i) => ({ x: i, y: v }))}
							xScale={sx}
							yScale={sy}
							color="var(--series-1)"
						/>
						<RuleY value={eps} yScale={sy} {innerWidth} label="ε" color="var(--series-2)" dashed />
					{/snippet}
				</Chart>
				<p class="note">{fill(L.kdistNote, { n: nCore, total: N })}</p>
			{/if}
		</div>
	</div>
</div>

<PythonPanel
	code={python({
		x: ex.fixes.map((p) => p.x),
		y: ex.fixes.map((p) => p.y),
		groups,
		eps,
		minSamples,
		densities: example === 'densities',
		algo: hd ? 'hdbscan' : op ? 'optics' : 'dbscan',
		extract,
		xi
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
	.epsmark {
		stroke: var(--series-2);
		stroke-width: 1.5;
		stroke-dasharray: 4 3;
	}
	.best {
		fill: var(--series-2);
		stroke: var(--surface);
		stroke-width: 1;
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
		margin: 0;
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
		margin: 0.25rem 0 0.5rem;
		font-size: 0.85rem;
		color: var(--ink-2);
		min-height: 2.6em;
	}
	.legend {
		list-style: none;
		display: flex;
		flex-wrap: wrap;
		gap: 0.3rem 1rem;
		margin: 0.25rem 0 0;
		padding: 0;
		font-size: 0.85rem;
		color: var(--ink-2);
	}
	.legend li {
		display: inline-flex;
		align-items: center;
		gap: 0.35rem;
	}
	.pt {
		fill: var(--c);
		stroke: var(--surface);
		stroke-width: 1;
	}
	.pt.hollow {
		fill: var(--surface);
		stroke: var(--c);
		stroke-width: 2;
	}
	.cross {
		fill: none;
		stroke: var(--ink-2);
		stroke-width: 1.6;
		stroke-linecap: round;
	}
	.rootpt {
		fill: var(--ink-2);
		opacity: 0.75;
	}
	.edge {
		stroke: var(--ink-2);
		stroke-width: 1.2;
		opacity: 0.55;
	}
	.open {
		fill: var(--surface);
		stroke: var(--ink-2);
		stroke-width: 1.2;
		opacity: 0.7;
	}
	.target {
		fill: transparent;
	}
	.hit {
		cursor: pointer;
		outline: none;
	}
	.sel {
		fill: none;
		stroke: var(--ink);
		stroke-width: 2;
	}
	.hit:focus-visible .target {
		stroke: var(--accent);
		stroke-width: 2.5;
	}
	.reach {
		fill: color-mix(in srgb, var(--ink) 7%, transparent);
		stroke: var(--ink-2);
		stroke-width: 1.5;
		stroke-dasharray: 5 4;
		pointer-events: none;
	}
	.readout {
		background: var(--surface-2);
		border-radius: 8px;
		padding: 0.8rem 1rem;
		display: grid;
		gap: 0.5rem;
	}
	.stats {
		display: flex;
		flex-wrap: wrap;
		gap: 0.25rem 1.25rem;
		margin: 0;
	}
	.stats div {
		display: flex;
		gap: 0.4rem;
		align-items: baseline;
	}
	.stats dt {
		font-size: 0.85rem;
		color: var(--ink-2);
	}
	.stats dd {
		margin: 0;
		font-weight: 700;
	}
	.note {
		font-size: 0.85rem;
		color: var(--ink-2);
		margin: 0;
	}
	@media (max-width: 720px) {
		.main {
			grid-template-columns: minmax(0, 1fr);
		}
	}
</style>

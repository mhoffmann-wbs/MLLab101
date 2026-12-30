<!--
	What a t-SNE map hides: small inputs (group sizes, distances between groups, pure noise, a group
	inside a group), each next to its t-SNE map, a Swiss roll (3-D) whose PCA is shown instead, and a
	trefoil knot. High-dimensional inputs show their first two coordinates. A perplexity switch,
	pause, random starts and one number that compares the input (or PCA) with the map.
-->
<script lang="ts">
	import { onMount } from 'svelte';
	import { scaleLinear } from 'd3';
	import { currentLang, fmt, t } from '#lib/i18n/index.ts';
	import { createRng } from '#lib/ml/rng.ts';
	import { swissRoll, trefoil, tsneShapes, type ShapeId } from '#lib/data/clusters.ts';
	import { fitPca, pcaTransform } from '#lib/ml/pca.ts';
	import { fitKMeans, silhouette } from '#lib/ml/kmeans.ts';
	import {
		affinities,
		flatMap,
		klDivergence,
		loopBreaks,
		neighboursKept,
		randomStart,
		TsneRunner,
		unflatMap,
		type Affinities
	} from '#lib/ml/tsne.ts';
	import Chart from '#lib/viz/Chart.svelte';
	import Scatter3D from '#lib/viz/Scatter3D.svelte';
	import type { View3D } from '#lib/viz/project3d.ts';
	import Button from '#lib/ui/Button.svelte';
	import SegmentedControl from '#lib/ui/SegmentedControl.svelte';
	import PythonPanel from '#lib/python/PythonPanel.svelte';
	import { pythonHides } from './python.ts';
	import { MAX_ITER, stepFrame } from './pace.ts';

	type Shape = 'sizes' | 'distances' | 'noise' | 'nested' | 'roll' | 'knot';
	const ROLL_K = 10;
	const PERPLEXITIES = [2, 5, 30, 50, 100];
	const groupColor = (g: number) => ['var(--series-1)', 'var(--series-4)', 'var(--series-5)'][g];

	const text = {
		en: {
			exSizes: 'Group sizes',
			exDistances: 'Distances',
			exNoise: 'Pure noise',
			exRoll: 'Swiss roll',
			exNested: 'Group in a group',
			exKnot: 'Knot',
			count: 'Points per group',
			dims: 'Dimensions',
			scDistances200:
				'Three groups of 200: the same layout with five times as many points. Does a large perplexity still bring the far gap back?',
			scNoise100:
				'120 points from one round Gaussian cloud in 100 dimensions, again without any groups. The left plot shows their first two coordinates.',
			scNested:
				'Two groups of 75 points in 50 dimensions around the same centre: a wide one, and one 50 times tighter inside it. The left plot shows their first two coordinates.',
			scKnot:
				'200 points along a trefoil knot in 3-D, a closed loop that winds around itself, coloured along the loop. Does the map keep the loop closed, and does every run draw the same?',
			inputTitleHigh: 'The input: its first two of {d} coordinates',
			inputChartHigh:
				'Scatter plot of the first two of the {d} coordinates of the input points, coloured by their group.',
			inputTitleKnot: 'The knot seen from above (x and y)',
			inputChartKnot:
				'Scatter plot of the trefoil knot seen from above, coloured along the loop from blue to orange and back.',
			mapChartKnot: 'Scatter plot of the t-SNE map of the knot, coloured along the loop.',
			mNested: 'Spread of the outer group ÷ spread of the inner group (in all dimensions)',
			mKnot: 'Breaks in the loop: neighbours on the knot that the map pulls far apart',
			inFirst2: 'input, first two coordinates',
			readDistances200:
				'With 200 points per group even perplexity 100 sees only half of its own group, so the map spaces the groups evenly at every setting. The perplexity a map needs grows with the size of the groups; when the groups differ in size, there may be no single good value.',
			readNoise100:
				'In 100 dimensions almost all points lie about equally far from the centre and from each other, so there are no chance clumps to blow up: the map is an even cloud even at perplexity 5. Only at 2 does it clump a little.',
			readNested:
				'At a low perplexity the two groups mix. From 30 on the tight group sits in the middle, but blown up to a third or half the size of the wide one instead of a fiftieth; at 50 the wide group turns into a ring around it, a ring the input never had. At 100 the inner group shrinks to a dot.',
			readKnot:
				'At perplexity 2 each point sees little more than its two neighbours along the knot, and the loop tears. Runs that go on long enough often close it again, but not all of them, and each tears in different places. From 30 on, every run soon settles on the same closed loop. Press Random start a few times at each perplexity.',
			leftPlot: 'Left plot',
			view3d: '3-D',
			viewAbove: 'From above',
			inputTitle3dRoll: 'The roll in 3-D (drag to turn it)',
			inputTitle3dKnot: 'The knot in 3-D (drag to turn it)',
			inputChart3dRoll:
				'3-D scatter plot of the Swiss roll that you can turn, coloured from the inner end of the roll (blue) to the outer end (orange).',
			inputChart3dKnot:
				'3-D scatter plot of the trefoil knot that you can turn, coloured along the loop from blue to orange and back.',
			turn: 'Turn the 3-D view (arrow keys)',
			turned: 'turned {y}°, tilted {p}°',
			random: 'Random start',
			pause: 'Pause',
			resume: 'Continue',
			readyRandom: 'Iteration 0: the map starts from random tiny coordinates (start {s}).',
			paused: 'Paused at iteration {i} of {n}{phase} · KL {kl}',
			scRoll:
				'300 points on a flat sheet that is rolled up in 3-D, coloured from the inner to the outer end. PCA can only look at the roll from one direction. Does t-SNE unroll it?',
			inputTitleRoll: 'PCA of the 3-D roll (its best flat view)',
			inputChartRoll:
				'Scatter plot of the Swiss roll projected on its first two principal components, coloured from the inner end of the roll (blue) to the outer end (orange).',
			mapChartRoll:
				'Scatter plot of the t-SNE map of the Swiss roll, coloured from the inner end of the roll (blue) to the outer end (orange).',
			mRoll:
				'Of each point’s 10 nearest neighbours on the unrolled sheet, the share that are also its 10 nearest here',
			inPca: 'PCA',
			readRoll:
				'PCA looks along the axis of the roll: the spiral stays visible, but the height is lost, so points from the bottom and the top of the sheet land on top of each other. t-SNE keeps each point next to its neighbours on the sheet; it may tear the sheet into pieces, but it does not fold it.',
			scSizes:
				'Two groups of 60 points: a tight one and one that is spread out ten times as wide. How big are they on the map?',
			scDistances:
				'Three groups of 40: two close together, the third five times as far away. Does the map keep the gaps?',
			scNoise:
				'120 points from one round Gaussian cloud, with no groups at all. Does the map invent some?',
			perplexity: 'Perplexity',
			run: 'Run t-SNE',
			inputTitle: 'The input (2-D, so you can see it)',
			mapTitle: 't-SNE map',
			inputChart: 'Scatter plot of the input points, coloured by their group, drawn to scale.',
			mapChart: 'Scatter plot of the t-SNE map of the same points, coloured by their group.',
			ready: 'Iteration 0: the map starts from the PCA of the input, shrunk to tiny coordinates.',
			running: 'Iteration {i} of {n}{phase} · KL {kl}',
			early: ' (early exaggeration)',
			done: 'Converged after {i} iterations · KL {kl}',
			doneLimit: 'Stopped at the limit of {n} iterations · KL {kl}',
			mSizes: 'Spread of the wide group ÷ spread of the tight group',
			mDistances: 'Far gap ÷ near gap (between group centres)',
			mNoise: 'Best silhouette of K-Means, k = 2…8 (higher = clumpier)',
			inInput: 'input',
			onMap: 'map',
			afterRun: 'after the run or on pause',
			readSizes:
				'Every point gets about the same number of neighbours, so the wide group is stretched and the tight group is blown up until both look alike.',
			readDistances:
				'Once two groups are apart, t-SNE barely cares how far. At 50 and 100 the run converges and the ratio settles. At 30 it never converges, and the far group drifts away for as long as the run goes: pause at different iterations and compare.',
			readNoise:
				'At a low perplexity each point only looks at a handful of neighbours, and chance clumps in the noise turn into islands that look like clusters.',
			pythonLabel: 'Python code: what the t-SNE map hides'
		},
		de: {
			exSizes: 'Gruppengrößen',
			exDistances: 'Abstände',
			exNoise: 'Reines Rauschen',
			exRoll: 'Biskuitrolle',
			exNested: 'Gruppe in Gruppe',
			exKnot: 'Knoten',
			count: 'Punkte je Gruppe',
			dims: 'Dimensionen',
			scDistances200:
				'Drei Gruppen mit je 200 Punkten: dieselbe Anordnung mit fünfmal so vielen Punkten. Bringt eine große Perplexität den großen Abstand noch zurück?',
			scNoise100:
				'120 Punkte aus einer runden Gauß-Wolke in 100 Dimensionen, wieder ganz ohne Gruppen. Links siehst du ihre ersten beiden Koordinaten.',
			scNested:
				'Zwei Gruppen mit je 75 Punkten in 50 Dimensionen um dieselbe Mitte: eine weite und eine 50-mal dichtere darin. Links siehst du ihre ersten beiden Koordinaten.',
			scKnot:
				'200 Punkte entlang eines Kleeblattknotens in 3-D, einer geschlossenen Schleife, die sich um sich selbst windet, entlang der Schleife eingefärbt. Bleibt die Schleife auf der Karte geschlossen, und zeichnet jeder Lauf dasselbe?',
			inputTitleHigh: 'Die Eingabe: ihre ersten beiden von {d} Koordinaten',
			inputChartHigh:
				'Streudiagramm der ersten beiden der {d} Koordinaten der Eingabepunkte, eingefärbt nach ihrer Gruppe.',
			inputTitleKnot: 'Der Knoten von oben (x und y)',
			inputChartKnot:
				'Streudiagramm des Kleeblattknotens von oben, entlang der Schleife von blau nach orange und zurück eingefärbt.',
			mapChartKnot: 'Streudiagramm der t-SNE-Karte des Knotens, entlang der Schleife eingefärbt.',
			mNested: 'Streuung der äußeren Gruppe ÷ Streuung der inneren Gruppe (in allen Dimensionen)',
			mKnot: 'Brüche in der Schleife: Nachbarn auf dem Knoten, die die Karte weit auseinanderzieht',
			inFirst2: 'Eingabe, erste beide Koordinaten',
			readDistances200:
				'Mit 200 Punkten je Gruppe sieht selbst Perplexität 100 nur die Hälfte der eigenen Gruppe, also verteilt die Karte die Gruppen bei jeder Einstellung gleichmäßig. Die Perplexität, die eine Karte braucht, wächst mit der Größe der Gruppen; sind die Gruppen verschieden groß, gibt es vielleicht keinen einzelnen guten Wert.',
			readNoise100:
				'In 100 Dimensionen liegen fast alle Punkte etwa gleich weit von der Mitte und voneinander entfernt, also gibt es keine zufälligen Klumpen, die sich aufblähen ließen: Die Karte ist selbst bei Perplexität 5 eine gleichmäßige Wolke. Erst bei 2 klumpt sie ein wenig.',
			readNested:
				'Bei kleiner Perplexität mischen sich die beiden Gruppen. Ab 30 sitzt die dichte Gruppe in der Mitte, aber auf ein Drittel bis die Hälfte der weiten aufgebläht statt auf ein Fünfzigstel; bei 50 wird die weite Gruppe zu einem Ring um sie, einem Ring, den die Eingabe nie hatte. Bei 100 schrumpft die innere Gruppe zu einem Punkt.',
			readKnot:
				'Bei Perplexität 2 sieht jeder Punkt kaum mehr als seine beiden Nachbarn entlang des Knotens, und die Schleife reißt. Läufe, die lange genug weiterlaufen, schließen sie oft wieder, aber nicht alle, und jeder reißt an anderen Stellen. Ab 30 kommt jeder Lauf bald bei derselben geschlossenen Schleife an. Drück bei jeder Perplexität ein paarmal auf Zufälliger Start.',
			leftPlot: 'Linkes Diagramm',
			view3d: '3-D',
			viewAbove: 'Von oben',
			inputTitle3dRoll: 'Die Rolle in 3-D (zum Drehen ziehen)',
			inputTitle3dKnot: 'Der Knoten in 3-D (zum Drehen ziehen)',
			inputChart3dRoll:
				'Drehbares 3-D-Streudiagramm der Biskuitrolle, eingefärbt vom inneren Ende der Rolle (blau) zum äußeren (orange).',
			inputChart3dKnot:
				'Drehbares 3-D-Streudiagramm des Kleeblattknotens, entlang der Schleife von blau nach orange und zurück eingefärbt.',
			turn: 'Die 3-D-Ansicht drehen (Pfeiltasten)',
			turned: 'gedreht um {y}°, geneigt um {p}°',
			random: 'Zufälliger Start',
			pause: 'Pause',
			resume: 'Weiter',
			readyRandom:
				'Iteration 0: Die Karte startet bei zufälligen winzigen Koordinaten (Start {s}).',
			paused: 'Angehalten bei Iteration {i} von {n}{phase} · KL {kl}',
			scRoll:
				'300 Punkte auf einer flachen Fläche, die in 3-D aufgerollt ist, eingefärbt vom inneren zum äußeren Ende. PCA kann die Rolle nur aus einer Richtung ansehen. Rollt t-SNE sie auf?',
			inputTitleRoll: 'PCA der 3-D-Rolle (ihre beste flache Ansicht)',
			inputChartRoll:
				'Streudiagramm der Biskuitrolle, projiziert auf ihre ersten beiden Hauptkomponenten, eingefärbt vom inneren Ende der Rolle (blau) zum äußeren (orange).',
			mapChartRoll:
				'Streudiagramm der t-SNE-Karte der Biskuitrolle, eingefärbt vom inneren Ende der Rolle (blau) zum äußeren (orange).',
			mRoll:
				'Von den 10 nächsten Nachbarn jedes Punkts auf der ausgerollten Fläche der Anteil, der auch hier seine 10 nächsten sind',
			inPca: 'PCA',
			readRoll:
				'PCA schaut entlang der Achse der Rolle: Die Spirale bleibt sichtbar, aber die Höhe geht verloren, also landen Punkte vom unteren und oberen Rand der Fläche aufeinander. t-SNE hält jeden Punkt bei seinen Nachbarn auf der Fläche; es kann die Fläche in Stücke reißen, faltet sie aber nicht.',
			scSizes:
				'Zwei Gruppen mit je 60 Punkten: eine dichte und eine zehnmal so weit gestreute. Wie groß sind sie auf der Karte?',
			scDistances:
				'Drei Gruppen mit je 40 Punkten: zwei nah beieinander, die dritte fünfmal so weit weg. Behält die Karte die Abstände?',
			scNoise:
				'120 Punkte aus einer runden Gauß-Wolke, ganz ohne Gruppen. Erfindet die Karte welche?',
			perplexity: 'Perplexität',
			run: 't-SNE starten',
			inputTitle: 'Die Eingabe (2-D, damit du sie sehen kannst)',
			mapTitle: 't-SNE-Karte',
			inputChart:
				'Streudiagramm der Eingabepunkte, eingefärbt nach ihrer Gruppe, maßstabsgetreu gezeichnet.',
			mapChart: 'Streudiagramm der t-SNE-Karte derselben Punkte, eingefärbt nach ihrer Gruppe.',
			ready:
				'Iteration 0: Die Karte startet bei der PCA der Eingabe, auf winzige Koordinaten geschrumpft.',
			running: 'Iteration {i} von {n}{phase} · KL {kl}',
			early: ' (Early Exaggeration)',
			done: 'Konvergiert nach {i} Iterationen · KL {kl}',
			doneLimit: 'Beim Limit von {n} Iterationen angehalten · KL {kl}',
			mSizes: 'Streuung der weiten Gruppe ÷ Streuung der dichten Gruppe',
			mDistances: 'Großer Abstand ÷ kleiner Abstand (zwischen den Gruppenmitten)',
			mNoise: 'Beste Silhouette von K-Means, k = 2…8 (höher = klumpiger)',
			inInput: 'Eingabe',
			onMap: 'Karte',
			afterRun: 'nach dem Lauf oder bei Pause',
			readSizes:
				'Jeder Punkt bekommt etwa gleich viele Nachbarn, also wird die weite Gruppe gestaucht und die dichte aufgebläht, bis beide gleich aussehen.',
			readDistances:
				'Sobald zwei Gruppen getrennt sind, ist es t-SNE fast egal, wie weit. Bei 50 und 100 konvergiert der Lauf, und das Verhältnis steht fest. Bei 30 konvergiert er nie, und die ferne Gruppe driftet weg, solange der Lauf geht: Drück bei verschiedenen Iterationen auf Pause und vergleiche.',
			readNoise:
				'Bei kleiner Perplexität schaut jeder Punkt nur auf eine Handvoll Nachbarn, und zufällige Klumpen im Rauschen werden zu Inseln, die wie Cluster aussehen.',
			pythonLabel: 'Python-Code: was die t-SNE-Karte verschweigt'
		}
	};
	const lang = $derived(currentLang());
	const L = $derived(text[lang]);
	const fill = (s: string, vars: Record<string, string | number>) =>
		s.replace(/\{(\w+)\}/g, (_, key) => String(vars[key]));

	let shape = $state<Shape>('sizes');
	let perplexity = $state(30);
	/** Distances: points per group (40 or 200). Pure noise: dimensions (2 or 100). */
	let count = $state(40);
	let dims = $state(2);
	/** Swiss roll and knot: the left plot in 3-D (turnable) or flat (PCA / from above). */
	let leftView = $state<'3d' | 'flat'>('3d');
	let rollView = $state<View3D>({ yaw: 0.35, pitch: 1.1, up: 1 });
	let knotView3 = $state<View3D>({ yaw: 0, pitch: 0.9, up: 2 });
	const threeD = $derived((shape === 'roll' || shape === 'knot') && leftView === '3d');
	/** Which entry of `tsneShapes` the current example and variant use. */
	const key = $derived<ShapeId | 'roll' | 'knot'>(
		shape === 'distances' && count === 200
			? 'distances200'
			: shape === 'noise' && dims === 100
				? 'noise100'
				: shape
	);
	/** The roll's best flat view and its colours, computed once. */
	const rollPca = pcaTransform(fitPca(swissRoll.X), swissRoll.X, 2);
	const [T_MIN, T_MAX] = [Math.min(...swissRoll.t), Math.max(...swissRoll.t)];
	const mix = (share: number) =>
		`color-mix(in oklab, var(--series-2) ${Math.round(100 * share)}%, var(--series-1))`;
	const rollColors = swissRoll.t.map((t) => mix((t - T_MIN) / (T_MAX - T_MIN)));
	/** The knot from above, coloured blue → orange → blue along the loop. */
	const knotView = trefoil.X.map(([x, y]) => [x, y]);
	const knotColors = trefoil.t.map((t) => mix((1 - Math.cos(t)) / 2));
	/** What t-SNE gets (X), what the left plot shows (view) and the colour of every point. */
	const data = $derived.by(() => {
		if (key === 'roll')
			return {
				X: swissRoll.X as number[][],
				view: rollPca,
				colors: rollColors,
				group: [] as number[]
			};
		if (key === 'knot')
			return {
				X: trefoil.X as number[][],
				view: knotView,
				colors: knotColors,
				group: [] as number[]
			};
		const d = tsneShapes[key];
		return {
			X: d.X,
			view: d.X[0].length > 2 ? d.X.map((r) => r.slice(0, 2)) : d.X,
			colors: d.group.map(groupColor),
			group: d.group
		};
	});
	const highDims = $derived(data.X[0].length > 2 && shape !== 'roll' && shape !== 'knot');

	let map = $state.raw<[number, number][]>([]);
	let iter = $state(0);
	let exaggerated = $state(true);
	let done = $state(false);
	let running = $state(false);
	let kl = $state(NaN);
	let atLimit = $state(false);
	/** 0: the run starts from PCA; otherwise the number of the random start. */
	let start = $state(0);
	let starts = 0;
	let run: TsneRunner | null = null;
	let frame = 0;
	const affCache: Record<string, Affinities> = {};

	/** The number that compares input and map for the current shape (any number of dimensions). */
	function measure(P: readonly (readonly number[])[], group: number[]): number {
		const dist = (a: readonly number[], b: readonly number[]) =>
			Math.sqrt(a.reduce((s, v, d) => s + (v - b[d]) ** 2, 0));
		const members = (g: number) => group.flatMap((v, i) => (v === g ? [i] : []));
		const centre = (g: number) => {
			const idx = members(g);
			return P[0].map((_, d) => idx.reduce((s, i) => s + P[i][d], 0) / idx.length);
		};
		const spread = (g: number) => {
			const c = centre(g);
			const idx = members(g);
			return idx.reduce((s, i) => s + dist(P[i], c), 0) / idx.length;
		};
		if (shape === 'roll') return neighboursKept(swissRoll.sheet, P, ROLL_K);
		if (shape === 'knot') return loopBreaks(trefoil.X, P);
		if (shape === 'sizes') return spread(1) / spread(0);
		if (shape === 'nested') return spread(0) / spread(1);
		if (shape === 'distances') {
			const [a, b, c] = [0, 1, 2].map(centre);
			return dist(b, c) / dist(a, b);
		}
		let best = -1;
		for (let k = 2; k <= 8; k++) {
			const fit = fitKMeans(P as number[][], k, { seed: 0, nInit: 10 });
			best = Math.max(best, silhouette(P as number[][], fit.labels));
		}
		return best;
	}
	/** The silhouette is a 2-D number, so noise in 100-D is judged on the coordinates shown. */
	const inputValue = $derived(
		measure(shape === 'noise' || shape === 'roll' ? data.view : data.X, data.group)
	);
	let mapValue = $state(NaN);

	/** scikit-learn's default start: the PCA map, scaled so that PC1 has standard deviation 1e-4. */
	function startMap(X: number[][]): Float64Array {
		const pm = pcaTransform(fitPca(X), X, 2);
		const m = pm.reduce((s, r) => s + r[0], 0) / pm.length;
		const sd = Math.sqrt(pm.reduce((s, r) => s + (r[0] - m) ** 2, 0) / pm.length);
		return flatMap(pm.map(([a, b]) => [(a / sd) * 1e-4, (b / sd) * 1e-4]));
	}

	function prepare(random = false) {
		cancelAnimationFrame(frame);
		running = false;
		const X = data.X;
		start = random ? ++starts : 0;
		const rng = createRng(start);
		run = new TsneRunner(
			(affCache[`${key}${perplexity}`] ??= affinities(X, perplexity)),
			random ? randomStart(X.length, () => rng.normal()) : startMap(X),
			{ maxIter: MAX_ITER }
		);
		mapValue = NaN;
		show();
	}
	function show() {
		if (!run) return;
		map = unflatMap(run.Y);
		iter = run.iter;
		exaggerated = run.exaggerated;
		done = run.done;
		atLimit = run.stopReason === 'max-iter';
		kl = klDivergence(run.aff, run.Y);
		if (run.done) mapValue = measure(map, data.group);
	}
	function play() {
		if (!run || run.done) prepare();
		const r = run!;
		running = true;
		if (matchMedia('(prefers-reduced-motion: reduce)').matches) {
			while (r.step());
			running = false;
			show();
			return;
		}
		const tick = () => {
			stepFrame(r);
			show();
			if (r.done) running = false;
			else frame = requestAnimationFrame(tick);
		};
		frame = requestAnimationFrame(tick);
	}
	/** Pausing also scores the map as it is, so you can follow how the number changes with the run. */
	function pause() {
		cancelAnimationFrame(frame);
		running = false;
		if (map.length) mapValue = measure(map, data.group);
	}
	function randomRun() {
		prepare(true);
		play();
	}

	onMount(() => {
		prepare();
		return () => cancelAnimationFrame(frame);
	});

	/** A new setting starts a new run, from PCA (or from a new random start, if the last one was). */
	function restart() {
		const random = start > 0;
		prepare(random);
		play();
	}
	function setShape(s: Shape) {
		if (s === shape) return;
		shape = s;
		restart();
	}
	function setPerplexity(p: number) {
		if (p === perplexity) return;
		perplexity = p;
		restart();
	}
	function setCount(n: number) {
		if (n === count) return;
		count = n;
		restart();
	}
	function setDims(n: number) {
		if (n === dims) return;
		dims = n;
		restart();
	}

	/** A square domain around the points, so that both axes use the same scale. */
	function square(P: readonly (readonly number[])[]): { x: [number, number]; y: [number, number] } {
		if (!P.length) return { x: [-1, 1], y: [-1, 1] };
		const xs = P.map((p) => p[0]);
		const ys = P.map((p) => p[1]);
		const cx = (Math.min(...xs) + Math.max(...xs)) / 2;
		const cy = (Math.min(...ys) + Math.max(...ys)) / 2;
		const half =
			Math.max(Math.max(...xs) - Math.min(...xs), Math.max(...ys) - Math.min(...ys), 1e-9) * 0.55;
		return { x: [cx - half, cx + half], y: [cy - half, cy + half] };
	}
	const inDomain = $derived(square(data.view));
	const mapDomain = $derived(square(map));

	const shapeOptions = $derived([
		{ value: 'sizes' as const, label: L.exSizes },
		{ value: 'distances' as const, label: L.exDistances },
		{ value: 'noise' as const, label: L.exNoise },
		{ value: 'nested' as const, label: L.exNested },
		{ value: 'roll' as const, label: L.exRoll },
		{ value: 'knot' as const, label: L.exKnot }
	]);
	const perplexityOptions = PERPLEXITIES.map((p) => ({ value: p, label: String(p) }));
	const countOptions = [40, 200].map((n) => ({ value: n, label: String(n) }));
	const dimsOptions = [2, 100].map((n) => ({ value: n, label: String(n) }));
	const leftOptions = $derived([
		{ value: '3d' as const, label: L.view3d },
		{ value: 'flat' as const, label: shape === 'roll' ? L.inPca : L.viewAbove }
	]);
	const scenario = $derived(
		{
			sizes: L.scSizes,
			distances: L.scDistances,
			distances200: L.scDistances200,
			noise: L.scNoise,
			noise100: L.scNoise100,
			nested: L.scNested,
			roll: L.scRoll,
			knot: L.scKnot
		}[key]
	);
	const metric = $derived(
		{
			sizes: L.mSizes,
			distances: L.mDistances,
			noise: L.mNoise,
			nested: L.mNested,
			roll: L.mRoll,
			knot: L.mKnot
		}[shape]
	);
	const reading = $derived(
		{
			sizes: L.readSizes,
			distances: L.readDistances,
			distances200: L.readDistances200,
			noise: L.readNoise,
			noise100: L.readNoise100,
			nested: L.readNested,
			roll: L.readRoll,
			knot: L.readKnot
		}[key]
	);
	const inputLabel = $derived(
		shape === 'roll' ? L.inPca : key === 'noise100' ? L.inFirst2 : L.inInput
	);
	const inputTitle = $derived(
		threeD
			? shape === 'roll'
				? L.inputTitle3dRoll
				: L.inputTitle3dKnot
			: shape === 'roll'
				? L.inputTitleRoll
				: shape === 'knot'
					? L.inputTitleKnot
					: highDims
						? fill(L.inputTitleHigh, { d: data.X[0].length })
						: L.inputTitle
	);
	const inputChart = $derived(
		threeD
			? shape === 'roll'
				? L.inputChart3dRoll
				: L.inputChart3dKnot
			: shape === 'roll'
				? L.inputChartRoll
				: shape === 'knot'
					? L.inputChartKnot
					: highDims
						? fill(L.inputChartHigh, { d: data.X[0].length })
						: L.inputChart
	);
	const mapChart = $derived(
		shape === 'roll' ? L.mapChartRoll : shape === 'knot' ? L.mapChartKnot : L.mapChart
	);
	const show2 = (v: number) =>
		!Number.isFinite(v)
			? L.afterRun
			: shape === 'noise'
				? fmt(lang, v, 2)
				: shape === 'roll'
					? `${fmt(lang, v * 100, 0)} %`
					: shape === 'knot'
						? String(v)
						: `${fmt(lang, v, 1)}×`;
	const phase = $derived(exaggerated ? L.early : '');
	const nMax = $derived(fmt(lang, MAX_ITER, 0));
	const klText = $derived(fmt(lang, kl, 3));
	const status = $derived(
		done
			? fill(atLimit ? L.doneLimit : L.done, { i: fmt(lang, iter, 0), n: nMax, kl: klText })
			: iter === 0
				? start > 0
					? fill(L.readyRandom, { s: start })
					: L.ready
				: running
					? fill(L.running, { i: fmt(lang, iter, 0), n: nMax, phase, kl: klText })
					: fill(L.paused, { i: fmt(lang, iter, 0), n: nMax, phase, kl: klText })
	);
	let boxWidth = $state(0);
	const plotHeight = $derived(Math.round(Math.min(Math.max(boxWidth * 0.95, 240), 340)));
</script>

<div class="panel sim">
	<div class="top">
		<div class="field">
			<span class="label">{t(lang, 'fit.example')}</span>
			<SegmentedControl
				label={t(lang, 'fit.example')}
				options={shapeOptions}
				bind:value={() => shape, setShape}
			/>
		</div>
		<p class="note scenario">{scenario}</p>
	</div>
	<div class="controls">
		<div class="field">
			<span class="label">{L.perplexity}</span>
			<SegmentedControl
				label={L.perplexity}
				options={perplexityOptions}
				bind:value={() => perplexity, setPerplexity}
			/>
		</div>
		{#if shape === 'distances'}
			<div class="field">
				<span class="label">{L.count}</span>
				<SegmentedControl
					label={L.count}
					options={countOptions}
					bind:value={() => count, setCount}
				/>
			</div>
		{:else if shape === 'roll' || shape === 'knot'}
			<div class="field">
				<span class="label">{L.leftPlot}</span>
				<SegmentedControl label={L.leftPlot} options={leftOptions} bind:value={leftView} />
			</div>
		{:else if shape === 'noise'}
			<div class="field">
				<span class="label">{L.dims}</span>
				<SegmentedControl label={L.dims} options={dimsOptions} bind:value={() => dims, setDims} />
			</div>
		{/if}
		<div class="buttons">
			{#if running}
				<Button variant="primary" onclick={pause}>{L.pause}</Button>
			{:else}
				<Button variant="primary" onclick={play}>
					{iter > 0 && !done ? L.resume : L.run}
				</Button>
			{/if}
			<Button onclick={randomRun}>{L.random}</Button>
		</div>
	</div>
	<p class="phase" role="status">{status}</p>

	<div class="maps">
		{#each [{ title: inputTitle, label: inputChart, P: data.view, dom: inDomain }, { title: L.mapTitle, label: mapChart, P: map, dom: mapDomain }] as view, v (v)}
			<figure bind:clientWidth={boxWidth}>
				<figcaption>{view.title}</figcaption>
				<Chart
					label={view.label}
					height={plotHeight}
					margin={{ top: 8, right: 8, bottom: 8, left: 8 }}
				>
					{#snippet children({ innerWidth, innerHeight })}
						{#if v === 0 && threeD}
							{#if shape === 'roll'}
								<Scatter3D
									points={swissRoll.X}
									colors={data.colors}
									{innerWidth}
									{innerHeight}
									bind:view={rollView}
									axisLabels={['x', 'y', 'z']}
									label={L.turn}
									describe={(y, p) => fill(L.turned, { y, p })}
								/>
							{:else}
								<Scatter3D
									points={trefoil.X}
									colors={data.colors}
									{innerWidth}
									{innerHeight}
									bind:view={knotView3}
									path="closed"
									axisLabels={['x', 'y', 'z']}
									label={L.turn}
									describe={(y, p) => fill(L.turned, { y, p })}
								/>
							{/if}
						{:else}
							{@const side = Math.min(innerWidth, innerHeight)}
							{@const x = scaleLinear()
								.domain(view.dom.x)
								.range([(innerWidth - side) / 2, (innerWidth + side) / 2])}
							{@const y = scaleLinear()
								.domain(view.dom.y)
								.range([(innerHeight + side) / 2, (innerHeight - side) / 2])}
							<rect
								class="frame"
								x={(innerWidth - side) / 2}
								y={(innerHeight - side) / 2}
								width={side}
								height={side}
							/>
							{#each view.P as p, i (i)}
								<circle
									class="pt"
									cx={x(p[0])}
									cy={y(p[1])}
									r="3.5"
									style="--c: {data.colors[i]}"
								/>
							{/each}
						{/if}
					{/snippet}
				</Chart>
			</figure>
		{/each}
	</div>

	<div class="readout">
		<p class="label">{metric}</p>
		<div class="vals tabular">
			<span>{inputLabel}: <strong>{show2(inputValue)}</strong></span>
			<span>{L.onMap}: <strong>{show2(mapValue)}</strong></span>
		</div>
		<p class="note">{reading}</p>
	</div>
</div>

<PythonPanel
	code={pythonHides({ shape: key, perplexity, data, t: swissRoll.t })}
	label={L.pythonLabel}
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
		gap: 0.4rem;
	}
	.phase {
		margin: 0;
		font-weight: 600;
		min-height: 1.5em;
	}
	.maps {
		display: grid;
		grid-template-columns: repeat(auto-fit, minmax(240px, 1fr));
		gap: 1rem 1.5rem;
	}
	figure {
		margin: 0;
		min-width: 0;
	}
	figcaption {
		font-size: 0.9rem;
		font-weight: 600;
		margin-bottom: 0.25rem;
	}
	.frame {
		fill: none;
		stroke: var(--border);
	}
	.pt {
		fill: var(--c);
		stroke: var(--surface);
		stroke-width: 0.8;
	}
	.readout {
		background: var(--surface-2);
		border-radius: 8px;
		padding: 0.8rem 1rem;
		display: grid;
		gap: 0.4rem;
	}
	.vals {
		display: flex;
		flex-wrap: wrap;
		gap: 0.5rem 2rem;
		font-size: 1.05rem;
	}
	.note {
		font-size: 0.85rem;
		color: var(--ink-2);
		margin: 0;
	}
</style>

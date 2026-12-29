<!--
	What a t-SNE map hides: three small 2-D inputs (group sizes, distances between groups, pure
	noise), each next to its t-SNE map, and a Swiss roll (3-D) whose PCA is shown instead. A
	perplexity switch and one number that compares the input (or PCA) with the map.
-->
<script lang="ts">
	import { onMount } from 'svelte';
	import { scaleLinear } from 'd3';
	import { currentLang, fmt, t } from '#lib/i18n/index.ts';
	import { swissRoll, tsneShapes } from '#lib/data/clusters.ts';
	import { fitPca, pcaTransform } from '#lib/ml/pca.ts';
	import { fitKMeans, silhouette } from '#lib/ml/kmeans.ts';
	import {
		affinities,
		flatMap,
		neighboursKept,
		TsneRunner,
		unflatMap,
		type Affinities
	} from '#lib/ml/tsne.ts';
	import Chart from '#lib/viz/Chart.svelte';
	import Button from '#lib/ui/Button.svelte';
	import SegmentedControl from '#lib/ui/SegmentedControl.svelte';
	import PythonPanel from '#lib/python/PythonPanel.svelte';
	import { pythonHides } from './python.ts';

	type Shape = 'sizes' | 'distances' | 'noise' | 'roll';
	const ROLL_K = 10;
	const PERPLEXITIES = [5, 30, 100];
	const PER_FRAME = 10;
	const groupColor = (g: number) => ['var(--series-1)', 'var(--series-4)', 'var(--series-5)'][g];

	const text = {
		en: {
			exSizes: 'Group sizes',
			exDistances: 'Distances',
			exNoise: 'Pure noise',
			exRoll: 'Swiss roll',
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
			running: 'Iteration {i} of 1000{phase}',
			early: ' (early exaggeration)',
			done: 'Done after {i} iterations.',
			mSizes: 'Spread of the wide group ÷ spread of the tight group',
			mDistances: 'Far gap ÷ near gap (between group centres)',
			mNoise: 'Best silhouette of K-Means, k = 2…8 (higher = clumpier)',
			inInput: 'input',
			onMap: 'map',
			afterRun: 'after the run',
			readSizes:
				'Every point gets about the same number of neighbours, so the wide group is stretched and the tight group is blown up until both look alike.',
			readDistances:
				'Once two groups are apart, t-SNE barely cares how far. Only a perplexity close to the size of the data brings some of the large gap back.',
			readNoise:
				'At a low perplexity each point only looks at a handful of neighbours, and chance clumps in the noise turn into islands that look like clusters.',
			pythonLabel: 'Python code: what the t-SNE map hides'
		},
		de: {
			exSizes: 'Gruppengrößen',
			exDistances: 'Abstände',
			exNoise: 'Reines Rauschen',
			exRoll: 'Biskuitrolle',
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
			running: 'Iteration {i} von 1000{phase}',
			early: ' (Early Exaggeration)',
			done: 'Fertig nach {i} Iterationen.',
			mSizes: 'Streuung der weiten Gruppe ÷ Streuung der dichten Gruppe',
			mDistances: 'Großer Abstand ÷ kleiner Abstand (zwischen den Gruppenmitten)',
			mNoise: 'Beste Silhouette von K-Means, k = 2…8 (höher = klumpiger)',
			inInput: 'Eingabe',
			onMap: 'Karte',
			afterRun: 'nach dem Lauf',
			readSizes:
				'Jeder Punkt bekommt etwa gleich viele Nachbarn, also wird die weite Gruppe gestaucht und die dichte aufgebläht, bis beide gleich aussehen.',
			readDistances:
				'Sobald zwei Gruppen getrennt sind, ist es t-SNE fast egal, wie weit. Erst eine Perplexität nahe der Datengröße bringt etwas vom großen Abstand zurück.',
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
	/** The roll's best flat view and its colours, computed once. */
	const rollPca = pcaTransform(fitPca(swissRoll.X), swissRoll.X, 2);
	const [T_MIN, T_MAX] = [Math.min(...swissRoll.t), Math.max(...swissRoll.t)];
	const rollColors = swissRoll.t.map(
		(t) =>
			`color-mix(in oklab, var(--series-2) ${Math.round((100 * (t - T_MIN)) / (T_MAX - T_MIN))}%, var(--series-1))`
	);
	/** What t-SNE gets (X), what the left plot shows (view) and the colour of every point. */
	const data = $derived.by(() => {
		if (shape === 'roll')
			return {
				X: swissRoll.X as number[][],
				view: rollPca,
				colors: rollColors,
				group: [] as number[]
			};
		const d = tsneShapes[shape];
		return {
			X: d.X as number[][],
			view: d.X as number[][],
			colors: d.group.map(groupColor),
			group: d.group
		};
	});

	let map = $state.raw<[number, number][]>([]);
	let iter = $state(0);
	let exaggerated = $state(true);
	let done = $state(false);
	let running = $state(false);
	let run: TsneRunner | null = null;
	let frame = 0;
	const affCache: Record<string, Affinities> = {};

	/** The number that compares input and map for the current shape. */
	function measure(P: readonly (readonly number[])[], group: number[]): number {
		const members = (g: number) => group.flatMap((v, i) => (v === g ? [i] : []));
		const centre = (g: number) => {
			const idx = members(g);
			return [0, 1].map((d) => idx.reduce((s, i) => s + P[i][d], 0) / idx.length);
		};
		const spread = (g: number) => {
			const c = centre(g);
			const idx = members(g);
			return idx.reduce((s, i) => s + Math.hypot(P[i][0] - c[0], P[i][1] - c[1]), 0) / idx.length;
		};
		if (shape === 'roll') return neighboursKept(swissRoll.sheet, P, ROLL_K);
		if (shape === 'sizes') return spread(1) / spread(0);
		if (shape === 'distances') {
			const [a, b, c] = [0, 1, 2].map(centre);
			return Math.hypot(b[0] - c[0], b[1] - c[1]) / Math.hypot(a[0] - b[0], a[1] - b[1]);
		}
		let best = -1;
		for (let k = 2; k <= 8; k++) {
			const fit = fitKMeans(P as number[][], k, { seed: 0, nInit: 10 });
			best = Math.max(best, silhouette(P as number[][], fit.labels));
		}
		return best;
	}
	const inputValue = $derived(measure(data.view, data.group));
	let mapValue = $state(NaN);

	/** scikit-learn's default start: the PCA map, scaled so that PC1 has standard deviation 1e-4. */
	function startMap(X: number[][]): Float64Array {
		const pm = pcaTransform(fitPca(X), X, 2);
		const m = pm.reduce((s, r) => s + r[0], 0) / pm.length;
		const sd = Math.sqrt(pm.reduce((s, r) => s + (r[0] - m) ** 2, 0) / pm.length);
		return flatMap(pm.map(([a, b]) => [(a / sd) * 1e-4, (b / sd) * 1e-4]));
	}

	function prepare() {
		cancelAnimationFrame(frame);
		running = false;
		const X = data.X;
		run = new TsneRunner(
			(affCache[`${shape}${perplexity}`] ??= affinities(X, perplexity)),
			startMap(X)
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
			for (let k = 0; k < PER_FRAME && r.step(); k++);
			show();
			if (r.done) running = false;
			else frame = requestAnimationFrame(tick);
		};
		frame = requestAnimationFrame(tick);
	}

	onMount(() => {
		prepare();
		return () => cancelAnimationFrame(frame);
	});

	function setShape(s: Shape) {
		if (s === shape) return;
		shape = s;
		prepare();
		play();
	}
	function setPerplexity(p: number) {
		if (p === perplexity) return;
		perplexity = p;
		prepare();
		play();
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
		{ value: 'roll' as const, label: L.exRoll }
	]);
	const perplexityOptions = PERPLEXITIES.map((p) => ({ value: p, label: String(p) }));
	const scenario = $derived(
		{ sizes: L.scSizes, distances: L.scDistances, noise: L.scNoise, roll: L.scRoll }[shape]
	);
	const metric = $derived(
		{ sizes: L.mSizes, distances: L.mDistances, noise: L.mNoise, roll: L.mRoll }[shape]
	);
	const reading = $derived(
		{ sizes: L.readSizes, distances: L.readDistances, noise: L.readNoise, roll: L.readRoll }[shape]
	);
	const show2 = (v: number) =>
		!Number.isFinite(v)
			? L.afterRun
			: shape === 'noise'
				? fmt(lang, v, 2)
				: shape === 'roll'
					? `${fmt(lang, v * 100, 0)} %`
					: `${fmt(lang, v, 1)}×`;
	const status = $derived(
		done
			? fill(L.done, { i: iter })
			: iter === 0
				? L.ready
				: fill(L.running, { i: iter, phase: exaggerated ? L.early : '' })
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
		<div class="buttons">
			<Button variant="primary" onclick={play} disabled={running}>{L.run}</Button>
		</div>
	</div>
	<p class="phase" role="status">{status}</p>

	<div class="maps">
		{#each [{ title: shape === 'roll' ? L.inputTitleRoll : L.inputTitle, label: shape === 'roll' ? L.inputChartRoll : L.inputChart, P: data.view, dom: inDomain }, { title: L.mapTitle, label: shape === 'roll' ? L.mapChartRoll : L.mapChart, P: map, dom: mapDomain }] as view, v (v)}
			<figure bind:clientWidth={boxWidth}>
				<figcaption>{view.title}</figcaption>
				<Chart
					label={view.label}
					height={plotHeight}
					margin={{ top: 8, right: 8, bottom: 8, left: 8 }}
				>
					{#snippet children({ innerWidth, innerHeight })}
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
							<circle class="pt" cx={x(p[0])} cy={y(p[1])} r="3.5" style="--c: {data.colors[i]}" />
						{/each}
					{/snippet}
				</Chart>
			</figure>
		{/each}
	</div>

	<div class="readout">
		<p class="label">{metric}</p>
		<div class="vals tabular">
			<span>{shape === 'roll' ? L.inPca : L.inInput}: <strong>{show2(inputValue)}</strong></span>
			<span>{L.onMap}: <strong>{show2(mapValue)}</strong></span>
		</div>
		<p class="note">{reading}</p>
	</div>
</div>

<PythonPanel
	code={pythonHides({ shape, perplexity, data, t: swissRoll.t })}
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

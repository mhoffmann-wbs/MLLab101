<!--
	What a t-SNE map hides: three small 2-D inputs (group sizes, distances between groups, pure
	noise), each next to its t-SNE map, with a perplexity switch and one number that compares the
	input with the map.
-->
<script lang="ts">
	import { onMount } from 'svelte';
	import { scaleLinear } from 'd3';
	import { currentLang, fmt, t } from '#lib/i18n/index.ts';
	import { tsneShapes } from '#lib/data/clusters.ts';
	import { fitPca, pcaTransform } from '#lib/ml/pca.ts';
	import { fitKMeans, silhouette } from '#lib/ml/kmeans.ts';
	import { affinities, flatMap, TsneRunner, unflatMap, type Affinities } from '#lib/ml/tsne.ts';
	import Chart from '#lib/viz/Chart.svelte';
	import Button from '#lib/ui/Button.svelte';
	import SegmentedControl from '#lib/ui/SegmentedControl.svelte';
	import PythonPanel from '#lib/python/PythonPanel.svelte';
	import { pythonHides } from './python.ts';

	type Shape = 'sizes' | 'distances' | 'noise';
	const PERPLEXITIES = [5, 30, 100];
	const PER_FRAME = 10;
	const groupColor = (g: number) => ['var(--series-1)', 'var(--series-4)', 'var(--series-5)'][g];

	const text = {
		en: {
			exSizes: 'Group sizes',
			exDistances: 'Distances',
			exNoise: 'Pure noise',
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
	const data = $derived(tsneShapes[shape]);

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
	const inputValue = $derived(measure(data.X, data.group));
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
		const X = data.X as number[][];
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
	const inDomain = $derived(square(data.X));
	const mapDomain = $derived(square(map));

	const shapeOptions = $derived([
		{ value: 'sizes' as const, label: L.exSizes },
		{ value: 'distances' as const, label: L.exDistances },
		{ value: 'noise' as const, label: L.exNoise }
	]);
	const perplexityOptions = PERPLEXITIES.map((p) => ({ value: p, label: String(p) }));
	const scenario = $derived(
		shape === 'sizes' ? L.scSizes : shape === 'distances' ? L.scDistances : L.scNoise
	);
	const metric = $derived(
		shape === 'sizes' ? L.mSizes : shape === 'distances' ? L.mDistances : L.mNoise
	);
	const reading = $derived(
		shape === 'sizes' ? L.readSizes : shape === 'distances' ? L.readDistances : L.readNoise
	);
	const show2 = (v: number) =>
		Number.isFinite(v) ? (shape === 'noise' ? fmt(lang, v, 2) : `${fmt(lang, v, 1)}×`) : L.afterRun;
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
		{#each [{ title: L.inputTitle, label: L.inputChart, P: data.X, dom: inDomain }, { title: L.mapTitle, label: L.mapChart, P: map, dom: mapDomain }] as view, v (v)}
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
							<circle
								class="pt"
								cx={x(p[0])}
								cy={y(p[1])}
								r="3.5"
								style="--c: {groupColor(data.group[i])}"
							/>
						{/each}
					{/snippet}
				</Chart>
			</figure>
		{/each}
	</div>

	<div class="readout">
		<p class="label">{metric}</p>
		<div class="vals tabular">
			<span>{L.inInput}: <strong>{show2(inputValue)}</strong></span>
			<span>{L.onMap}: <strong>{show2(mapValue)}</strong></span>
		</div>
		<p class="note">{reading}</p>
	</div>
</div>

<PythonPanel code={pythonHides({ shape, perplexity, data })} label={L.pythonLabel} />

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

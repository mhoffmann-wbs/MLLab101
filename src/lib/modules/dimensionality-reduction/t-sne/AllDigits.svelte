<script lang="ts">
	import { onMount } from 'svelte';
	import { currentLang, fmt } from '#lib/i18n/index.ts';
	import { loadDigits } from '#lib/data/digits.ts';
	import { fitPca, pcaTransform } from '#lib/ml/pca.ts';
	import {
		affinities,
		flatMap,
		klDivergence,
		nearestNeighbourAgreement,
		randomStart,
		TsneRunner,
		unflatMap,
		type Affinities
	} from '#lib/ml/tsne.ts';
	import { createRng } from '#lib/ml/rng.ts';
	import LabelMap from '#lib/viz/LabelMap.svelte';
	import Button from '#lib/ui/Button.svelte';
	import { MAX_ITER, stepFrame } from './pace.ts';
	import SegmentedControl from '#lib/ui/SegmentedControl.svelte';
	import PythonPanel from '#lib/python/PythonPanel.svelte';
	import { pythonAll } from './python.ts';

	const PERPLEXITIES = [5, 30, 100];

	const text = {
		en: {
			loading: 'Loading the digits …',
			perplexity: 'Perplexity',
			run: 'Run t-SNE',
			pause: 'Pause',
			resume: 'Continue',
			paused: 'Paused at iteration {i} of {n}{phase} · KL {kl}',
			doneLimit: 'Stopped at the limit of {n} iterations: KL(P ‖ Q) = {kl}.',
			again: 'Run again from a random start',
			pcaTitle: 'PCA: the two directions of largest variance',
			tsneTitle: 't-SNE',
			pcaChart:
				'Map of the 600 digits on the first two principal components; every digit is a disc labelled with its digit.',
			tsneChart:
				'Map of the 600 digits found by t-SNE; every digit is a disc labelled with its digit.',
			pc1: 'PC1',
			pc2: 'PC2',
			dim1: 't-SNE 1',
			dim2: 't-SNE 2',
			ready: 'Iteration 0: {what}, shrunk to tiny coordinates. Press “Run t-SNE”.',
			fromPca: 'the PCA map',
			fromRandom: 'random positions',
			running: 'Iteration {i} of {n}{phase} · KL {kl}',
			early: ' (early exaggeration)',
			done: 'Converged: KL(P ‖ Q) = {kl} after {i} iterations.',
			agreeTitle: 'Nearest neighbour shows the same digit',
			pixels: 'in the 196 pixels',
			pcaMap: 'on the PCA map',
			tsneMap: 'on the t-SNE map',
			notYet: 'after the run',
			pythonLabel: 'Python code: PCA and t-SNE maps of all 600 digits'
		},
		de: {
			loading: 'Die Ziffern werden geladen …',
			perplexity: 'Perplexität',
			run: 't-SNE starten',
			pause: 'Pause',
			resume: 'Weiter',
			paused: 'Angehalten bei Iteration {i} von {n}{phase} · KL {kl}',
			doneLimit: 'Beim Limit von {n} Iterationen angehalten: KL(P ‖ Q) = {kl}.',
			again: 'Noch einmal, mit zufälligem Start',
			pcaTitle: 'PCA: die zwei Richtungen größter Varianz',
			tsneTitle: 't-SNE',
			pcaChart:
				'Karte der 600 Ziffern auf den ersten beiden Hauptkomponenten; jede Ziffer ist ein Kreis, beschriftet mit ihrer Ziffer.',
			tsneChart:
				'Karte der 600 Ziffern, die t-SNE gefunden hat; jede Ziffer ist ein Kreis, beschriftet mit ihrer Ziffer.',
			pc1: 'PC1',
			pc2: 'PC2',
			dim1: 't-SNE 1',
			dim2: 't-SNE 2',
			ready: 'Iteration 0: {what}, auf winzige Koordinaten geschrumpft. Drück „t-SNE starten“.',
			fromPca: 'die PCA-Karte',
			fromRandom: 'zufällige Positionen',
			running: 'Iteration {i} von {n}{phase} · KL {kl}',
			early: ' (Early Exaggeration)',
			done: 'Konvergiert: KL(P ‖ Q) = {kl} nach {i} Iterationen.',
			agreeTitle: 'Der nächste Nachbar zeigt dieselbe Ziffer',
			pixels: 'in den 196 Pixeln',
			pcaMap: 'auf der PCA-Karte',
			tsneMap: 'auf der t-SNE-Karte',
			notYet: 'nach dem Lauf',
			pythonLabel: 'Python-Code: PCA- und t-SNE-Karte aller 600 Ziffern'
		}
	};
	const lang = $derived(currentLang());
	const L = $derived(text[lang]);
	const fill = (s: string, vars: Record<string, string | number>) =>
		s.replace(/\{(\w+)\}/g, (_, key) => String(vars[key]));

	let X = $state.raw<number[][]>([]);
	let labels = $state.raw<number[]>([]);
	let pcaMap = $state.raw<number[][]>([]);
	let pixelAgree = $state(NaN);
	let pcaAgree = $state(NaN);
	let perplexity = $state(30);
	let source = $state<'pca' | 'random'>('pca');
	let seed = 1;

	let map = $state.raw<[number, number][]>([]);
	let iter = $state(0);
	let exaggerated = $state(true);
	let done = $state(false);
	let running = $state(false);
	let finalKl = $state(NaN);
	let kl = $state(NaN);
	let atLimit = $state(false);
	let tsneAgree = $state(NaN);
	let run: TsneRunner | null = null;
	let frame = 0;
	// A plain cache (not state) of the affinities per perplexity
	const affCache: Record<number, Affinities> = {};

	onMount(() => {
		let alive = true;
		loadDigits().then((digits) => {
			if (!alive) return;
			const rows = digits.map((d) => d.pixels);
			const pca = fitPca(rows);
			X = rows;
			labels = digits.map((d) => d.label);
			pcaMap = pcaTransform(pca, rows, 2);
			pixelAgree = nearestNeighbourAgreement(rows, labels);
			pcaAgree = nearestNeighbourAgreement(pcaMap, labels);
			// The affinities in a task of their own, after a paint: two short pauses instead of one long one.
			requestAnimationFrame(() =>
				setTimeout(() => {
					if (alive && !run) prepare();
				}, 0)
			);
		});
		return () => {
			alive = false;
			cancelAnimationFrame(frame);
		};
	});

	function startMap(): Float64Array {
		if (source === 'random') {
			const rng = createRng(seed++);
			return randomStart(X.length, () => rng.normal());
		}
		// scikit-learn's default start: the PCA map, scaled so that PC1 has standard deviation 1e-4
		const m = pcaMap.reduce((s, r) => s + r[0], 0) / pcaMap.length;
		const sd = Math.sqrt(pcaMap.reduce((s, r) => s + (r[0] - m) ** 2, 0) / pcaMap.length);
		return flatMap(pcaMap.map(([a, b]) => [(a / sd) * 1e-4, (b / sd) * 1e-4]));
	}

	/** A fresh run at iteration 0 for the current perplexity and start. */
	function prepare() {
		cancelAnimationFrame(frame);
		running = false;
		if (!X.length) return;
		run = new TsneRunner((affCache[perplexity] ??= affinities(X, perplexity)), startMap(), {
			maxIter: MAX_ITER
		});
		show();
		finalKl = NaN;
		tsneAgree = NaN;
	}

	function show() {
		if (!run) return;
		map = unflatMap(run.Y);
		iter = run.iter;
		exaggerated = run.exaggerated;
		done = run.done;
		atLimit = run.stopReason === 'max-iter';
		kl = klDivergence(run.aff, run.Y);
		if (run.done) {
			finalKl = klDivergence(run.aff, run.Y);
			tsneAgree = nearestNeighbourAgreement(map, labels);
		}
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
	function pause() {
		cancelAnimationFrame(frame);
		running = false;
	}

	function setPerplexity(p: number) {
		if (p === perplexity) return;
		perplexity = p;
		source = 'pca';
		prepare();
		play();
	}
	function again() {
		source = 'random';
		prepare();
		play();
	}

	const half = $derived.by(() => {
		let m = 0;
		for (const [a, b] of map) m = Math.max(m, Math.abs(a), Math.abs(b));
		return Math.max(m * 1.08, 1e-6);
	});
	const pcaDomain = $derived.by(() => {
		const xs = pcaMap.map((r) => r[0]);
		const ys = pcaMap.map((r) => r[1]);
		const pad = (lo: number, hi: number): [number, number] => [
			lo - 0.05 * (hi - lo),
			hi + 0.05 * (hi - lo)
		];
		return {
			x: pad(Math.min(...xs), Math.max(...xs)),
			y: pad(Math.min(...ys), Math.max(...ys))
		};
	});
	const status = $derived(
		done
			? fill(atLimit ? L.doneLimit : L.done, {
					kl: fmt(lang, finalKl, 3),
					i: fmt(lang, iter, 0),
					n: fmt(lang, MAX_ITER, 0)
				})
			: iter === 0
				? fill(L.ready, { what: source === 'pca' ? L.fromPca : L.fromRandom })
				: fill(running ? L.running : L.paused, {
						i: fmt(lang, iter, 0),
						n: fmt(lang, MAX_ITER, 0),
						phase: exaggerated ? L.early : '',
						kl: fmt(lang, kl, 3)
					})
	);
	const pct = (v: number) => (Number.isFinite(v) ? `${fmt(lang, v * 100, 1)} %` : L.notYet);
	const perplexityOptions = $derived(PERPLEXITIES.map((p) => ({ value: p, label: String(p) })));
</script>

<div class="panel sim">
	{#if !pcaMap.length}
		<p class="note">{L.loading}</p>
	{:else}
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
				{#if running}
					<Button variant="primary" onclick={pause}>{L.pause}</Button>
				{:else}
					<Button variant="primary" onclick={play}>
						{iter > 0 && !done ? L.resume : L.run}
					</Button>
				{/if}
				<Button onclick={again}>{L.again}</Button>
			</div>
		</div>
		<p class="phase" role="status">{status}</p>
		<div class="maps">
			<figure>
				<figcaption>{L.pcaTitle}</figcaption>
				<LabelMap
					codes={pcaMap}
					{labels}
					xDomain={pcaDomain.x}
					yDomain={pcaDomain.y}
					label={L.pcaChart}
					xLabel={L.pc1}
					yLabel={L.pc2}
				/>
			</figure>
			<figure>
				<figcaption>{L.tsneTitle}</figcaption>
				<LabelMap
					codes={map}
					{labels}
					xDomain={[-half, half]}
					yDomain={[-half, half]}
					label={L.tsneChart}
					xLabel={L.dim1}
					yLabel={L.dim2}
				/>
			</figure>
		</div>
		<div class="agree">
			<p class="note strong">{L.agreeTitle}</p>
			<dl class="tabular">
				<div>
					<dt>{L.pixels}</dt>
					<dd>{pct(pixelAgree)}</dd>
				</div>
				<div>
					<dt>{L.pcaMap}</dt>
					<dd>{pct(pcaAgree)}</dd>
				</div>
				<div>
					<dt>{L.tsneMap}</dt>
					<dd>{pct(tsneAgree)}</dd>
				</div>
			</dl>
		</div>
	{/if}
</div>

<PythonPanel code={pythonAll({ perplexity })} label={L.pythonLabel} />

<style>
	.sim {
		margin: 1.5rem 0;
		display: grid;
		gap: 1rem;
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
	}
	.buttons {
		display: flex;
		flex-wrap: wrap;
		gap: 0.4rem;
	}
	.phase {
		margin: 0;
		font-weight: 600;
		min-height: 1.5em;
	}
	.maps {
		display: grid;
		grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
		gap: 1rem 1.5rem;
	}
	figure {
		margin: 0;
		min-width: 0;
	}
	figcaption {
		font-size: 0.9rem;
		color: var(--ink-2);
		margin-bottom: 0.25rem;
	}
	.agree {
		background: var(--surface-2);
		border-radius: 8px;
		padding: 0.8rem 1rem;
	}
	dl {
		display: flex;
		flex-wrap: wrap;
		gap: 0.5rem 2rem;
		margin: 0.4rem 0 0;
	}
	dl div {
		display: grid;
	}
	dt {
		font-size: 0.85rem;
		color: var(--ink-2);
	}
	dd {
		margin: 0;
		font-size: 1.2rem;
		font-weight: 600;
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
</style>

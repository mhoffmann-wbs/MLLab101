<!--
	UMAP next to t-SNE on all 600 digits. Both start from the PCA map and run at the same time:
	t-SNE (perplexity 30, 1000 iterations) and UMAP (n_neighbors, min_dist, 500 epochs). Below:
	nearest-neighbour agreement and the computing time of each.
-->
<script lang="ts">
	import { onMount } from 'svelte';
	import { currentLang, fmt } from '#lib/i18n/index.ts';
	import { loadDigits } from '#lib/data/digits.ts';
	import { fitPca, pcaTransform } from '#lib/ml/pca.ts';
	import {
		affinities,
		flatMap,
		nearestNeighbourAgreement,
		TsneRunner,
		unflatMap
	} from '#lib/ml/tsne.ts';
	import { fuzzyGraph, pcaStart, UmapRunner, type UmapGraph } from '#lib/ml/umap.ts';
	import { createRng } from '#lib/ml/rng.ts';
	import LabelMap from '#lib/viz/LabelMap.svelte';
	import Button from '#lib/ui/Button.svelte';
	import SegmentedControl from '#lib/ui/SegmentedControl.svelte';
	import PythonPanel from '#lib/python/PythonPanel.svelte';
	import { pythonCompare } from './python.ts';

	const NEIGHBOURS = [5, 15, 50];
	const MIN_DISTS = [0, 0.1, 0.5];
	const TSNE_PER_FRAME = 8;
	const UMAP_PER_FRAME = 4;

	const text = {
		en: {
			loading: 'Loading the digits …',
			neighbours: 'n_neighbors',
			minDist: 'min_dist',
			run: 'Run both',
			tsneTitle: 't-SNE (perplexity 30)',
			umapTitle: 'UMAP (n_neighbors {k}, min_dist {d})',
			tsneChart:
				'Map of the 600 digits found by t-SNE; every digit is a disc labelled with its digit.',
			umapChart:
				'Map of the 600 digits found by UMAP; every digit is a disc labelled with its digit.',
			tsne1: 't-SNE 1',
			tsne2: 't-SNE 2',
			umap1: 'UMAP 1',
			umap2: 'UMAP 2',
			ready: 'Both maps start from the PCA map. Press “Run both”.',
			running: 't-SNE: iteration {i} of 1000 · UMAP: epoch {e} of 500',
			done: 'Done.',
			tableTitle: 'Nearest neighbour shows the same digit, and computing time',
			colMap: 'Map',
			colAgree: 'Same digit',
			colPrep: 'Neighbours / affinities',
			colRun: 'Optimisation',
			pixels: 'the 196 pixels',
			notYet: 'after the run',
			timeNote:
				'Times measured in your browser. Both use exact distances between all 600 digits; t-SNE then moves every pair in every iteration, UMAP only the edges of its neighbour graph plus a few random points.',
			pythonLabel: 'Python code: UMAP and t-SNE maps of all 600 digits'
		},
		de: {
			loading: 'Die Ziffern werden geladen …',
			neighbours: 'n_neighbors',
			minDist: 'min_dist',
			run: 'Beide starten',
			tsneTitle: 't-SNE (Perplexität 30)',
			umapTitle: 'UMAP (n_neighbors {k}, min_dist {d})',
			tsneChart:
				'Karte der 600 Ziffern, die t-SNE gefunden hat; jede Ziffer ist ein Kreis, beschriftet mit ihrer Ziffer.',
			umapChart:
				'Karte der 600 Ziffern, die UMAP gefunden hat; jede Ziffer ist ein Kreis, beschriftet mit ihrer Ziffer.',
			tsne1: 't-SNE 1',
			tsne2: 't-SNE 2',
			umap1: 'UMAP 1',
			umap2: 'UMAP 2',
			ready: 'Beide Karten starten von der PCA-Karte. Drück „Beide starten“.',
			running: 't-SNE: Iteration {i} von 1000 · UMAP: Epoche {e} von 500',
			done: 'Fertig.',
			tableTitle: 'Der nächste Nachbar zeigt dieselbe Ziffer, und die Rechenzeit',
			colMap: 'Karte',
			colAgree: 'Gleiche Ziffer',
			colPrep: 'Nachbarn / Affinitäten',
			colRun: 'Optimierung',
			pixels: 'die 196 Pixel',
			notYet: 'nach dem Lauf',
			timeNote:
				'Zeiten in deinem Browser gemessen. Beide nutzen exakte Abstände zwischen allen 600 Ziffern; t-SNE bewegt danach in jeder Iteration jedes Paar, UMAP nur die Kanten seines Nachbarschaftsgraphen und ein paar zufällige Punkte.',
			pythonLabel: 'Python-Code: UMAP- und t-SNE-Karte aller 600 Ziffern'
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
	let nNeighbors = $state(15);
	let minDist = $state(0.1);

	let tsneMap = $state.raw<[number, number][]>([]);
	let umapMap = $state.raw<[number, number][]>([]);
	let tsneIter = $state(0);
	let umapEpoch = $state(0);
	let running = $state(false);
	let tsneAgree = $state(NaN);
	let umapAgree = $state(NaN);
	let tsnePrep = $state(NaN);
	let tsneRunMs = $state(NaN);
	let umapPrep = $state(NaN);
	let umapRunMs = $state(NaN);
	let tsne: TsneRunner | null = null;
	let umap: UmapRunner | null = null;
	let frame = 0;
	// Plain caches (not state): t-SNE affinities and the UMAP graph per n_neighbors, with build times
	let tsneAff: { aff: ReturnType<typeof affinities>; ms: number } | null = null;
	const graphs: Record<number, { graph: UmapGraph; ms: number }> = {};

	onMount(() => {
		let alive = true;
		loadDigits().then((digits) => {
			if (!alive) return;
			const rows = digits.map((d) => d.pixels);
			X = rows;
			labels = digits.map((d) => d.label);
			pcaMap = pcaTransform(fitPca(rows), rows, 2);
			pixelAgree = nearestNeighbourAgreement(rows, labels);
			tsneMap = startTsne();
			umapMap = unflatMap(pcaStart(pcaMap, createRng(0)));
		});
		return () => {
			alive = false;
			cancelAnimationFrame(frame);
		};
	});

	/** sklearn's t-SNE start: the PCA map scaled so that PC1 has standard deviation 1e-4. */
	function startTsne(): [number, number][] {
		const m = pcaMap.reduce((s, r) => s + r[0], 0) / pcaMap.length;
		const sd = Math.sqrt(pcaMap.reduce((s, r) => s + (r[0] - m) ** 2, 0) / pcaMap.length);
		return pcaMap.map(([a, b]) => [(a / sd) * 1e-4, (b / sd) * 1e-4]);
	}

	function timed<T>(f: () => T): { value: T; ms: number } {
		const t0 = performance.now();
		const value = f();
		return { value, ms: performance.now() - t0 };
	}

	function prepareUmap() {
		const g = (graphs[nNeighbors] ??= (() => {
			const r = timed(() => fuzzyGraph(X, nNeighbors));
			return { graph: r.value, ms: r.ms };
		})());
		umap = new UmapRunner(g.graph, pcaStart(pcaMap, createRng(0)), { minDist, seed: 0 });
		umapPrep = g.ms;
		umapRunMs = 0;
		umapAgree = NaN;
		umapEpoch = 0;
		umapMap = unflatMap(umap.Y);
	}
	function prepareTsne() {
		tsneAff ??= (() => {
			const r = timed(() => affinities(X, 30));
			return { aff: r.value, ms: r.ms };
		})();
		tsne = new TsneRunner(tsneAff.aff, flatMap(startTsne()));
		tsnePrep = tsneAff.ms;
		tsneRunMs = 0;
		tsneAgree = NaN;
		tsneIter = 0;
		tsneMap = unflatMap(tsne.Y);
	}

	function show() {
		if (tsne) {
			tsneMap = unflatMap(tsne.Y);
			tsneIter = tsne.iter;
			if (tsne.done && !Number.isFinite(tsneAgree))
				tsneAgree = nearestNeighbourAgreement(tsneMap, labels);
		}
		if (umap) {
			umapMap = unflatMap(umap.Y);
			umapEpoch = umap.epoch;
			if (umap.done && !Number.isFinite(umapAgree))
				umapAgree = nearestNeighbourAgreement(umapMap, labels);
		}
	}

	/** Run what is not finished yet; `fresh` restarts both. */
	function play(fresh = true) {
		cancelAnimationFrame(frame);
		if (fresh || !tsne) prepareTsne();
		prepareUmap();
		const t = tsne!;
		const u = umap!;
		running = true;
		const advance = (tsneSteps: number, umapSteps: number) => {
			if (!t.done)
				tsneRunMs += timed(() => {
					for (let k = 0; k < tsneSteps && t.step(); k++);
				}).ms;
			if (!u.done) umapRunMs += timed(() => u.step(umapSteps)).ms;
		};
		if (matchMedia('(prefers-reduced-motion: reduce)').matches) {
			advance(Infinity, u.nEpochs);
			running = false;
			show();
			return;
		}
		const tick = () => {
			advance(TSNE_PER_FRAME, UMAP_PER_FRAME);
			show();
			if (t.done && u.done) running = false;
			else frame = requestAnimationFrame(tick);
		};
		frame = requestAnimationFrame(tick);
	}

	/** A new UMAP setting reruns UMAP only (t-SNE keeps its map). */
	function setNeighbours(k: number) {
		if (k === nNeighbors) return;
		nNeighbors = k;
		play(false);
	}
	function setMinDist(d: number) {
		if (d === minDist) return;
		minDist = d;
		play(false);
	}

	/** A square domain around a map, with a margin. */
	function square(map: [number, number][]): { x: [number, number]; y: [number, number] } {
		if (!map.length) return { x: [-1, 1], y: [-1, 1] };
		const xs = map.map((p) => p[0]);
		const ys = map.map((p) => p[1]);
		const cx = (Math.min(...xs) + Math.max(...xs)) / 2;
		const cy = (Math.min(...ys) + Math.max(...ys)) / 2;
		const h =
			Math.max(Math.max(...xs) - Math.min(...xs), Math.max(...ys) - Math.min(...ys), 1e-6) * 0.54;
		return { x: [cx - h, cx + h], y: [cy - h, cy + h] };
	}
	const tsneDomain = $derived(square(tsneMap));
	const umapDomain = $derived(square(umapMap));

	const status = $derived(
		running
			? fill(L.running, { i: tsneIter, e: umapEpoch })
			: tsneIter === 0 && umapEpoch === 0
				? L.ready
				: L.done
	);
	const pct = (v: number) => (Number.isFinite(v) ? `${fmt(lang, v * 100, 1)} %` : L.notYet);
	const ms = (v: number) => (Number.isFinite(v) ? `${fmt(lang, v, 0)} ms` : '–');
	const neighbourOptions = $derived(NEIGHBOURS.map((k) => ({ value: k, label: String(k) })));
	const minDistOptions = $derived(MIN_DISTS.map((d) => ({ value: d, label: fmt(lang, d, 1) })));
</script>

<div class="panel sim">
	{#if !pcaMap.length}
		<p class="note">{L.loading}</p>
	{:else}
		<div class="controls">
			<div class="field">
				<span class="label">{L.neighbours}</span>
				<SegmentedControl
					label={L.neighbours}
					options={neighbourOptions}
					bind:value={() => nNeighbors, setNeighbours}
				/>
			</div>
			<div class="field">
				<span class="label">{L.minDist}</span>
				<SegmentedControl
					label={L.minDist}
					options={minDistOptions}
					bind:value={() => minDist, setMinDist}
				/>
			</div>
			<Button variant="primary" onclick={() => play(true)} disabled={running}>{L.run}</Button>
		</div>
		<p class="phase" role="status">{status}</p>
		<div class="maps">
			<figure>
				<figcaption>{L.tsneTitle}</figcaption>
				<LabelMap
					codes={tsneMap}
					{labels}
					xDomain={tsneDomain.x}
					yDomain={tsneDomain.y}
					label={L.tsneChart}
					xLabel={L.tsne1}
					yLabel={L.tsne2}
				/>
			</figure>
			<figure>
				<figcaption>{fill(L.umapTitle, { k: nNeighbors, d: fmt(lang, minDist, 1) })}</figcaption>
				<LabelMap
					codes={umapMap}
					{labels}
					xDomain={umapDomain.x}
					yDomain={umapDomain.y}
					label={L.umapChart}
					xLabel={L.umap1}
					yLabel={L.umap2}
				/>
			</figure>
		</div>
		<div class="agree">
			<p class="note strong">{L.tableTitle}</p>
			<table class="tabular">
				<thead>
					<tr>
						<th scope="col">{L.colMap}</th>
						<th scope="col">{L.colAgree}</th>
						<th scope="col">{L.colPrep}</th>
						<th scope="col">{L.colRun}</th>
					</tr>
				</thead>
				<tbody>
					<tr>
						<th scope="row">{L.pixels}</th>
						<td>{pct(pixelAgree)}</td>
						<td></td>
						<td></td>
					</tr>
					<tr>
						<th scope="row">t-SNE</th>
						<td>{pct(tsneAgree)}</td>
						<td>{ms(tsnePrep)}</td>
						<td>{ms(tsneRunMs)}</td>
					</tr>
					<tr>
						<th scope="row">UMAP</th>
						<td>{pct(umapAgree)}</td>
						<td>{ms(umapPrep)}</td>
						<td>{ms(umapRunMs)}</td>
					</tr>
				</tbody>
			</table>
			<p class="note">{L.timeNote}</p>
		</div>
	{/if}
</div>

<PythonPanel code={pythonCompare({ nNeighbors, minDist })} label={L.pythonLabel} />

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
		display: grid;
		gap: 0.4rem;
	}
	table {
		border-collapse: collapse;
		font-size: 0.9rem;
		width: 100%;
	}
	th,
	td {
		text-align: right;
		padding: 0.2rem 0.5rem;
		border-bottom: 1px solid var(--border);
	}
	th:first-child {
		text-align: left;
	}
	thead th {
		color: var(--ink-2);
		font-weight: 600;
	}
	tbody th {
		font-weight: normal;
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

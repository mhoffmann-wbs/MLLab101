<script lang="ts">
	import { onMount } from 'svelte';
	import { goto } from '$app/navigation';
	import { currentLang, fmt } from '#lib/i18n/index.ts';
	import { BLOB_MAX, BLOB_SPREADS, makeShape, NOISE_MAX, type ShapeId } from '#lib/data/shapes.ts';
	import { createRng } from '#lib/ml/rng.ts';
	import Slider from '#lib/ui/Slider.svelte';
	import Button from '#lib/ui/Button.svelte';
	import SegmentedControl from '#lib/ui/SegmentedControl.svelte';
	import PythonPanel from '#lib/python/PythonPanel.svelte';
	import ClusterPlot from './ClusterPlot.svelte';
	import CompareGrid from './CompareGrid.svelte';
	import ShapePicker from './ShapePicker.svelte';
	import KMeansView from './views/KMeansView.svelte';
	import DbscanView from './views/DbscanView.svelte';
	import HierarchicalView from './views/HierarchicalView.svelte';
	import GmmView from './views/GmmView.svelte';
	import MeanShiftView from './views/MeanShiftView.svelte';
	import SpectralView from './views/SpectralView.svelte';
	import BirchView from './views/BirchView.svelte';
	import {
		decodeState,
		defaultState,
		encodeState,
		K_MAX,
		LINKAGES,
		MODEL_IDS,
		MODEL_NAMES,
		PRESETS,
		type FitMode,
		type ModelId,
		type Settings,
		type View
	} from './playground.ts';
	import { fill } from './viewText.ts';
	import { python } from './python.ts';

	const text = {
		en: {
			data: 'Data',
			shapes: {
				blobs: 'Blobs',
				smiley: 'Smiley',
				moons: 'Two moons',
				rings: 'Rings',
				circles: 'Packed circles',
				bars: 'Density bars',
				stretched: 'Stretched',
				uniform: 'Uniform',
				custom: 'Draw your own'
			},
			blobCount: 'Number of blobs',
			blobSpread: 'Spread of each blob',
			noise: 'Added noise (random points)',
			noiseUnit: '+{v} %',
			drawHint:
				'Click into the square to spray a few points. Build groups, lines or whatever you like.',
			drawCount: '{n} points',
			clear: 'Clear',
			drawChart: 'Your drawing: click to add points.',
			needPoints: 'Draw at least {n} points to cluster them.',
			model: 'Model',
			compare: 'Compare all',
			settings: 'Settings',
			k: 'Number of clusters k',
			eps: 'DBSCAN radius ε',
			minSamples: 'DBSCAN min. samples',
			bandwidth: 'Mean shift bandwidth',
			linkage: 'Linkage',
			nNeighbors: 'Spectral: neighbours per point',
			threshold: 'BIRCH threshold T (largest summary radius)',
			resetSettings: 'Settings for this shape',
			compareHint:
				'Every model runs on the same points with the settings above. Click a result to try that model yourself.',
			back: '← All models',
			linkNames: { single: 'single', complete: 'complete', average: 'average', ward: 'Ward' }
		},
		de: {
			data: 'Daten',
			shapes: {
				blobs: 'Wolken',
				smiley: 'Smiley',
				moons: 'Zwei Monde',
				rings: 'Ringe',
				circles: 'Gepackte Kreise',
				bars: 'Dichte-Balken',
				stretched: 'Gestreckt',
				uniform: 'Gleichverteilt',
				custom: 'Selbst zeichnen'
			},
			blobCount: 'Anzahl Wolken',
			blobSpread: 'Streuung jeder Wolke',
			noise: 'Rauschen (Zufallspunkte)',
			noiseUnit: '+{v} %',
			drawHint:
				'Klick in das Quadrat, um ein paar Punkte zu sprühen. Bau Gruppen, Linien oder was du willst.',
			drawCount: '{n} Punkte',
			clear: 'Löschen',
			drawChart: 'Deine Zeichnung: Klick, um Punkte hinzuzufügen.',
			needPoints: 'Zeichne mindestens {n} Punkte, um sie zu clustern.',
			model: 'Modell',
			compare: 'Alle vergleichen',
			settings: 'Einstellungen',
			k: 'Anzahl Cluster k',
			eps: 'DBSCAN-Radius ε',
			minSamples: 'DBSCAN Mindestanzahl',
			bandwidth: 'Mean-Shift-Bandbreite',
			linkage: 'Linkage',
			nNeighbors: 'Spektral: Nachbarn pro Punkt',
			threshold: 'BIRCH-Schwelle T (größter Radius einer Zusammenfassung)',
			resetSettings: 'Einstellungen für diese Form',
			compareHint:
				'Jedes Modell läuft auf denselben Punkten mit den Einstellungen oben. Klick auf ein Ergebnis, um dieses Modell selbst auszuprobieren.',
			back: '← Alle Modelle',
			linkNames: { single: 'Single', complete: 'Complete', average: 'Average', ward: 'Ward' }
		}
	};
	const lang = $derived(currentLang());
	const L = $derived(text[lang]);

	const MIN_POINTS = 6;
	const init = defaultState();
	let shape = $state<ShapeId>(init.shape);
	let blobCount = $state(init.blobCount);
	let blobSpread = $state(init.blobSpread);
	let noise = $state(init.noise);
	let view = $state<View>(init.view);
	/** You / Algorithm, kept across data changes and models. */
	let mode = $state<FitMode>(init.mode);
	/** GMM start radius of your components, kept across data changes. */
	let gmmRadius = $state(0.8);
	let settings = $state<Settings>(init.settings);
	let custom = $state<number[][]>([]);
	let hydrated = false;

	const data = $derived(
		makeShape(shape, { blobCount, blobSpread, noise, custom: shape === 'custom' ? custom : [] })
	);
	const enough = $derived(data.X.length >= MIN_POINTS);

	/** Which settings matter for the current view. */
	const USES: Record<View, (keyof Settings)[]> = {
		compare: ['k', 'eps', 'minSamples', 'bandwidth', 'linkage', 'nNeighbors', 'threshold'],
		kmeans: ['k'],
		dbscan: ['eps', 'minSamples'],
		hierarchical: ['linkage', 'k'],
		gmm: ['k'],
		meanshift: ['bandwidth'],
		spectral: ['nNeighbors', 'k'],
		birch: ['threshold', 'k']
	};
	const uses = $derived(new Set(USES[view]));

	function presetFor(id: ShapeId): Settings {
		return { ...PRESETS[id], ...(id === 'blobs' ? { k: blobCount } : {}) };
	}
	function setShape(next: ShapeId) {
		if (next === shape) return;
		shape = next;
		settings = presetFor(next);
	}
	function setBlobCount(n: number) {
		blobCount = n;
		settings = { ...settings, k: n };
	}
	function setSetting<K extends keyof Settings>(key: K, value: Settings[K]) {
		settings = { ...settings, [key]: value };
	}

	// Drawing: each click sprays a few points around the cursor
	let sprayCount = 0;
	function spray(x: number, y: number) {
		const rng = createRng(4242 + sprayCount++);
		const pts = Array.from({ length: 4 }, () => [
			Number(Math.min(9.9, Math.max(0.1, rng.normal(x, 0.18))).toFixed(2)),
			Number(Math.min(9.9, Math.max(0.1, rng.normal(y, 0.18))).toFixed(2))
		]);
		custom = [...custom, ...pts];
	}

	const viewOptions = $derived([
		{ value: 'compare' as View, label: L.compare },
		...MODEL_IDS.map((m) => ({ value: m as View, label: MODEL_NAMES[m][lang] }))
	]);
	const linkageOptions = $derived(LINKAGES.map((l) => ({ value: l, label: L.linkNames[l] })));

	function openModel(m: ModelId) {
		view = m;
		document
			.getElementById('playground-view')
			?.scrollIntoView({ block: 'start', behavior: 'smooth' });
	}

	// The URL hash keeps shape, view and settings, so a link reproduces the picture
	onMount(() => {
		const apply = () => {
			if (!location.hash) return;
			const s = decodeState(location.hash);
			shape = s.shape;
			blobCount = s.blobCount;
			blobSpread = s.blobSpread;
			noise = s.noise;
			view = s.view;
			mode = s.mode;
			settings = s.settings;
		};
		apply();
		hydrated = true;
		const onHash = () => {
			if (location.hash.slice(1) !== currentHash) apply();
		};
		addEventListener('hashchange', onHash);
		return () => removeEventListener('hashchange', onHash);
	});
	let currentHash = '';
	$effect(() => {
		const h = encodeState({ shape, blobCount, blobSpread, noise, view, mode, settings });
		if (!hydrated) return;
		currentHash = h;
		if (location.hash.slice(1) !== h)
			goto(`#${h}`, {
				state: {},
				shallow: true,
				replace: true,
				reset: false
			});
	});

	const fmt1 = (v: number) => fmt(lang, v, 1);
	const fmt2 = (v: number) => fmt(lang, v, 2);
</script>

<div class="panel sim">
	<section class="block" aria-labelledby="pg-data">
		<h3 id="pg-data" class="label">{L.data}</h3>
		<ShapePicker bind:value={() => shape, setShape} names={L.shapes} label={L.data} />
		<div class="row">
			{#if shape === 'blobs'}
				<Slider
					label={L.blobCount}
					bind:value={() => blobCount, setBlobCount}
					min={1}
					max={BLOB_MAX}
					step={1}
				/>
				<Slider
					label={L.blobSpread}
					bind:value={blobSpread}
					min={1}
					max={BLOB_SPREADS.length}
					step={1}
					format={(v) => fmt(lang, BLOB_SPREADS[v - 1], 2)}
				/>
			{/if}
			<Slider
				label={L.noise}
				bind:value={noise}
				min={0}
				max={NOISE_MAX}
				step={5}
				format={(v) => fill(L.noiseUnit, { v })}
			/>
		</div>
		{#if shape === 'custom'}
			<div class="draw">
				<div class="pad">
					<ClusterPlot X={data.X} label={L.drawChart} maxHeight={260} onpick={spray} />
				</div>
				<div class="drawside">
					<p class="note">{L.drawHint}</p>
					<p class="note strong">{fill(L.drawCount, { n: custom.length })}</p>
					<Button onclick={() => (custom = [])} disabled={!custom.length}>{L.clear}</Button>
				</div>
			</div>
		{/if}
	</section>

	<section class="block" id="playground-view" aria-labelledby="pg-model">
		<h3 id="pg-model" class="label">{L.model}</h3>
		<SegmentedControl label={L.model} options={viewOptions} bind:value={view} />

		<div class="settings">
			{#if uses.has('k')}
				<Slider
					label={L.k}
					bind:value={() => settings.k, (v) => setSetting('k', v)}
					min={1}
					max={K_MAX}
					step={1}
				/>
			{/if}
			{#if uses.has('eps')}
				<Slider
					label={L.eps}
					bind:value={() => settings.eps, (v) => setSetting('eps', v)}
					min={0.1}
					max={2}
					step={0.05}
					format={fmt2}
				/>
			{/if}
			{#if uses.has('minSamples')}
				<Slider
					label={L.minSamples}
					bind:value={() => settings.minSamples, (v) => setSetting('minSamples', v)}
					min={2}
					max={20}
					step={1}
				/>
			{/if}
			{#if uses.has('bandwidth')}
				<Slider
					label={L.bandwidth}
					bind:value={() => settings.bandwidth, (v) => setSetting('bandwidth', v)}
					min={0.3}
					max={4}
					step={0.1}
					format={fmt1}
				/>
			{/if}
			{#if uses.has('nNeighbors')}
				<Slider
					label={L.nNeighbors}
					bind:value={() => settings.nNeighbors, (v) => setSetting('nNeighbors', v)}
					min={3}
					max={30}
					step={1}
				/>
			{/if}
			{#if uses.has('threshold')}
				<Slider
					label={L.threshold}
					bind:value={() => settings.threshold, (v) => setSetting('threshold', v)}
					min={0.1}
					max={2}
					step={0.05}
					format={fmt2}
				/>
			{/if}
			{#if uses.has('linkage')}
				<div class="field">
					<span class="small">{L.linkage}</span>
					<SegmentedControl
						label={L.linkage}
						options={linkageOptions}
						bind:value={() => settings.linkage, (v) => setSetting('linkage', v)}
					/>
				</div>
			{/if}
			<div class="field">
				<Button onclick={() => (settings = presetFor(shape))}>{L.resetSettings}</Button>
			</div>
		</div>

		{#if !enough}
			<p class="note strong">{fill(L.needPoints, { n: MIN_POINTS })}</p>
		{:else if view === 'compare'}
			<p class="note">{L.compareHint}</p>
			<CompareGrid X={data.X} truth={data.truth} {settings} {lang} onopen={openModel} />
		{:else}
			<div><Button onclick={() => (view = 'compare')}>{L.back}</Button></div>
			{#key data.X}
				{#if view === 'kmeans'}
					<KMeansView bind:mode X={data.X} truth={data.truth} {settings} {lang} />
				{:else if view === 'dbscan'}
					<DbscanView bind:mode X={data.X} truth={data.truth} {settings} {lang} />
				{:else if view === 'hierarchical'}
					<HierarchicalView bind:mode X={data.X} truth={data.truth} {settings} {lang} />
				{:else if view === 'gmm'}
					<GmmView
						bind:mode
						bind:radius={gmmRadius}
						X={data.X}
						truth={data.truth}
						{settings}
						{lang}
					/>
				{:else if view === 'meanshift'}
					<MeanShiftView bind:mode X={data.X} truth={data.truth} {settings} {lang} />
				{:else if view === 'spectral'}
					<SpectralView bind:mode X={data.X} truth={data.truth} {settings} {lang} />
				{:else if view === 'birch'}
					<BirchView bind:mode X={data.X} truth={data.truth} {settings} {lang} />
				{/if}
			{/key}
		{/if}
	</section>
</div>

{#if enough}
	<PythonPanel code={python({ view, X: data.X, truth: data.truth, settings })} />
{/if}

<style>
	.sim {
		margin: 1.5rem 0;
		display: grid;
		gap: 1.5rem;
	}
	.block {
		display: grid;
		gap: 0.75rem;
		min-width: 0;
	}
	h3.label {
		margin: 0;
		font-size: 0.8rem;
		text-transform: uppercase;
		letter-spacing: 0.06em;
		color: var(--ink-2);
	}
	.row,
	.settings {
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
	.small {
		font-size: 0.9rem;
		color: var(--ink-2);
	}
	.draw {
		display: grid;
		grid-template-columns: minmax(0, 260px) minmax(0, 1fr);
		gap: 1rem;
		align-items: start;
	}
	.drawside {
		display: grid;
		gap: 0.5rem;
		justify-items: start;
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
	@media (max-width: 560px) {
		.draw {
			grid-template-columns: minmax(0, 1fr);
		}
	}
</style>

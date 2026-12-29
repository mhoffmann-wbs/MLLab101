<script lang="ts">
	import { onMount, untrack } from 'svelte';
	import { scaleLinear } from 'd3';
	import { currentLang, fmt, t } from '#lib/i18n/index.ts';
	import { loadDigits, DIGIT_SIDE, type Digit } from '#lib/data/digits.ts';
	import {
		bestScale,
		directedWeights,
		findAB,
		fuzzyGraph,
		mapStart,
		randomUmapStart,
		umapPath,
		UmapRunner,
		weightMatrix,
		type UmapGraph
	} from '#lib/ml/umap.ts';
	import { flatMap } from '#lib/ml/tsne.ts';
	import { createRng } from '#lib/ml/rng.ts';
	import Chart from '#lib/viz/Chart.svelte';
	import AxisX from '#lib/viz/AxisX.svelte';
	import AxisY from '#lib/viz/AxisY.svelte';
	import Line from '#lib/viz/Line.svelte';
	import Legend from '#lib/viz/Legend.svelte';
	import DraggablePoints, { type Point } from '#lib/viz/DraggablePoints.svelte';
	import Slider from '#lib/ui/Slider.svelte';
	import Button from '#lib/ui/Button.svelte';
	import SegmentedControl from '#lib/ui/SegmentedControl.svelte';
	import Scoreboard from '#lib/ui/Scoreboard.svelte';
	import PlayControls from '#lib/ui/PlayControls.svelte';
	import { Stepper } from '#lib/ui/stepper.svelte.ts';
	import PythonPanel from '#lib/python/PythonPanel.svelte';
	import { python } from './python.ts';
	import { handDigits, MIN_DISTS, NEIGHBOURS, round2, SPAN, startLayout } from './setup.ts';

	const EVERY = 5;
	const EPOCHS = 500;
	const RUNS = 5;
	const THUMB = 24;
	const CLASS_COLOR: Record<number, string> = {
		1: 'var(--series-1)',
		4: 'var(--series-4)',
		8: 'var(--series-7)'
	};

	const text = {
		en: {
			loading: 'Loading the digits …',
			neighbours: 'n_neighbors (itself included)',
			minDist: 'min_dist',
			hint: 'Drag the digits. Thicker lines are stronger edges. Click a digit to see how its edges were made.',
			hintModel: 'Click a digit to see its edges.',
			chart:
				'Map of 24 handwritten digits (ones, fours and eights), each drawn as a small image at its position, with lines for the edges of the neighbour graph.',
			digit: 'Digit {d} (image {n} of 24) at {x}, {y}',
			legMine: 'edges of the selected digit',
			legOther: 'other edges (thicker = stronger)',
			selected: 'Selected: image {n}, a {d}',
			rho: 'ρ = {r}: distance to its nearest neighbour, in pixel units',
			sigma: 'σ = {s}: chosen so that the {k} weights add up to log₂ {n} = {t}',
			chose: 'Its {k} nearest neighbours: weight w(j | i)',
			union: 'after joining both directions',
			degree: '{e} edges in all: {o} more from digits that have it among their neighbours.',
			metric: 'Cross-entropy',
			bestLabel: 'UMAP, best of 5 runs',
			sizeNote: 'Every map is scored at its best size: yours at {s} × the size you see.',
			fromYours: 'Start from your map',
			random: 'Random start',
			startYours:
				'Start: your map, stretched to 0–10 on both axes. Press play or step through the epochs.',
			startRandom: 'Start: random points in 0–10. Press play or step through the epochs.',
			epoch:
				'Epoch {e} of {n}: every edge pulls its ends together, each pull comes with 5 pushes from random digits. Step size {a}.',
			done: 'Done after {n} epochs.',
			yoursNote: 'Your map: cross-entropy {c}.',
			ceChart: 'Line chart of the cross-entropy of the map over the epochs so far.',
			ceAxis: 'epoch',
			ceLabel: 'Cross-entropy over the epochs',
			pythonLabel: 'Python code: your map and UMAP on 24 digits'
		},
		de: {
			loading: 'Die Ziffern werden geladen …',
			neighbours: 'n_neighbors (sie selbst mitgezählt)',
			minDist: 'min_dist',
			hint: 'Zieh die Ziffern. Dickere Linien sind stärkere Kanten. Klick eine Ziffer an, um zu sehen, wie ihre Kanten entstanden sind.',
			hintModel: 'Klick eine Ziffer an, um ihre Kanten zu sehen.',
			chart:
				'Karte mit 24 handgeschriebenen Ziffern (Einsen, Vieren und Achten), jede als kleines Bild an ihrer Position, mit Linien für die Kanten des Nachbarschaftsgraphen.',
			digit: 'Ziffer {d} (Bild {n} von 24) bei {x}, {y}',
			legMine: 'Kanten der gewählten Ziffer',
			legOther: 'andere Kanten (dicker = stärker)',
			selected: 'Gewählt: Bild {n}, eine {d}',
			rho: 'ρ = {r}: Abstand zum nächsten Nachbarn, in Pixel-Einheiten',
			sigma: 'σ = {s}: so gewählt, dass die {k} Gewichte zusammen log₂ {n} = {t} ergeben',
			chose: 'Ihre {k} nächsten Nachbarn: Gewicht w(j | i)',
			union: 'nach dem Verbinden beider Richtungen',
			degree: '{e} Kanten insgesamt: {o} mehr von Ziffern, die sie unter ihren Nachbarn haben.',
			metric: 'Kreuzentropie',
			bestLabel: 'UMAP, bester von 5 Läufen',
			sizeNote:
				'Jede Karte wird in ihrer besten Größe bewertet: deine beim {s}-Fachen der Größe, die du siehst.',
			fromYours: 'Von deiner Karte starten',
			random: 'Zufälliger Start',
			startYours:
				'Start: deine Karte, auf beiden Achsen auf 0–10 gestreckt. Drück Play oder geh die Epochen einzeln durch.',
			startRandom:
				'Start: zufällige Punkte in 0–10. Drück Play oder geh die Epochen einzeln durch.',
			epoch:
				'Epoche {e} von {n}: Jede Kante zieht ihre Enden zusammen, zu jedem Zug kommen 5 Stöße von zufälligen Ziffern. Schrittweite {a}.',
			done: 'Fertig nach {n} Epochen.',
			yoursNote: 'Deine Karte: Kreuzentropie {c}.',
			ceChart: 'Liniendiagramm der Kreuzentropie der Karte über die bisherigen Epochen.',
			ceAxis: 'Epoche',
			ceLabel: 'Kreuzentropie über die Epochen',
			pythonLabel: 'Python-Code: deine Karte und UMAP auf 24 Ziffern'
		}
	};
	const lang = $derived(currentLang());
	const L = $derived(text[lang]);
	const fill = (s: string, vars: Record<string, string | number>) =>
		s.replace(/\{(\w+)\}/g, (_, key) => String(vars[key]));

	let digits = $state.raw<Digit[]>([]);
	onMount(async () => {
		digits = handDigits(await loadDigits());
	});
	const n = $derived(digits.length);
	const ids = $derived(Array.from({ length: n }, (_, i) => i));
	/** Non-zero pixels of every digit, for drawing: column, row, darkness 0–1. */
	const inks = $derived(
		digits.map((d) =>
			d.pixels.flatMap((v, k) =>
				v > 0 ? [{ c: k % DIGIT_SIDE, r: Math.floor(k / DIGIT_SIDE), o: v / 16 }] : []
			)
		)
	);

	let mode = $state<'manual' | 'model'>('manual');
	let nNeighbors = $state(NEIGHBOURS.start);
	let minDist = $state(0.1);
	let selected = $state(0);
	let layout = $state.raw<[number, number][]>(startLayout(24));

	// Plain caches (not state): filled on demand inside the derived values below
	const graphCache: Record<number, { graph: UmapGraph; W: Float64Array }> = {};
	const g = $derived.by(() => {
		if (!n) return null;
		return (graphCache[nNeighbors] ??= (() => {
			const graph = fuzzyGraph(
				digits.map((d) => d.pixels),
				nNeighbors
			);
			return { graph, W: weightMatrix(graph) };
		})());
	});
	const ab = $derived(findAB(minDist));
	/** Every edge once (i < j), with its weight. */
	const edges = $derived.by(() => {
		if (!g) return [];
		const out: { i: number; j: number; w: number }[] = [];
		for (let i = 0; i < n; i++)
			for (let j = i + 1; j < n; j++) {
				const w = g.W[i * n + j];
				if (w > 0) out.push({ i, j, w });
			}
		return out;
	});

	const yourY = $derived(flatMap(layout));
	const yourScore = $derived(g ? bestScale(g.W, yourY, ab.a, ab.b) : null);

	/** The algorithm's reference: the lowest cross-entropy of 5 runs from random starts. */
	const bestCache: Record<string, number> = {};
	const bestCe = $derived.by(() => {
		if (!g) return null;
		const { graph, W } = g;
		const { a, b } = ab;
		return (bestCache[`${nNeighbors}/${minDist}`] ??= Math.min(
			...Array.from({ length: RUNS }, (_, k) => {
				const run = new UmapRunner(graph, randomUmapStart(n, createRng(k + 1)), {
					minDist,
					seed: k + 1
				});
				run.step(run.nEpochs);
				return bestScale(W, run.Y, a, b).ce;
			})
		));
	});

	// Algorithm mode: a run from your map or from a random start
	let source = $state<'yours' | 'random'>('yours');
	let start = $state.raw<Float64Array | null>(null);
	let seed = 100;
	let runSeed = $state(0);
	const stepper = new Stepper({ interval: 60 });
	const path = $derived(
		g && start ? umapPath(g.graph, start, { minDist, seed: runSeed }, EVERY) : []
	);
	const ceCurve = $derived(g ? path.map((f) => bestScale(g.W, f.Y, ab.a, ab.b).ce) : []);
	/** Set by the start buttons: the new run plays as soon as it is computed. */
	let autoplay = false;
	$effect(() => {
		const len = path.length;
		untrack(() => {
			stepper.load(len, { play: autoplay });
			autoplay = false;
		});
	});
	$effect(() => {
		if (mode === 'model' && !start) useYours(false);
	});
	$effect(() => () => stepper.pause());
	const index = $derived(Math.min(stepper.index, Math.max(0, path.length - 1)));
	const step = $derived(mode === 'model' && path.length ? path[index] : null);

	function useYours(play = true) {
		source = 'yours';
		autoplay = play;
		runSeed = 0;
		start = mapStart(yourY);
	}
	function useRandom() {
		source = 'random';
		autoplay = true;
		runSeed = seed;
		start = randomUmapStart(n, createRng(seed++));
	}
	// Changing your map (or a setting) makes the next run start from the new map
	$effect(() => {
		void yourY;
		void nNeighbors;
		void minDist;
		if (mode === 'manual') start = null;
	});

	const shownY = $derived(step ? step.Y : yourY);
	/** The square shown: 0–10 for your map, the current step's extent for the algorithm. */
	const view = $derived.by(() => {
		if (!step) return { x0: -0.5, y0: -0.5, side: SPAN + 1 };
		let x0 = Infinity;
		let x1 = -Infinity;
		let y0 = Infinity;
		let y1 = -Infinity;
		for (let i = 0; i < n; i++) {
			x0 = Math.min(x0, step.Y[2 * i]);
			x1 = Math.max(x1, step.Y[2 * i]);
			y0 = Math.min(y0, step.Y[2 * i + 1]);
			y1 = Math.max(y1, step.Y[2 * i + 1]);
		}
		const side = Math.max(x1 - x0, y1 - y0, 1) * 1.15;
		return { x0: (x0 + x1 - side) / 2, y0: (y0 + y1 - side) / 2, side };
	});
	/** UMAP packs its groups tightly, so the algorithm's maps get smaller thumbnails. */
	const thumbPx = $derived(step ? 18 : THUMB);

	// The selected digit: how its edges were made
	const sel = $derived(Math.min(selected, Math.max(0, n - 1)));
	const chosen = $derived(g ? directedWeights(g.graph, sel) : []);
	const chosenSum = $derived(chosen.reduce((s, e) => s + e.w, 0));
	/** The selected digit is drawn last, on top of its neighbours. */
	const drawOrder = $derived([...ids.filter((i) => i !== sel), sel]);
	const myEdges = $derived(edges.filter((e) => e.i === sel || e.j === sel));

	const finished = $derived(step !== null && index >= path.length - 1);
	const phaseText = $derived.by(() => {
		if (!step) return '';
		if (finished) return fill(L.done, { n: EPOCHS });
		if (step.epoch === 0) return source === 'yours' ? L.startYours : L.startRandom;
		return fill(L.epoch, {
			e: step.epoch,
			n: EPOCHS,
			a: fmt(lang, 1 - (step.epoch - 1) / EPOCHS, 2)
		});
	});
	const ceSoFar = $derived(path.slice(0, index + 1).map((f, k) => ({ x: f.epoch, y: ceCurve[k] })));
	const ceMax = $derived(Math.max(...ceCurve, 1));

	function setHandles(next: Point[]) {
		if (mode !== 'manual') return;
		layout = next.map((p) => [round2(p.x), round2(p.y)]);
	}
	const handles = $derived(
		Array.from({ length: n }, (_, i) => ({ x: shownY[2 * i], y: shownY[2 * i + 1] }))
	);

	function reset() {
		stepper.pause();
		layout = startLayout(24);
		nNeighbors = NEIGHBOURS.start;
		minDist = 0.1;
		selected = 0;
		start = null;
	}

	let boxWidth = $state(0);
	const MARGIN = { top: 12, right: 14, bottom: 40, left: 44 };
	const side = $derived(Math.max(0, Math.min(boxWidth - MARGIN.left - MARGIN.right, 460)));

	const modeOptions = $derived([
		{ value: 'manual' as const, label: t(lang, 'fit.manual') },
		{ value: 'model' as const, label: t(lang, 'fit.model') }
	]);
	const minDistOptions = $derived(
		MIN_DISTS.map((v) => ({ value: v, label: v.toLocaleString(lang) }))
	);
	const legendItems = $derived([
		{ label: L.legMine, color: 'var(--series-1)' },
		{ label: L.legOther, color: 'var(--muted)' }
	]);
	const tick = (v: number) => v.toLocaleString(lang, { maximumSignificantDigits: 3 });
	const fmtCe = (v: number) => fmt(lang, v, 1);
	const algo = $derived(mode === 'model' && step !== null);
</script>

{#snippet thumb(i: number, px: number)}
	<svg
		class="thumb"
		viewBox="0 0 {DIGIT_SIDE} {DIGIT_SIDE}"
		width={px}
		height={px}
		shape-rendering="crispEdges"
		style="--c: {CLASS_COLOR[digits[i].label]}"
		aria-hidden="true"
	>
		<rect class="bg" width={DIGIT_SIDE} height={DIGIT_SIDE} />
		{#each inks[i] as p, k (k)}
			<rect class="ink" x={p.c} y={p.r} width="1" height="1" fill-opacity={p.o} />
		{/each}
		<rect class="frame" x="0.4" y="0.4" width={DIGIT_SIDE - 0.8} height={DIGIT_SIDE - 0.8} />
	</svg>
{/snippet}

<div class="panel sim">
	{#if !n || !g}
		<p class="note">{L.loading}</p>
	{:else}
		<div class="controls">
			<div class="field">
				<span class="label">{t(lang, 'fit.mode')}</span>
				<SegmentedControl label={t(lang, 'fit.mode')} options={modeOptions} bind:value={mode} />
			</div>
			<Slider
				label={L.neighbours}
				bind:value={nNeighbors}
				min={NEIGHBOURS.min}
				max={NEIGHBOURS.max}
				step={1}
				format={(v) => String(v)}
			/>
			<div class="field">
				<span class="label">{L.minDist}</span>
				<SegmentedControl label={L.minDist} options={minDistOptions} bind:value={minDist} />
			</div>
		</div>

		{#if mode === 'model'}
			<div class="buttons">
				<Button onclick={() => useYours()}>{L.fromYours}</Button>
				<Button onclick={useRandom}>{L.random}</Button>
			</div>
			<PlayControls {stepper} />
			<p class="phase" role="status">{phaseText}</p>
		{/if}
		<div class="buttons">
			<Button onclick={reset}>{t(lang, 'controls.reset')}</Button>
		</div>

		<div class="main">
			<div class="plot" bind:clientWidth={boxWidth}>
				<div class="square" style:width="{side + MARGIN.left + MARGIN.right}px">
					<Chart label={L.chart} height={side + MARGIN.top + MARGIN.bottom} margin={MARGIN}>
						{#snippet children({ innerWidth, innerHeight })}
							{@const x = scaleLinear()
								.domain([view.x0, view.x0 + view.side])
								.range([0, innerWidth])}
							{@const y = scaleLinear()
								.domain([view.y0, view.y0 + view.side])
								.range([innerHeight, 0])}
							{@const px = (i: number) => x(shownY[2 * i])}
							{@const py = (i: number) => y(shownY[2 * i + 1])}
							<AxisY scale={y} {innerWidth} ticks={5} grid format={tick} />
							<AxisX scale={x} {innerHeight} ticks={5} format={tick} />
							{#each edges as e (e.i * 100 + e.j)}
								{#if e.i !== sel && e.j !== sel}
									<line
										class="edge"
										x1={px(e.i)}
										y1={py(e.i)}
										x2={px(e.j)}
										y2={py(e.j)}
										stroke-width={0.6 + 3 * e.w}
									/>
								{/if}
							{/each}
							{#each myEdges as e (e.i * 100 + e.j)}
								<line
									class="edge mine"
									x1={px(e.i)}
									y1={py(e.i)}
									x2={px(e.j)}
									y2={py(e.j)}
									stroke-width={1 + 4 * e.w}
								/>
							{/each}
							{#each drawOrder as i (i)}
								<g
									class="digit"
									class:sel={i === sel}
									transform="translate({px(i) - thumbPx / 2},{py(i) - thumbPx / 2})"
								>
									{@render thumb(i, thumbPx)}
								</g>
							{/each}
							<DraggablePoints
								bind:points={() => handles, setHandles}
								xScale={x}
								yScale={y}
								{innerWidth}
								{innerHeight}
								radius={thumbPx / 2 + 2}
								color="transparent"
								onactivate={(i) => (selected = i)}
								describe={(p) => {
									const i = handles.indexOf(p);
									return fill(L.digit, {
										d: digits[i]?.label ?? '',
										n: i + 1,
										x: tick(p.x),
										y: tick(p.y)
									});
								}}
							/>
						{/snippet}
					</Chart>
				</div>
				<p class="hint">{mode === 'manual' ? L.hint : L.hintModel}</p>
				<Legend items={legendItems} />
			</div>

			<div class="readout">
				<Scoreboard
					metric={L.metric}
					yoursLabel={algo ? t(lang, 'fit.current') : undefined}
					yoursColor={algo ? 'var(--series-2)' : undefined}
					yours={algo ? ceCurve[index] : yourScore!.ce}
					best={bestCe}
					bestLabel={L.bestLabel}
					matchedText={algo ? '' : undefined}
					format={fmtCe}
				/>
				{#if algo}
					<p class="note">{fill(L.yoursNote, { c: fmtCe(yourScore!.ce) })}</p>
					<Chart
						label={L.ceChart}
						height={150}
						margin={{ top: 10, right: 12, bottom: 32, left: 46 }}
					>
						{#snippet children({ innerWidth, innerHeight })}
							{@const sx = scaleLinear().domain([0, EPOCHS]).range([0, innerWidth])}
							{@const sy = scaleLinear().domain([0, ceMax]).nice().range([innerHeight, 0])}
							<AxisY scale={sy} {innerWidth} ticks={3} grid format={(v) => fmt(lang, v, 0)} />
							<AxisX scale={sx} {innerHeight} ticks={4} label={L.ceAxis} format={tick} />
							<Line points={ceSoFar} xScale={sx} yScale={sy} color="var(--series-2)" />
						{/snippet}
					</Chart>
					<p class="note">{L.ceLabel}</p>
				{:else}
					<p class="note">{fill(L.sizeNote, { s: fmt(lang, yourScore!.scale, 2) })}</p>
				{/if}
				<div class="selected">
					<div class="big">{@render thumb(sel, 48)}</div>
					<p class="note strong">
						{fill(L.selected, { n: sel + 1, d: digits[sel].label })}
					</p>
				</div>
				<p class="note">{fill(L.rho, { r: fmt(lang, g.graph.rho[sel], 1) })}</p>
				<p class="note">
					{fill(L.sigma, {
						s: fmt(lang, g.graph.sigma[sel], 1),
						k: chosen.length,
						n: nNeighbors,
						t: fmt(lang, chosenSum, 2)
					})}
				</p>
				<div class="nb">
					<p class="note">{fill(L.chose, { k: chosen.length })}</p>
					<ul>
						{#each chosen as e (e.j)}
							<li>
								<button
									type="button"
									onclick={() => (selected = e.j)}
									aria-label={fill(L.selected, { n: e.j + 1, d: digits[e.j].label })}
								>
									{@render thumb(e.j, 30)}
								</button>
								<span class="bar"><span style:width="{e.w * 100}%"></span></span>
								<span class="tabular">{fmt(lang, e.w, 2)}</span>
								<span class="tabular union" title={L.union}
									>↔ {fmt(lang, g.W[sel * n + e.j], 2)}</span
								>
							</li>
						{/each}
					</ul>
					<p class="note">↔ {L.union}</p>
				</div>
				<p class="note">
					{fill(L.degree, { e: myEdges.length, o: myEdges.length - chosen.length })}
				</p>
			</div>
		</div>
	{/if}
</div>

<PythonPanel
	code={python({
		nNeighbors,
		minDist,
		map: layout,
		start: mode === 'model' && source === 'random' ? 'random' : 'yours'
	})}
	label={L.pythonLabel}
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
	.phase {
		margin: 0;
		font-weight: 600;
		min-height: 1.5em;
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
	.square {
		max-width: 100%;
	}
	/* The hit circles of the digits only show a ring on hover and focus, so they do not cut the frames */
	.square :global(circle[role='button']) {
		stroke: transparent;
	}
	.square :global(circle[role='button']:is(:hover, :focus-visible, .dragging)) {
		stroke: var(--ink);
	}
	.hint {
		margin: 0.25rem 0 0.5rem;
		font-size: 0.85rem;
		color: var(--ink-2);
	}
	.edge {
		stroke: var(--muted);
		stroke-opacity: 0.5;
		stroke-linecap: round;
		pointer-events: none;
	}
	.edge.mine {
		stroke: var(--series-1);
		stroke-opacity: 0.85;
	}
	.digit {
		pointer-events: none;
	}
	.thumb {
		display: block;
		overflow: visible;
	}
	.thumb .bg {
		fill: var(--surface);
	}
	.thumb .frame {
		fill: none;
		stroke: var(--c);
		stroke-width: 0.8;
	}
	.digit.sel .thumb .frame {
		stroke: var(--ink);
		stroke-width: 1.4;
	}
	.thumb .ink {
		fill: var(--ink);
	}
	.readout {
		background: var(--surface-2);
		border-radius: 8px;
		padding: 0.8rem 1rem;
		display: grid;
		gap: 0.5rem;
		min-width: 0;
	}
	.selected {
		display: flex;
		align-items: center;
		gap: 0.75rem;
	}
	.nb ul {
		list-style: none;
		margin: 0.3rem 0;
		padding: 0;
		display: grid;
		gap: 0.3rem;
	}
	.nb li {
		display: grid;
		grid-template-columns: auto minmax(40px, 1fr) auto auto;
		align-items: center;
		gap: 0.5rem;
		font-size: 0.8rem;
		color: var(--ink-2);
	}
	.nb button {
		padding: 0;
		border: 0;
		background: none;
		cursor: pointer;
		display: block;
	}
	.bar {
		height: 8px;
		background: var(--surface);
		border-radius: 4px;
		overflow: hidden;
	}
	.bar span {
		display: block;
		height: 100%;
		background: var(--series-1);
	}
	.union {
		min-width: 3.2em;
		text-align: right;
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
	@media (max-width: 720px) {
		.main {
			grid-template-columns: minmax(0, 1fr);
		}
	}
</style>

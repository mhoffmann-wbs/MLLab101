<script lang="ts">
	import { scaleLinear } from 'd3';
	import { currentLang, fmt, t } from '#lib/i18n/index.ts';
	import { tidalTrain, tidalVal, TIDAL_BOUNDS, tideLine } from '#lib/data/deep.ts';
	import { deepAccuracy, predictDeep, weightPenalty, type DeepTrainer } from '#lib/ml/deep.ts';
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
	import PythonPanel from '#lib/python/PythonPanel.svelte';
	import {
		allRuns,
		createRun,
		DEFAULTS,
		DROPOUTS,
		EPOCHS,
		HIDDEN,
		LOSS_TOP,
		runKey,
		valLabels,
		valSplit,
		WEIGHT_DECAYS
	} from './setup.ts';
	import type { GridMessage, GridResult } from './grid.worker.ts';
	import { python } from './python.ts';

	const text = {
		en: {
			wd: 'Weight decay λ',
			dp: 'Dropout rate p',
			train: 'Train',
			pause: 'Pause',
			resume: 'Continue',
			scenario:
				'The same 60 spots as before, now always trained for the full 300 epochs, with no early stopping.',
			hintYou:
				'Choose a weight decay and a dropout rate, then press Train. Your score is the validation loss after epoch 300.',
			hintAlgo:
				'The grid search trains all 20 pairs for 300 epochs each, in the background, and picks the pair with the lowest final validation loss. Press a cell to look at its run.',
			changed: 'Changing λ or p starts a new run.',
			lossChart:
				'Line chart of the training loss (dashed) and the validation loss (solid) against the epoch, for the run you are looking at.',
			regionChart:
				'Map of the tidal flat: the network’s prediction as background colour, the dashed true high-water line and the spots.',
			xLoss: 'Epoch',
			yLoss: 'Log loss',
			xMap: 'Along the shore (100 m)',
			yMap: 'Inland (100 m)',
			legTrain: 'training loss',
			legVal: 'validation loss',
			legLowest: 'lowest validation loss',
			legShown: 'epoch shown',
			legDry: 'dry',
			legFlooded: 'flooded',
			legLine: 'true high-water line',
			caret: '▲ marks a curve that continues above the chart.',
			showTrain: 'Training spots',
			showVal: 'Validation spots',
			spots: 'Spots shown',
			scrub: 'Epoch shown',
			epoch: 'Epoch {e} of {n}',
			readout: 'Training loss {a}, validation loss {b}, validation accuracy {c} %.',
			weights: 'Weight size: Σ W² = {w} (the sum of all squared kernel weights).',
			maskTitle: 'Who is switched off',
			maskLayer: 'Hidden layer {l}',
			maskOff: 'Dropout is off (p = 0): every unit takes part in every step.',
			maskStart: 'Epoch 0 is the untrained start: nothing has been switched off yet.',
			maskOn:
				'Last update of epoch {e}, first spot of the batch: {k} of {n} units switched off (hollow).',
			maskLabel: 'Hidden layer {l}: {k} of {n} units switched off',
			scoreMetric: 'Validation loss at epoch 300',
			yoursLabel: 'You (λ {w}, p {p})',
			bestLabel: 'Grid search (λ {w}, p {p})',
			bestNote:
				'The grid search’s best pair is λ = {w}, p = {p}, with a final validation loss of {v}.',
			gridRunning: 'The grid search is still running: {n} of {m} runs done.',
			gridTitle: 'Grid search: final validation loss of all 20 pairs',
			gridHint:
				'Rows are the weight decay, columns the dropout rate. Large number: validation loss after epoch 300, small: training loss. The stronger the colour, the lower the loss.',
			gridLabel: 'Validation loss of all weight decay and dropout pairs',
			cell: 'Weight decay {w}, dropout {p}: validation loss {v}',
			cellPending: 'Weight decay {w}, dropout {p}: not finished yet',
			best: 'best',
			train2: 'train {a}',
			pending: '…',
			showing: 'Showing the run with λ = {w}, p = {p}.',
			wRows: 'λ ↓',
			pCols: 'p →',
			error: 'The background worker could not run, so there is no grid search in this browser.'
		},
		de: {
			wd: 'Weight Decay λ',
			dp: 'Dropout-Rate p',
			train: 'Trainieren',
			pause: 'Pause',
			resume: 'Weiter',
			scenario:
				'Dieselben 60 Stellen wie zuvor, jetzt aber immer volle 300 Epochen trainiert, ohne frühes Stoppen.',
			hintYou:
				'Wähle Weight Decay und Dropout-Rate und drück dann Trainieren. Deine Punktzahl ist der Validierungsverlust nach Epoche 300.',
			hintAlgo:
				'Die Rastersuche trainiert alle 20 Paare je 300 Epochen im Hintergrund und wählt das Paar mit dem niedrigsten Validierungsverlust am Ende. Drück auf eine Zelle, um ihren Lauf anzusehen.',
			changed: 'Wenn du λ oder p änderst, beginnt ein neuer Lauf.',
			lossChart:
				'Liniendiagramm von Trainingsverlust (gestrichelt) und Validierungsverlust (durchgezogen) gegen die Epoche für den Lauf, den du dir ansiehst.',
			regionChart:
				'Karte des Wattenmeers: die Vorhersage des Netzes als Hintergrundfarbe, die gestrichelte wahre Hochwasserlinie und die Stellen.',
			xLoss: 'Epoche',
			yLoss: 'Log-Loss',
			xMap: 'Entlang der Küste (100 m)',
			yMap: 'Landeinwärts (100 m)',
			legTrain: 'Trainingsverlust',
			legVal: 'Validierungsverlust',
			legLowest: 'niedrigster Validierungsverlust',
			legShown: 'gezeigte Epoche',
			legDry: 'trocken',
			legFlooded: 'überflutet',
			legLine: 'wahre Hochwasserlinie',
			caret: '▲ markiert eine Kurve, die oberhalb des Diagramms weitergeht.',
			showTrain: 'Trainingsstellen',
			showVal: 'Validierungsstellen',
			spots: 'Gezeigte Stellen',
			scrub: 'Gezeigte Epoche',
			epoch: 'Epoche {e} von {n}',
			readout: 'Trainingsverlust {a}, Validierungsverlust {b}, Validierungsgenauigkeit {c} %.',
			weights: 'Gewichtsgröße: Σ W² = {w} (die Summe aller quadrierten Kernel-Gewichte).',
			maskTitle: 'Wer ist abgeschaltet',
			maskLayer: 'Versteckte Schicht {l}',
			maskOff: 'Dropout ist aus (p = 0): Jede Einheit macht bei jedem Schritt mit.',
			maskStart: 'Epoche 0 ist der untrainierte Start: Noch nichts wurde abgeschaltet.',
			maskOn:
				'Letztes Update der Epoche {e}, erste Stelle des Batches: {k} von {n} Einheiten abgeschaltet (hohl).',
			maskLabel: 'Versteckte Schicht {l}: {k} von {n} Einheiten abgeschaltet',
			scoreMetric: 'Validierungsverlust bei Epoche 300',
			yoursLabel: 'Du (λ {w}, p {p})',
			bestLabel: 'Rastersuche (λ {w}, p {p})',
			bestNote:
				'Das beste Paar der Rastersuche ist λ = {w}, p = {p}, mit einem Validierungsverlust von {v} am Ende.',
			gridRunning: 'Die Rastersuche läuft noch: {n} von {m} Läufen fertig.',
			gridTitle: 'Rastersuche: Validierungsverlust aller 20 Paare am Ende',
			gridHint:
				'Die Zeilen sind der Weight Decay, die Spalten die Dropout-Rate. Große Zahl: Validierungsverlust nach Epoche 300, kleine: Trainingsverlust. Je kräftiger die Farbe, desto niedriger der Verlust.',
			gridLabel: 'Validierungsverlust aller Paare aus Weight Decay und Dropout',
			cell: 'Weight Decay {w}, Dropout {p}: Validierungsverlust {v}',
			cellPending: 'Weight Decay {w}, Dropout {p}: noch nicht fertig',
			best: 'beste',
			train2: 'Training {a}',
			pending: '…',
			showing: 'Gezeigt wird der Lauf mit λ = {w}, p = {p}.',
			wRows: 'λ ↓',
			pCols: 'p →',
			error:
				'Der Hintergrundprozess konnte nicht starten, deshalb gibt es in diesem Browser keine Rastersuche.'
		}
	};

	const lang = $derived(currentLang());
	const L = $derived(text[lang]);
	const fill = (s: string, vars: Record<string, string | number>) =>
		s.replace(/\{(\w+)\}/g, (_, k) => String(vars[k]));
	const f3 = (v: number) => fmt(lang, v, 3);
	const fNum = (v: number) =>
		v.toLocaleString(lang === 'de' ? 'de-DE' : 'en-US', { maximumFractionDigits: 3 });
	const reducedMotion = () => matchMedia('(prefers-reduced-motion: reduce)').matches;

	let mode = $state<'manual' | 'model'>('manual');
	let weightDecay = $state<number>(DEFAULTS.weightDecay);
	let dropout = $state<number>(DEFAULTS.dropout);
	let split = $state<'train' | 'val'>('val');

	// --- runs on this thread: advanced in place, so the cache is a plain Map and `tick` tells the
	// deriveds that it grew. `masks[e]` holds the dropout masks of the first spot of epoch e's last batch.
	interface Entry {
		t: DeepTrainer;
		masks: number[][][];
	}
	// eslint-disable-next-line svelte/prefer-svelte-reactivity -- deliberately not reactive, see `tick`
	const entries = new Map<string, Entry>();
	let tick = $state(0);
	function getEntry(w: number, p: number): Entry {
		const key = runKey(w, p);
		let e = entries.get(key);
		if (!e) entries.set(key, (e = { t: createRun(w, p), masks: [[]] }));
		return e;
	}
	function stepEntry(e: Entry) {
		e.t.step();
		e.masks.push(e.t.lastMasks.map((m) => m[0]));
	}

	// --- the grid search, in a Web Worker
	let results = $state.raw<(GridResult | null)[]>(allRuns.map(() => null));
	let gridCount = $state(0);
	let gridFailed = $state(false);
	let worker: Worker | null = null;
	function startGrid() {
		if (worker) return;
		try {
			worker = new Worker(new URL('./grid.worker.ts', import.meta.url), { type: 'module' });
		} catch {
			gridFailed = true;
			return;
		}
		worker.onmessage = (event: MessageEvent<GridMessage>) => {
			if (event.data.type !== 'run') return;
			const r = event.data.result;
			const i = allRuns.findIndex(
				(a) => a.weightDecay === r.weightDecay && a.dropout === r.dropout
			);
			results = results.map((old, k) => (k === i ? r : old));
			gridCount++;
		};
		worker.onerror = () => (gridFailed = true);
		worker.postMessage('start');
	}
	// The worker is created lazily: when Algorithm mode is first opened, or when you finish a run of
	// your own (the scoreboard needs the grid's best). A reader who only plays with You mode pays nothing.
	$effect(() => {
		if (mode === 'model' || yRev >= EPOCHS) startGrid();
	});
	$effect(() => () => {
		worker?.terminate();
		worker = null;
	});

	const gridDone = $derived(gridCount >= allRuns.length);
	const gridBest = $derived.by(() => {
		if (!gridDone) return null;
		let best: GridResult | null = null;
		for (const r of results) if (r && (!best || r.val[EPOCHS] < best.val[EPOCHS])) best = r;
		return best;
	});
	const resultOf = (w: number, p: number) =>
		results[allRuns.findIndex((a) => a.weightDecay === w && a.dropout === p)];

	// --- You mode: playback
	let yRev = $state(0);
	let playing = $state(false);
	let scrub = $state<number | null>(null);
	let algoPick = $state<{ w: number; p: number } | null>(null);

	/** The run drawn on the page: your own, or in Algorithm mode the picked cell (default: the best). */
	const sel = $derived(
		mode === 'manual'
			? { w: weightDecay, p: dropout }
			: (algoPick ??
					(gridBest
						? { w: gridBest.weightDecay, p: gridBest.dropout }
						: { w: weightDecay, p: dropout }))
	);
	const entry = $derived(getEntry(sel.w, sel.p));
	const known = $derived(mode === 'model' ? resultOf(sel.w, sel.p) : null);

	/** Epochs of the run that exist so far (on this thread). */
	const latest = $derived.by(() => {
		void tick;
		return mode === 'manual' ? yRev : entry.t.epoch;
	});
	const shown = $derived(Math.min(scrub ?? latest, latest));
	/** Curves: the worker's finished arrays in Algorithm mode, else the points revealed so far. */
	const trainLoss = $derived.by(() => {
		void tick;
		if (known) return known.train;
		return entry.t.points
			.slice(0, (mode === 'manual' ? yRev : entry.t.epoch) + 1)
			.map((p) => p.train);
	});
	const valLoss = $derived.by(() => {
		void tick;
		if (known) return known.val;
		return entry.t.points
			.slice(0, (mode === 'manual' ? yRev : entry.t.epoch) + 1)
			.map((p) => p.val);
	});
	const revealed = $derived(valLoss.length - 1);
	const complete = $derived(revealed >= EPOCHS);
	const lowest = $derived(complete ? valLoss.indexOf(Math.min(...valLoss)) : null);

	function advance() {
		const t0 = performance.now();
		let n = 0;
		while (yRev < EPOCHS && n < 4 && (n === 0 || performance.now() - t0 < 8)) {
			const e = getEntry(weightDecay, dropout);
			if (e.t.epoch < yRev + 1) stepEntry(e);
			yRev++;
			n++;
		}
		if (yRev >= EPOCHS) playing = false;
		tick++;
	}

	// One loop: reveal a few epochs per frame while playing; in Algorithm mode train the picked run.
	$effect(() => {
		void [mode, playing, sel.w, sel.p];
		let raf = 0;
		const frame = () => {
			const t0 = performance.now();
			let more = false;
			if (mode === 'manual') {
				if (playing) {
					advance();
					more = playing;
				}
			} else {
				const e = getEntry(sel.w, sel.p);
				let stepped = false;
				while (e.t.epoch < EPOCHS && performance.now() - t0 < 8) {
					stepEntry(e);
					stepped = true;
				}
				if (stepped) tick++;
				more = e.t.epoch < EPOCHS;
			}
			if (more) raf = requestAnimationFrame(frame);
		};
		raf = requestAnimationFrame(frame);
		return () => cancelAnimationFrame(raf);
	});

	function startOver() {
		playing = false;
		yRev = 0;
		scrub = null;
	}
	const setWd = (v: number) => {
		weightDecay = v;
		startOver();
	};
	const setDp = (v: number) => {
		dropout = v;
		startOver();
	};
	function setMode(next: 'manual' | 'model') {
		if (next === mode) return;
		playing = false;
		scrub = null;
		mode = next;
	}
	function pickCell(w: number, p: number) {
		algoPick = { w, p };
		scrub = null;
	}
	function trainYou() {
		scrub = null;
		if (reducedMotion()) {
			const e = getEntry(weightDecay, dropout);
			while (e.t.epoch < EPOCHS) stepEntry(e);
			yRev = EPOCHS;
			tick++;
			return;
		}
		playing = !playing;
	}
	function setScrub(v: number) {
		playing = false;
		scrub = v >= latest ? null : v;
	}

	// --- what the page shows at the shown epoch
	const point = $derived.by(() => {
		void tick;
		return entry.t.points[Math.min(shown, entry.t.points.length - 1)];
	});
	const net = $derived(point.net);
	const valX = valSplit.X;
	const accuracy = $derived(deepAccuracy(net, valX, valLabels));
	const weightSq = $derived(2 * weightPenalty(net, 1));
	const maskRows = $derived.by(() => {
		void tick;
		const m = entry.masks[Math.min(shown, entry.masks.length - 1)] ?? [];
		return [0, 1].map((l) => m[l] ?? new Array<number>(HIDDEN).fill(1));
	});
	const dropped = $derived(maskRows.map((r) => r.filter((v) => v === 0).length));
	const modeColor = $derived(mode === 'manual' ? 'var(--series-3)' : 'var(--series-2)');

	const cap = LOSS_TOP * 2;
	const series = (v: readonly number[]) => v.map((y, x) => ({ x, y: Math.min(y, cap) }));
	const firstAbove = (v: readonly number[]) => {
		const i = v.findIndex((y) => y > LOSS_TOP);
		return i < 0 ? null : i;
	};
	const anyCaret = $derived(firstAbove(valLoss) !== null || firstAbove(trainLoss) !== null);

	const yoursDone = $derived(yRev >= EPOCHS);
	const yoursVal = $derived.by(() => {
		void tick;
		return yoursDone ? getEntry(weightDecay, dropout).t.points[EPOCHS].val : 0;
	});

	let boxWidth = $state(0);
	const chartHeight = $derived(Math.round(Math.min(Math.max(boxWidth * 0.8, 260), 340)));
	const uid = $props.id();
	const clipId = `reg-${uid}`;

	const modeOptions = $derived([
		{ value: 'manual' as const, label: t(lang, 'fit.manual') },
		{ value: 'model' as const, label: t(lang, 'fit.model') }
	]);
	const wdOptions = $derived(WEIGHT_DECAYS.map((v) => ({ value: v as number, label: fNum(v) })));
	const dpOptions = $derived(DROPOUTS.map((v) => ({ value: v as number, label: fNum(v) })));
	const splitOptions = $derived([
		{ value: 'val' as const, label: L.showVal },
		{ value: 'train' as const, label: L.showTrain }
	]);
	const lossLegend = $derived([
		{ label: L.legTrain, color: modeColor, dashed: true },
		{ label: L.legVal, color: modeColor },
		...(lowest !== null
			? [{ label: L.legLowest, color: 'var(--ink-2)', kind: 'ring' as const }]
			: []),
		...(shown > 0 ? [{ label: L.legShown, color: 'var(--ink-2)', dashed: true }] : [])
	]);
	const mapLegend = $derived([
		{ label: L.legDry, color: 'var(--series-1)', kind: 'dot' as const },
		{ label: L.legFlooded, color: 'var(--series-2)', kind: 'swatch' as const },
		{ label: L.legLine, color: 'var(--ink-2)', dashed: true }
	]);
	const points = $derived(split === 'val' ? tidalVal : tidalTrain);
	const tideCurve = Array.from({ length: 61 }, (_, i) => {
		const x = TIDAL_BOUNDS[0][0] + (i / 60) * (TIDAL_BOUNDS[0][1] - TIDAL_BOUNDS[0][0]);
		return { x, y: tideLine(x) };
	});

	/** Heatmap shade: the lower the final validation loss, the stronger the colour. */
	const shade = (v: number) => {
		const s = Math.min(1, Math.max(0, (0.9 - v) / (0.9 - 0.43)));
		return `color-mix(in srgb, var(--series-2) ${Math.round(6 + 34 * s)}%, var(--surface))`;
	};
</script>

<div class="panel sim">
	<div class="top">
		<div class="field">
			<span class="label">{t(lang, 'fit.mode')}</span>
			<SegmentedControl
				label={t(lang, 'fit.mode')}
				options={modeOptions}
				bind:value={() => mode, setMode}
			/>
		</div>
		<p class="note scenario">{L.scenario}</p>
	</div>

	{#if mode === 'manual'}
		<div class="controls">
			<div class="field">
				<span class="label">{L.wd}</span>
				<SegmentedControl label={L.wd} options={wdOptions} bind:value={() => weightDecay, setWd} />
			</div>
			<div class="field">
				<span class="label">{L.dp}</span>
				<SegmentedControl label={L.dp} options={dpOptions} bind:value={() => dropout, setDp} />
			</div>
		</div>
		<div class="buttons">
			<Button variant="primary" onclick={trainYou} disabled={yRev >= EPOCHS}>
				{playing ? L.pause : yRev > 0 && yRev < EPOCHS ? L.resume : L.train}
			</Button>
			<Button onclick={startOver}>{t(lang, 'controls.reset')}</Button>
		</div>
		<p class="note">{L.changed}</p>
	{:else}
		<div class="gridbox">
			<h3>{L.gridTitle}</h3>
			<p class="note">{L.gridHint}</p>
			{#if gridFailed}
				<p class="note" role="alert">{L.error}</p>
			{/if}
			<div class="heat" role="group" aria-label={L.gridLabel}>
				<span class="corner" aria-hidden="true">{L.wRows} {L.pCols}</span>
				{#each DROPOUTS as p (p)}
					<span class="colhead tabular">p = {fNum(p)}</span>
				{/each}
				{#each WEIGHT_DECAYS as w (w)}
					<span class="rowhead tabular">λ = {fNum(w)}</span>
					{#each DROPOUTS as p (p)}
						{@const r = resultOf(w, p)}
						{@const isBest =
							gridBest !== null && gridBest.weightDecay === w && gridBest.dropout === p}
						<button
							type="button"
							class="cell tabular"
							class:best={isBest}
							aria-pressed={sel.w === w && sel.p === p}
							style:background={r ? shade(r.val[EPOCHS]) : undefined}
							onclick={() => pickCell(w, p)}
							aria-label={r
								? fill(L.cell, { w: fNum(w), p: fNum(p), v: f3(r.val[EPOCHS]) }) +
									(isBest ? ', ' + L.best : '')
								: fill(L.cellPending, { w: fNum(w), p: fNum(p) })}
						>
							{#if r}
								<span class="big">{f3(r.val[EPOCHS])}</span>
								<span class="small">{fill(L.train2, { a: f3(r.train[EPOCHS]) })}</span>
								{#if isBest}<span class="tag">{L.best}</span>{/if}
							{:else}
								<span class="big">{L.pending}</span>
							{/if}
						</button>
					{/each}
				{/each}
			</div>
			{#if !gridDone && !gridFailed}
				<p class="note tabular" role="status">
					{fill(L.gridRunning, { n: gridCount, m: allRuns.length })}
				</p>
			{/if}
		</div>
	{/if}

	<div class="main">
		<div class="plot" bind:clientWidth={boxWidth}>
			<Chart label={L.lossChart} height={chartHeight}>
				{#snippet children({ innerWidth, innerHeight })}
					{@const x = scaleLinear().domain([0, EPOCHS]).range([0, innerWidth])}
					{@const y = scaleLinear().domain([0, LOSS_TOP]).range([innerHeight, 0])}
					{@const caretVal = firstAbove(valLoss)}
					{@const caretTrain = firstAbove(trainLoss)}
					<AxisY
						scale={y}
						{innerWidth}
						label={L.yLoss}
						grid
						ticks={5}
						format={(v) => fmt(lang, v, 1)}
					/>
					<AxisX scale={x} {innerHeight} label={L.xLoss} ticks={6} />
					<clipPath id={clipId}><rect width={innerWidth} height={innerHeight} /></clipPath>
					<g clip-path="url(#{clipId})">
						<Line points={series(trainLoss)} xScale={x} yScale={y} color={modeColor} dashed />
						<Line points={series(valLoss)} xScale={x} yScale={y} color={modeColor} width={2.5} />
					</g>
					{#each [{ i: caretVal, d: false }, { i: caretTrain, d: true }] as c, k (k)}
						{#if c.i !== null}
							<path
								d="M{x(c.i)},1 l-5,8 h10 z"
								fill={modeColor}
								fill-opacity={c.d ? 0.55 : 1}
								stroke="var(--surface)"
								stroke-width="1"
							/>
						{/if}
					{/each}
					{#if shown > 0}
						<line class="mark" x1={x(shown)} x2={x(shown)} y1="0" y2={innerHeight} />
					{/if}
					{#if lowest !== null && valLoss[lowest] <= LOSS_TOP}
						<circle class="ring" cx={x(lowest)} cy={y(valLoss[lowest])} r="6" />
					{/if}
				{/snippet}
			</Chart>
			<Legend items={lossLegend} />
			{#if anyCaret}<p class="hint">{L.caret}</p>{/if}
		</div>

		<div class="plot">
			<Chart label={L.regionChart} height={chartHeight}>
				{#snippet children({ innerWidth, innerHeight })}
					{@const x = scaleLinear().domain(TIDAL_BOUNDS[0]).range([0, innerWidth])}
					{@const y = scaleLinear().domain(TIDAL_BOUNDS[1]).range([innerHeight, 0])}
					<DecisionRegion
						probabilities={(px, py) => {
							const p = predictDeep(net, [[px, py]])[0][0];
							return [1 - p, p];
						}}
						xScale={x}
						yScale={y}
						{innerWidth}
						{innerHeight}
						cells={40}
					/>
					<AxisY scale={y} {innerWidth} label={L.yMap} ticks={4} format={(v) => fmt(lang, v, 1)} />
					<AxisX scale={x} {innerHeight} label={L.xMap} ticks={6} format={(v) => fmt(lang, v, 1)} />
					<Line points={tideCurve} xScale={x} yScale={y} color="var(--ink-2)" dashed />
					{#each points as p, i (i)}
						{#if p.label === 0}
							<circle class="pt c0" cx={x(p.x1)} cy={y(p.x2)} r="3.5" />
						{:else}
							<rect class="pt c1" x={x(p.x1) - 3.5} y={y(p.x2) - 3.5} width="7" height="7" />
						{/if}
					{/each}
				{/snippet}
			</Chart>
			<div class="split">
				<SegmentedControl label={L.spots} options={splitOptions} bind:value={split} />
			</div>
			<Legend items={mapLegend} />
		</div>
	</div>

	{#if latest > 0}
		<Slider
			label={L.scrub}
			bind:value={() => shown, setScrub}
			min={0}
			max={latest}
			step={1}
			format={(v) => fill(L.epoch, { e: v, n: EPOCHS })}
		/>
	{/if}

	<div class="below">
		<div class="masks">
			<h3>{L.maskTitle}</h3>
			{#each maskRows as row, l (l)}
				<div class="maskrow">
					<span class="cap">{fill(L.maskLayer, { l: l + 1 })}</span>
					<svg
						viewBox="0 0 {HIDDEN * 12} 12"
						role="img"
						aria-label={fill(L.maskLabel, { l: l + 1, k: dropped[l], n: HIDDEN })}
					>
						{#each row as keep, i (i)}
							<circle
								class="unit"
								class:off={keep === 0}
								style:--c={modeColor}
								cx={i * 12 + 6}
								cy="6"
								r="4.2"
							/>
						{/each}
					</svg>
				</div>
			{/each}
			<p class="note">
				{#if sel.p === 0}
					{L.maskOff}
				{:else if shown === 0}
					{L.maskStart}
				{:else}
					{fill(L.maskOn, { e: shown, k: dropped[0] + dropped[1], n: 2 * HIDDEN })}
				{/if}
			</p>
		</div>

		<div class="readout">
			<div class="stats tabular">
				<strong>{fill(L.epoch, { e: shown, n: EPOCHS })}</strong>
				<span>
					{fill(L.readout, {
						a: f3(point.train),
						b: f3(point.val),
						c: fmt(lang, accuracy * 100, 1)
					})}
				</span>
				<span>{fill(L.weights, { w: fmt(lang, weightSq, 1) })}</span>
			</div>
			{#if mode === 'model'}
				<p class="note">{fill(L.showing, { w: fNum(sel.w), p: fNum(sel.p) })}</p>
			{/if}
			{#if mode === 'manual' && !yoursDone}
				<p class="note">{L.hintYou}</p>
			{:else if mode === 'model' && !yoursDone && !gridDone}
				<p class="note">{L.hintAlgo}</p>
			{/if}
			{#if yoursDone}
				<Scoreboard
					metric={L.scoreMetric}
					yoursLabel={fill(L.yoursLabel, { w: fNum(weightDecay), p: fNum(dropout) })}
					bestLabel={gridBest
						? fill(L.bestLabel, { w: fNum(gridBest.weightDecay), p: fNum(gridBest.dropout) })
						: undefined}
					yours={yoursVal}
					best={gridBest ? gridBest.val[EPOCHS] : null}
					format={f3}
				/>
			{/if}
			{#if mode === 'manual' && yoursDone && !gridDone && !gridFailed}
				<p class="note tabular" role="status">
					{fill(L.gridRunning, { n: gridCount, m: allRuns.length })}
				</p>
			{/if}
			{#if gridBest}
				<p class="note">
					{fill(L.bestNote, {
						w: fNum(gridBest.weightDecay),
						p: fNum(gridBest.dropout),
						v: f3(gridBest.val[EPOCHS])
					})}
				</p>
			{/if}
		</div>
	</div>
</div>

<PythonPanel code={python({ weightDecay: sel.w, dropout: sel.p })} />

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
		grid-template-columns: repeat(auto-fit, minmax(240px, 1fr));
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
		grid-template-columns: repeat(2, minmax(0, 1fr));
		gap: 1rem 1.5rem;
		align-items: start;
	}
	.plot {
		min-width: 0;
	}
	.split {
		margin: 0.25rem 0 0.5rem;
	}
	.hint,
	.note {
		margin: 0.25rem 0 0.5rem;
		font-size: 0.85rem;
		color: var(--ink-2);
	}
	.note {
		margin: 0;
	}
	.mark {
		stroke: var(--ink-2);
		stroke-width: 1.5;
		stroke-dasharray: 2 3;
	}
	.ring {
		fill: none;
		stroke: var(--ink-2);
		stroke-width: 2.5;
	}
	.pt {
		stroke: var(--surface);
		stroke-width: 1;
	}
	.pt.c0 {
		fill: var(--series-1);
	}
	.pt.c1 {
		fill: var(--series-2);
	}
	.below {
		display: grid;
		grid-template-columns: repeat(2, minmax(0, 1fr));
		gap: 1rem 1.5rem;
		align-items: start;
	}
	.masks {
		display: grid;
		gap: 0.4rem;
	}
	.maskrow {
		display: grid;
		gap: 0.1rem;
	}
	.maskrow svg {
		width: 100%;
		max-width: 460px;
		height: auto;
		display: block;
	}
	.unit {
		fill: var(--c);
		stroke: var(--c);
		stroke-width: 1.5;
	}
	.unit.off {
		fill: none;
		stroke: var(--ink-2);
		stroke-width: 1;
		stroke-dasharray: 2 1.5;
	}
	.cap {
		font-size: 0.75rem;
		color: var(--ink-2);
	}
	.readout {
		background: var(--surface-2);
		border-radius: 8px;
		padding: 0.8rem 1rem;
		display: grid;
		gap: 0.5rem;
	}
	.stats {
		display: grid;
		gap: 0.15rem;
		font-size: 0.9rem;
	}
	h3 {
		margin: 0;
		font-size: 1rem;
	}
	.gridbox {
		display: grid;
		gap: 0.4rem;
	}
	.heat {
		display: grid;
		grid-template-columns: auto repeat(4, minmax(0, 1fr));
		gap: 0.35rem;
		align-items: center;
	}
	.corner,
	.colhead,
	.rowhead {
		font-size: 0.8rem;
		color: var(--ink-2);
	}
	.colhead {
		text-align: center;
	}
	.cell {
		display: grid;
		gap: 0.05rem;
		justify-items: center;
		padding: 0.35rem 0.2rem;
		font: inherit;
		color: var(--ink);
		background: var(--surface-2);
		border: 1px solid var(--grid);
		border-radius: 8px;
		cursor: pointer;
		min-height: 3.4rem;
	}
	.cell .big {
		font-size: 1rem;
		font-weight: 600;
	}
	.cell .small,
	.cell .tag {
		font-size: 0.72rem;
	}
	.cell .tag {
		font-weight: 700;
		color: var(--ink);
	}
	.cell.best {
		border: 3px solid var(--series-2-ink);
	}
	.cell[aria-pressed='true'] {
		outline: 2px solid var(--ink);
		outline-offset: 2px;
	}
	@media (max-width: 720px) {
		.main,
		.below {
			grid-template-columns: minmax(0, 1fr);
		}
		.rowhead {
			font-size: 0.72rem;
		}
	}
</style>

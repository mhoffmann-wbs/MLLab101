<script lang="ts">
	import { scaleLinear } from 'd3';
	import { currentLang, fmt, t } from '#lib/i18n/index.ts';
	import { tidalTrain, tidalVal, TIDAL_BOUNDS, tideLine } from '#lib/data/deep.ts';
	import { mlpAccuracy, predictOutput } from '#lib/ml/nn.ts';
	import { earlyStopping, bestEpoch, type CurveTrainer } from '#lib/ml/training.ts';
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
	import { BATCHES, createRun, DEFAULTS, EPOCHS, LOSS_TOP, LRS, valLabels } from './setup.ts';
	import { python } from './python.ts';

	const text = {
		en: {
			lr: 'Learning rate',
			batch: 'Batch size',
			patience: 'Patience (epochs)',
			speed: 'Speed',
			normal: 'normal',
			fast: 'fast',
			train: 'Train',
			pause: 'Pause',
			resume: 'Continue',
			stopHere: 'Stop here',
			plus1: '+1 epoch',
			plus10: '+10 epochs',
			startOver: 'Start over',
			algoRun: 'Let early stopping train',
			algoAgain: 'Train again',
			scenario:
				'60 spots on a mudflat to learn from and 200 the network never trains on. Flooded at high tide (orange) or dry (blue)?',
			hintYou:
				'Press Train and watch the two curves. Press Stop here when you think the validation loss has bottomed out.',
			hintAlgo:
				'Early stopping watches the validation loss and ends the run when it has not improved for {p} epochs.',
			changed: 'Changing the learning rate or the batch size starts a new run.',
			lossChart:
				'Line chart of the training loss and the validation loss against the epoch, for the network you are training.',
			regionChart:
				'Map of the tidal flat: the network’s prediction as background colour, the dashed true high-water line and the spots.',
			xLoss: 'Epoch',
			yLoss: 'Log loss',
			xMap: 'Along the shore (100 m)',
			yMap: 'Inland (100 m)',
			legTrain: 'training loss',
			legVal: 'validation loss',
			legRest: 'rest of the run',
			legYours: 'your stop',
			legAlgo: 'early stopping',
			legKept: 'epoch it keeps',
			legBest: 'lowest in hindsight',
			legDry: 'dry',
			legFlooded: 'flooded',
			legLine: 'true high-water line',
			caret: '▲ marks a curve that continues above the chart.',
			showTrain: 'Training spots',
			showVal: 'Validation spots',
			spots: 'Spots shown',
			epoch: 'Epoch {e} of {n}',
			readout: 'Training loss {a}, validation loss {b}, validation accuracy {c} %.',
			wait: 'Validation loss has not improved for {w} of {p} epochs.',
			scoreMetric: 'Validation loss',
			yoursLabel: 'Your stop (epoch {e})',
			algoLabel: 'Early stopping (epoch {e})',
			algoStops:
				'Stops after epoch {s} and keeps the weights of epoch {k}, where the validation loss was {v}.',
			algoNever:
				'The validation loss kept improving: no stop within {n} epochs, so it keeps epoch {k} ({v}).',
			hindsight: 'In hindsight the lowest validation loss of all {n} epochs was {v}, at epoch {b}.',
			yourNote: 'You stopped after epoch {e}: the validation loss was {v}.',
			gridTitle: 'All twelve settings, same start, same patience',
			gridHint: 'Press a cell to look at that run above.',
			cell: 'Learning rate {lr}, batch size {bs}',
			kept: 'keeps epoch {k}, loss {v}',
			progress: 'training … {p} %',
			gridLabel: 'Validation loss of all runs'
		},
		de: {
			lr: 'Lernrate',
			batch: 'Batchgröße',
			patience: 'Geduld (Epochen)',
			speed: 'Tempo',
			normal: 'normal',
			fast: 'schnell',
			train: 'Trainieren',
			pause: 'Pause',
			resume: 'Weiter',
			stopHere: 'Hier stoppen',
			plus1: '+1 Epoche',
			plus10: '+10 Epochen',
			startOver: 'Neu beginnen',
			algoRun: 'Frühes Stoppen trainieren lassen',
			algoAgain: 'Noch einmal trainieren',
			scenario:
				'60 Stellen im Watt zum Lernen und 200, auf denen das Netz nie trainiert. Bei Flut überflutet (orange) oder trocken (blau)?',
			hintYou:
				'Drück Trainieren und beobachte die beiden Kurven. Drück Hier stoppen, wenn du meinst, dass der Validierungsverlust seinen Tiefpunkt erreicht hat.',
			hintAlgo:
				'Frühes Stoppen beobachtet den Validierungsverlust und beendet den Lauf, wenn er sich {p} Epochen lang nicht verbessert hat.',
			changed: 'Wenn du Lernrate oder Batchgröße änderst, beginnt ein neuer Lauf.',
			lossChart:
				'Liniendiagramm von Trainings- und Validierungsverlust gegen die Epoche für das Netz, das du trainierst.',
			regionChart:
				'Karte des Wattenmeers: die Vorhersage des Netzes als Hintergrundfarbe, die gestrichelte wahre Hochwasserlinie und die Stellen.',
			xLoss: 'Epoche',
			yLoss: 'Log-Loss',
			xMap: 'Entlang der Küste (100 m)',
			yMap: 'Landeinwärts (100 m)',
			legTrain: 'Trainingsverlust',
			legVal: 'Validierungsverlust',
			legRest: 'Rest des Laufs',
			legYours: 'dein Stopp',
			legAlgo: 'frühes Stoppen',
			legKept: 'Epoche, die es behält',
			legBest: 'im Nachhinein am niedrigsten',
			legDry: 'trocken',
			legFlooded: 'überflutet',
			legLine: 'wahre Hochwasserlinie',
			caret: '▲ markiert eine Kurve, die oberhalb des Diagramms weitergeht.',
			showTrain: 'Trainingsstellen',
			showVal: 'Validierungsstellen',
			spots: 'Gezeigte Stellen',
			epoch: 'Epoche {e} von {n}',
			readout: 'Trainingsverlust {a}, Validierungsverlust {b}, Validierungsgenauigkeit {c} %.',
			wait: 'Der Validierungsverlust hat sich seit {w} von {p} Epochen nicht verbessert.',
			scoreMetric: 'Validierungsverlust',
			yoursLabel: 'Dein Stopp (Epoche {e})',
			algoLabel: 'Frühes Stoppen (Epoche {e})',
			algoStops:
				'Stoppt nach Epoche {s} und behält die Gewichte von Epoche {k}, wo der Validierungsverlust {v} betrug.',
			algoNever:
				'Der Validierungsverlust wurde immer besser: kein Stopp innerhalb von {n} Epochen, also behält es Epoche {k} ({v}).',
			hindsight:
				'Im Nachhinein lag der niedrigste Validierungsverlust aller {n} Epochen bei {v}, in Epoche {b}.',
			yourNote: 'Du hast nach Epoche {e} gestoppt: Der Validierungsverlust betrug {v}.',
			gridTitle: 'Alle zwölf Einstellungen, gleicher Start, gleiche Geduld',
			gridHint: 'Drück auf eine Zelle, um den Lauf oben anzusehen.',
			cell: 'Lernrate {lr}, Batchgröße {bs}',
			kept: 'behält Epoche {k}, Verlust {v}',
			progress: 'trainiert … {p} %',
			gridLabel: 'Validierungsverlust aller Läufe'
		}
	};

	const lang = $derived(currentLang());
	const L = $derived(text[lang]);
	const fill = (s: string, vars: Record<string, string | number>) =>
		s.replace(/\{(\w+)\}/g, (_, k) => String(vars[k]));
	const f3 = (v: number) => fmt(lang, v, 3);
	const fLr = (v: number) =>
		v.toLocaleString(lang === 'de' ? 'de-DE' : 'en-US', { maximumFractionDigits: 4 });

	let mode = $state<'manual' | 'model'>('manual');
	let learningRate = $state<number>(DEFAULTS.learningRate);
	let batchSize = $state<number>(DEFAULTS.batchSize);
	let patience = $state(DEFAULTS.patience);
	let speed = $state<'normal' | 'fast'>('normal');
	let split = $state<'train' | 'val'>('val');

	// Runs are advanced in place, one epoch at a time, so the cache is a plain Map and `tick` tells
	// the deriveds that it grew.
	// eslint-disable-next-line svelte/prefer-svelte-reactivity -- deliberately not reactive, see `tick`
	const runs = new Map<string, CurveTrainer>();
	let tick = $state(0);
	function getRun(lr: number, bs: number): CurveTrainer {
		const key = `${lr}|${bs}`;
		let r = runs.get(key);
		if (!r) runs.set(key, (r = createRun(lr, bs)));
		return r;
	}
	const cur = $derived(getRun(learningRate, batchSize));
	// fresh copies: the trainer's own arrays keep their identity while they grow
	const val = $derived.by(() => {
		void tick;
		return cur.points.map((p) => p.val);
	});
	const trainLoss = $derived.by(() => {
		void tick;
		return cur.points.map((p) => p.train);
	});
	const computed = $derived.by(() => {
		void tick;
		return cur.epoch;
	});
	const complete = $derived(computed >= EPOCHS);
	const es = $derived(earlyStopping(val, { patience }));
	/** The kept epoch and the stop are known once the stop was seen or the whole run exists. */
	const esKnown = $derived(es.stop !== null || complete);
	const limit = $derived(es.stop ?? EPOCHS);
	const hindsight = $derived(complete ? bestEpoch(val) : null);

	// Playback: how many epochs of the run are revealed in each mode.
	let yRev = $state(0);
	let yourStop = $state<number | null>(null);
	let aRev = $state(0);
	let playing = $state(false);
	const aDone = $derived(aRev > 0 && aRev >= limit);

	function ensure(r: CurveTrainer, epoch: number) {
		while (r.epoch < epoch) r.step();
		tick++;
	}
	function limitOf(r: CurveTrainer) {
		return (
			earlyStopping(
				r.points.map((p) => p.val),
				{ patience }
			).stop ?? EPOCHS
		);
	}
	const reducedMotion = () => matchMedia('(prefers-reduced-motion: reduce)').matches;

	function advance() {
		const n = speed === 'fast' ? 4 : 1;
		if (mode === 'manual') {
			yRev = Math.min(EPOCHS, yRev + n);
			ensure(cur, yRev);
			if (yRev >= EPOCHS) playing = false;
		} else {
			const target = Math.min(EPOCHS, aRev + n);
			ensure(cur, target);
			const lim = limitOf(cur);
			aRev = Math.min(target, lim);
			if (aRev >= lim) playing = false;
		}
	}

	// One loop for everything: reveal an epoch, then spend a few milliseconds on training ahead.
	// The current run comes first, in Algorithm mode the other eleven follow for the grid.
	$effect(() => {
		void [mode, learningRate, batchSize, playing];
		let raf = 0;
		const frame = () => {
			const t0 = performance.now();
			if (playing) advance();
			const order = [getRun(learningRate, batchSize)];
			if (mode === 'model')
				for (const lr of LRS) for (const bs of BATCHES) order.push(getRun(lr, bs));
			let more = false;
			let stepped = false;
			for (const r of order) {
				while (r.epoch < EPOCHS && performance.now() - t0 < 8) {
					r.step();
					stepped = true;
				}
				if (r.epoch < EPOCHS) {
					more = true;
					break;
				}
			}
			if (stepped) tick++;
			if (more || playing) raf = requestAnimationFrame(frame);
		};
		raf = requestAnimationFrame(frame);
		return () => cancelAnimationFrame(raf);
	});

	function startOver() {
		playing = false;
		yRev = 0;
		yourStop = null;
		aRev = 0;
	}
	const setLr = (v: number) => {
		learningRate = v;
		startOver();
	};
	const setBs = (v: number) => {
		batchSize = v;
		startOver();
	};
	function setPatience(v: number) {
		patience = v;
		playing = false;
		aRev = 0;
	}
	function setMode(next: 'manual' | 'model') {
		if (next === mode) return;
		playing = false;
		mode = next;
	}
	function pickCell(lr: number, bs: number) {
		if (lr !== learningRate || bs !== batchSize) {
			learningRate = lr;
			batchSize = bs;
			startOver();
		}
	}

	function trainYou() {
		if (reducedMotion()) return plus(10);
		playing = !playing;
	}
	function plus(n: number) {
		playing = false;
		yRev = Math.min(EPOCHS, yRev + n);
		ensure(cur, yRev);
	}
	function stopHere() {
		playing = false;
		yourStop = yRev;
	}
	function trainAlgo() {
		if (reducedMotion()) {
			ensure(cur, limitOf(cur));
			aRev = limitOf(cur);
			return;
		}
		if (aDone) {
			aRev = 0;
			playing = true;
		} else playing = !playing;
	}

	/** The epoch whose network is drawn on the map. */
	const shown = $derived(
		mode === 'manual' ? (yourStop ?? yRev) : aDone && esKnown ? es.best : aRev
	);
	const point = $derived.by(() => {
		void tick;
		return cur.points[Math.min(shown, cur.points.length - 1)];
	});
	const net = $derived(point.net);
	const valX = tidalVal.map((p) => [p.x1, p.x2]);
	const accuracy = $derived(mlpAccuracy(net, valX, valLabels));
	/** Reveal limit of the loss chart: the epochs the reader may see so far. */
	const revealed = $derived(mode === 'manual' ? (yourStop ?? yRev) : aRev);
	const finished = $derived(mode === 'manual' ? yourStop !== null : aDone);
	const modeColor = $derived(mode === 'manual' ? 'var(--series-3)' : 'var(--series-2)');

	/** The small charts zoom in on where the runs differ; the lowest validation loss is about 0.44. */
	const CELL_Y: [number, number] = [0.4, 0.9];
	const cap = LOSS_TOP * 2;
	const series = (v: readonly number[], to: number) =>
		v.slice(0, to + 1).map((y, x) => ({ x, y: Math.min(y, cap) }));
	const firstAbove = (v: readonly number[], to: number) => {
		const i = v.slice(0, to + 1).findIndex((y) => y > LOSS_TOP);
		return i < 0 ? null : i;
	};

	const anyCaret = $derived(
		firstAbove(val, revealed) !== null || firstAbove(trainLoss, revealed) !== null
	);
	const hasScore = $derived(yourStop !== null && yourStop < val.length);
	const yoursVal = $derived(yourStop !== null ? (val[yourStop] ?? 0) : 0);
	const algoVal = $derived(esKnown ? val[es.best] : null);
	const algoShown = $derived(mode === 'manual' || aDone ? algoVal : null);

	let boxWidth = $state(0);
	const chartHeight = $derived(Math.round(Math.min(Math.max(boxWidth * 0.8, 260), 340)));
	const uid = $props.id();
	const clipId = `curves-${uid}`;

	const modeOptions = $derived([
		{ value: 'manual' as const, label: t(lang, 'fit.manual') },
		{ value: 'model' as const, label: t(lang, 'fit.model') }
	]);
	const lrOptions = $derived(LRS.map((v) => ({ value: v as number, label: fLr(v) })));
	const bsOptions = $derived(BATCHES.map((v) => ({ value: v as number, label: String(v) })));
	const speedOptions = $derived([
		{ value: 'normal' as const, label: L.normal },
		{ value: 'fast' as const, label: L.fast }
	]);
	const splitOptions = $derived([
		{ value: 'val' as const, label: L.showVal },
		{ value: 'train' as const, label: L.showTrain }
	]);
	const lossLegend = $derived([
		{ label: L.legTrain, color: 'var(--series-1)' },
		{ label: L.legVal, color: modeColor },
		...(finished ? [{ label: L.legRest, color: 'var(--ink-2)' }] : []),
		...(finished
			? [
					mode === 'manual'
						? { label: L.legYours, color: 'var(--series-3)', dashed: true }
						: { label: L.legAlgo, color: 'var(--series-2)', dashed: true }
				]
			: []),
		...(finished && esKnown
			? [{ label: L.legKept, color: 'var(--series-2)', kind: 'ring' as const }]
			: []),
		...(finished && hindsight !== null && hindsight !== es.best
			? [{ label: L.legBest, color: 'var(--ink-2)', kind: 'ring' as const }]
			: [])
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

	const cells = $derived.by(() => {
		if (mode !== 'model') return [];
		void tick;
		return LRS.flatMap((lr) =>
			BATCHES.map((bs) => {
				const r = getRun(lr, bs);
				const v = r.points.map((p) => p.val);
				const e = earlyStopping(v, { patience });
				return { lr, bs, v, es: e, known: e.stop !== null || r.epoch >= EPOCHS, done: r.epoch };
			})
		);
	});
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

	<div class="controls">
		<div class="field">
			<span class="label">{L.lr}</span>
			<SegmentedControl label={L.lr} options={lrOptions} bind:value={() => learningRate, setLr} />
		</div>
		<div class="field">
			<span class="label">{L.batch}</span>
			<SegmentedControl label={L.batch} options={bsOptions} bind:value={() => batchSize, setBs} />
		</div>
		{#if mode === 'model'}
			<Slider
				label={L.patience}
				bind:value={() => patience, setPatience}
				min={1}
				max={50}
				step={1}
				format={(v) => String(v)}
			/>
		{/if}
		<div class="field">
			<span class="label">{L.speed}</span>
			<SegmentedControl label={L.speed} options={speedOptions} bind:value={speed} />
		</div>
	</div>

	<div class="buttons">
		{#if mode === 'manual'}
			<Button variant="primary" onclick={trainYou} disabled={yourStop !== null || yRev >= EPOCHS}>
				{playing ? L.pause : yRev > 0 ? L.resume : L.train}
			</Button>
			<Button onclick={() => plus(1)} disabled={yourStop !== null || yRev >= EPOCHS}
				>{L.plus1}</Button
			>
			<Button onclick={() => plus(10)} disabled={yourStop !== null || yRev >= EPOCHS}
				>{L.plus10}</Button
			>
			<Button onclick={stopHere} disabled={yourStop !== null || yRev === 0}>{L.stopHere}</Button>
		{:else}
			<Button variant="primary" onclick={trainAlgo}>
				{playing ? L.pause : aDone ? L.algoAgain : aRev > 0 ? L.resume : L.algoRun}
			</Button>
		{/if}
		<Button onclick={startOver}>{t(lang, 'controls.reset')}</Button>
	</div>
	<p class="note">{L.changed}</p>

	<div class="main">
		<div class="plot" bind:clientWidth={boxWidth}>
			<Chart label={L.lossChart} height={chartHeight}>
				{#snippet children({ innerWidth, innerHeight })}
					{@const x = scaleLinear().domain([0, EPOCHS]).range([0, innerWidth])}
					{@const y = scaleLinear().domain([0, LOSS_TOP]).range([innerHeight, 0])}
					{@const caretVal = firstAbove(val, revealed)}
					{@const caretTrain = firstAbove(trainLoss, revealed)}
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
						{#if finished}
							<g opacity="0.5">
								<Line
									points={series(trainLoss, computed)}
									xScale={x}
									yScale={y}
									color="var(--ink-2)"
								/>
								<Line points={series(val, computed)} xScale={x} yScale={y} color="var(--ink-2)" />
							</g>
						{/if}
						<Line
							points={series(trainLoss, revealed)}
							xScale={x}
							yScale={y}
							color="var(--series-1)"
						/>
						<Line
							points={series(val, revealed)}
							xScale={x}
							yScale={y}
							color={modeColor}
							width={2.5}
						/>
					</g>
					{#each [{ i: caretVal, c: modeColor }, { i: caretTrain, c: 'var(--series-1)' }] as c, k (k)}
						{#if c.i !== null}
							<path
								d="M{x(c.i)},1 l-5,8 h10 z"
								fill={c.c}
								stroke="var(--surface)"
								stroke-width="1"
							/>
						{/if}
					{/each}
					{#if mode === 'manual' && yourStop !== null}
						<line class="mark you" x1={x(yourStop)} x2={x(yourStop)} y1="0" y2={innerHeight} />
					{/if}
					{#if mode === 'model' && aDone && es.stop !== null}
						<line class="mark algo" x1={x(es.stop)} x2={x(es.stop)} y1="0" y2={innerHeight} />
					{/if}
					{#if finished && esKnown && val[es.best] <= LOSS_TOP}
						<circle class="ring algo" cx={x(es.best)} cy={y(val[es.best])} r="6" />
					{/if}
					{#if finished && hindsight !== null && hindsight !== es.best}
						<circle class="ring best" cx={x(hindsight)} cy={y(val[hindsight])} r="6" />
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
							const p = predictOutput(net, [px, py])[0];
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
		</div>
		{#if mode === 'manual'}
			{#if hasScore}
				<Scoreboard
					metric={L.scoreMetric}
					yoursLabel={fill(L.yoursLabel, { e: yourStop ?? 0 })}
					bestLabel={fill(L.algoLabel, { e: es.best })}
					yours={yoursVal}
					best={algoShown}
					format={f3}
				/>
				{#if esKnown}
					<p class="note">
						{es.stop !== null
							? fill(L.algoStops, { s: es.stop, k: es.best, v: f3(val[es.best]) })
							: fill(L.algoNever, { n: EPOCHS, k: es.best, v: f3(val[es.best]) })}
						{#if hindsight !== null}
							{fill(L.hindsight, { n: EPOCHS, v: f3(val[hindsight]), b: hindsight })}
						{/if}
					</p>
				{/if}
			{:else}
				<p class="note">{L.hintYou}</p>
			{/if}
		{:else}
			<p class="note">{fill(L.hintAlgo, { p: patience })}</p>
			{#if aRev > 0 && !aDone}
				<p class="note tabular">
					{fill(L.wait, { w: es.wait[Math.min(aRev, es.wait.length - 1)], p: patience })}
				</p>
			{/if}
			{#if aDone && esKnown}
				<p class="note">
					{es.stop !== null
						? fill(L.algoStops, { s: es.stop, k: es.best, v: f3(val[es.best]) })
						: fill(L.algoNever, { n: EPOCHS, k: es.best, v: f3(val[es.best]) })}
					{#if hindsight !== null}
						{fill(L.hindsight, { n: EPOCHS, v: f3(val[hindsight]), b: hindsight })}
					{/if}
				</p>
			{/if}
			{#if hasScore && aDone}
				<Scoreboard
					metric={L.scoreMetric}
					yoursLabel={fill(L.yoursLabel, { e: yourStop ?? 0 })}
					bestLabel={fill(L.algoLabel, { e: es.best })}
					yours={yoursVal}
					best={algoShown}
					format={f3}
				/>
			{/if}
		{/if}
	</div>

	{#if mode === 'model'}
		<div class="gridbox">
			<h3>{L.gridTitle}</h3>
			<p class="note">{L.gridHint}</p>
			<div class="grid" role="group" aria-label={L.gridLabel}>
				{#each cells as c (c.lr + '|' + c.bs)}
					{@const active = c.lr === learningRate && c.bs === batchSize}
					<button
						type="button"
						class="cell"
						aria-pressed={active}
						onclick={() => pickCell(c.lr, c.bs)}
						aria-label={fill(L.cell, { lr: fLr(c.lr), bs: c.bs })}
					>
						<span class="cap">{fLr(c.lr)} · {c.bs}</span>
						<Chart
							label={fill(L.cell, { lr: fLr(c.lr), bs: c.bs })}
							height={64}
							margin={{ top: 3, right: 3, bottom: 3, left: 3 }}
						>
							{#snippet children({ innerWidth, innerHeight })}
								{@const x = scaleLinear().domain([0, EPOCHS]).range([0, innerWidth])}
								{@const y = scaleLinear().domain(CELL_Y).range([innerHeight, 0])}
								<clipPath id="{clipId}-{c.lr}-{c.bs}"
									><rect width={innerWidth} height={innerHeight} /></clipPath
								>
								<g clip-path="url(#{clipId}-{c.lr}-{c.bs})">
									<Line
										points={series(c.v, c.v.length - 1)}
										xScale={x}
										yScale={y}
										color="var(--series-2)"
										width={1.75}
									/>
								</g>
								{#if c.known && c.v[c.es.best] <= CELL_Y[1]}
									<circle class="dot2" cx={x(c.es.best)} cy={y(c.v[c.es.best])} r="3.5" />
								{/if}
							{/snippet}
						</Chart>
						<span class="cap tabular">
							{#if c.known}
								{fill(L.kept, { k: c.es.best, v: f3(c.v[c.es.best]) })}
							{:else}
								{fill(L.progress, { p: Math.round((c.done / EPOCHS) * 100) })}
							{/if}
						</span>
					</button>
				{/each}
			</div>
		</div>
	{/if}
</div>

<PythonPanel code={python({ learningRate, batchSize, patience, yourStop })} />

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
		stroke-width: 2;
		stroke-dasharray: 5 4;
	}
	.mark.you {
		stroke: var(--series-3);
	}
	.mark.algo {
		stroke: var(--series-2);
	}
	.ring {
		fill: none;
		stroke-width: 2.5;
	}
	.ring.algo {
		stroke: var(--series-2);
	}
	.ring.best {
		stroke: var(--ink-2);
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
	.grid {
		display: grid;
		grid-template-columns: repeat(3, minmax(0, 1fr));
		gap: 0.5rem;
	}
	.cell {
		display: grid;
		gap: 0.2rem;
		padding: 0.4rem 0.5rem;
		text-align: left;
		font: inherit;
		color: var(--ink);
		background: var(--surface);
		border: 1px solid var(--grid);
		border-radius: 8px;
		cursor: pointer;
	}
	.cell[aria-pressed='true'] {
		border-color: var(--series-2);
		box-shadow: 0 0 0 1px var(--series-2);
	}
	.cap {
		font-size: 0.75rem;
		color: var(--ink-2);
	}
	.dot2 {
		fill: var(--series-2);
		stroke: var(--surface);
		stroke-width: 1;
	}
	@media (max-width: 720px) {
		.main {
			grid-template-columns: minmax(0, 1fr);
		}
	}
</style>

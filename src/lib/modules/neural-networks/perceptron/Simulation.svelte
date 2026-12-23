<script lang="ts">
	import { untrack } from 'svelte';
	import { scaleLinear } from 'd3';
	import { currentLang, fmt, t } from '#lib/i18n/index.ts';
	import { citrus, CITRUS_BOUNDS } from '#lib/data/neural.ts';
	import type { LinearModel } from '#lib/ml/linear.ts';
	import {
		perceptronErrors,
		perceptronLoss,
		perceptronPath,
		perceptronPredict,
		perceptronZ
	} from '#lib/ml/perceptron.ts';
	import type { LabeledPoint } from '#lib/ml/types.ts';
	import Chart from '#lib/viz/Chart.svelte';
	import AxisX from '#lib/viz/AxisX.svelte';
	import AxisY from '#lib/viz/AxisY.svelte';
	import Line from '#lib/viz/Line.svelte';
	import DecisionRegion from '#lib/viz/DecisionRegion.svelte';
	import DraggablePoints, { type Point } from '#lib/viz/DraggablePoints.svelte';
	import Legend from '#lib/viz/Legend.svelte';
	import Slider from '#lib/ui/Slider.svelte';
	import Button from '#lib/ui/Button.svelte';
	import SegmentedControl from '#lib/ui/SegmentedControl.svelte';
	import Scoreboard from '#lib/ui/Scoreboard.svelte';
	import PlayControls from '#lib/ui/PlayControls.svelte';
	import { Stepper } from '#lib/ui/stepper.svelte.ts';
	import PythonPanel from '#lib/python/PythonPanel.svelte';
	import { python } from './python.ts';

	const [XD, YD] = CITRUS_BOUNDS;
	const START: LinearModel = { weights: [1, 0], intercept: -6 };
	const START_ETA = 0.1;
	const MAX_EPOCHS = 100;
	/** A lime among the lemons: no straight line can now separate the fruit. */
	const STRAY: LabeledPoint = { x1: 7.3, x2: 6.5, label: 0 };

	const text = {
		en: {
			data: 'Fruit',
			clean: 'Separable',
			overlap: 'One stray lime',
			w1: 'Weight w₁ (size)',
			w2: 'Weight w₂ (yellowness)',
			bias: 'Bias b',
			flip: 'Swap the sides',
			hint: 'Drag the two round handles to move the line. The arrow points to the side where the neuron outputs 1: lemon. Click a fruit to pin its numbers to the neuron.',
			xAxis: 'Size (cm)',
			yAxis: 'Yellowness (0–10)',
			chart:
				'Scatter plot of size against yellowness for limes and lemons, with the neuron’s decision line, the side where it outputs 1 shaded, and the perceptron rule’s line while it runs.',
			handle: 'Handle of your line at size {x} cm, yellowness {y}',
			legLime: 'lime',
			legLemon: 'lemon',
			legWrong: 'wrong side',
			legYours: 'your line',
			legAlg: 'algorithm',
			legPrev: 'line before the update',
			eta: 'Learning rate η',
			run: 'Play from your line',
			errors: 'Misclassified fruit',
			loss: 'Perceptron loss',
			algFinal: 'Algorithm, final',
			matched:
				'Both lines separate every fruit. Any such line is a perfect perceptron, and the loss is 0 for all of them.',
			offPlot: 'The line lies outside the plot right now: every fruit is on one side of it.',
			noteStop:
				'The algorithm stops at the first separating line it finds. It does not look for the widest margin; an SVM does.',
			noteStray:
				'With a stray lime no line separates the fruit, so the rule keeps updating until it hits the limit of {max} epochs. Its last line is arbitrary.',
			nWrong: '{n} of {total} fruit are on the wrong side.',
			equation: 'z = {b} {w1}·size {w2}·yellowness',
			neuron: 'The neuron',
			neuronChart:
				'Diagram of the neuron: size and yellowness are multiplied by their weights, added with the bias, and passed through a step function.',
			noSample: 'Hover over or click a fruit to send its numbers through the neuron.',
			fires: 'z {rel} 0, so the neuron outputs {out} ({name}).',
			lime: 'lime',
			lemon: 'lemon',
			truth: 'It is a {name}: {verdict}.',
			right: 'correct',
			wrong: 'wrong',
			epoch: 'Epoch {e} of {n}, {u} updates so far',
			atStart: 'Start: your weights. Press play or step forward.',
			sample: 'Fruit {i}, a {name}: z = {z}, ',
			ok: 'on the right side, nothing changes.',
			upd: 'wrong side, so w ← w + η·s·x with s = {s}.',
			before: 'before',
			after: 'after'
		},
		de: {
			data: 'Früchte',
			clean: 'Trennbar',
			overlap: 'Eine verirrte Limette',
			w1: 'Gewicht w₁ (Größe)',
			w2: 'Gewicht w₂ (Gelbheit)',
			bias: 'Bias b',
			flip: 'Seiten tauschen',
			hint: 'Zieh die beiden runden Griffe, um die Gerade zu verschieben. Der Pfeil zeigt auf die Seite, auf der das Neuron 1 ausgibt: Zitrone. Klick auf eine Frucht, um ihre Zahlen am Neuron festzuhalten.',
			xAxis: 'Größe (cm)',
			yAxis: 'Gelbheit (0–10)',
			chart:
				'Streudiagramm von Größe gegen Gelbheit für Limetten und Zitronen, mit der Entscheidungsgeraden des Neurons, der schattierten Seite, auf der es 1 ausgibt, und der Geraden der Perzeptron-Regel während des Laufs.',
			handle: 'Griff deiner Geraden bei Größe {x} cm, Gelbheit {y}',
			legLime: 'Limette',
			legLemon: 'Zitrone',
			legWrong: 'falsche Seite',
			legYours: 'deine Gerade',
			legAlg: 'Algorithmus',
			legPrev: 'Gerade vor dem Update',
			eta: 'Lernrate η',
			run: 'Ab deiner Geraden abspielen',
			errors: 'Falsch eingeordnete Früchte',
			loss: 'Perzeptron-Verlust',
			algFinal: 'Algorithmus, am Ende',
			matched:
				'Beide Geraden trennen alle Früchte. Jede solche Gerade ist ein perfektes Perzeptron, und der Verlust ist bei allen 0.',
			offPlot:
				'Die Gerade liegt im Moment außerhalb des Bildes: Alle Früchte liegen auf einer Seite.',
			noteStop:
				'Der Algorithmus hält bei der ersten trennenden Geraden an, die er findet. Den breitesten Rand sucht er nicht; das tut eine SVM.',
			noteStray:
				'Mit einer verirrten Limette trennt keine Gerade die Früchte, also aktualisiert die Regel immer weiter, bis das Limit von {max} Epochen erreicht ist. Ihre letzte Gerade ist zufällig.',
			nWrong: '{n} von {total} Früchten liegen auf der falschen Seite.',
			equation: 'z = {b} {w1}·Größe {w2}·Gelbheit',
			neuron: 'Das Neuron',
			neuronChart:
				'Diagramm des Neurons: Größe und Gelbheit werden mit ihren Gewichten multipliziert, mit dem Bias addiert und durch eine Stufenfunktion geschickt.',
			noSample:
				'Fahr über eine Frucht oder klick sie an, um ihre Zahlen durchs Neuron zu schicken.',
			fires: 'z {rel} 0, also gibt das Neuron {out} aus ({name}).',
			lime: 'Limette',
			lemon: 'Zitrone',
			truth: 'Es ist eine {name}: {verdict}.',
			right: 'richtig',
			wrong: 'falsch',
			epoch: 'Epoche {e} von {n}, bisher {u} Updates',
			atStart: 'Start: deine Gewichte. Drück Play oder geh einen Schritt vor.',
			sample: 'Frucht {i}, eine {name}: z = {z}, ',
			ok: 'auf der richtigen Seite, nichts ändert sich.',
			upd: 'falsche Seite, also w ← w + η·s·x mit s = {s}.',
			before: 'vorher',
			after: 'nachher'
		}
	};

	const lang = $derived(currentLang());
	const L = $derived(text[lang]);
	const fill = (s: string, vars: Record<string, string | number>) =>
		s.replace(/\{(\w+)\}/g, (_, k) => String(vars[k]));

	let mode = $state<'manual' | 'model'>('manual');
	let dataset = $state<'clean' | 'overlap'>('clean');
	let w1 = $state(START.weights[0]);
	let w2 = $state(START.weights[1]);
	let bias = $state(START.intercept);
	let eta = $state(START_ETA);
	let handles = $state<Point[]>([
		{ x: 6, y: 1.5 },
		{ x: 6, y: 8.5 }
	]);
	let hover = $state<number | null>(null);
	let pinned = $state<number | null>(null);
	const stepper = new Stepper({ interval: 25 });

	const data = $derived(dataset === 'overlap' ? [...citrus, STRAY] : citrus);
	const X = $derived(data.map((p) => [p.x1, p.x2]));
	const y = $derived(data.map((p) => p.label));
	const yours = $derived<LinearModel>({ weights: [w1, w2], intercept: bias });

	/** The perceptron rule from your line: every sample visit. Hidden controls keep `yours` fixed while it plays. */
	const path = $derived(perceptronPath(X, y, yours, { eta, maxEpochs: MAX_EPOCHS }));
	const updatesTo = $derived.by(() => {
		let n = 0;
		return path.map((s) => (n += s.updated ? 1 : 0));
	});
	const finalStep = $derived(path[path.length - 1]);
	const step = $derived(path[Math.min(stepper.index, path.length - 1)]);
	const showingAlg = $derived(mode === 'model');
	const shown = $derived(showingAlg ? step.model : yours);
	const prevStep = $derived(stepper.index > 0 ? path[stepper.index - 1] : null);

	const errorsOf = (m: LinearModel) => perceptronErrors(m, X, y);
	const shownErrors = $derived(errorsOf(shown));
	const finalErrors = $derived(errorsOf(finalStep.model));
	const shownLoss = $derived(perceptronLoss(shown, X, y));
	const finalLoss = $derived(perceptronLoss(finalStep.model, X, y));

	// Keep the playback in step with the path (new η, other data, other start): back to its first state.
	$effect(() => {
		const n = path.length;
		untrack(() => stepper.load(n, { play: false }));
	});
	$effect(() => () => stepper.pause());

	function runFit() {
		stepper.load(path.length);
	}

	function reset() {
		stepper.pause();
		w1 = START.weights[0];
		w2 = START.weights[1];
		bias = START.intercept;
		eta = START_ETA;
		hover = pinned = null;
	}

	/** The line z = 0 clipped to the plot; empty when it misses the plot. */
	function boundary(m: LinearModel): Point[] {
		const [a, b] = m.weights;
		const pts: Point[] = [];
		if (Math.abs(b) > 1e-9)
			for (const x of XD) {
				const yy = -(m.intercept + a * x) / b;
				if (yy >= YD[0] && yy <= YD[1]) pts.push({ x, y: yy });
			}
		if (Math.abs(a) > 1e-9)
			for (const yy of YD) {
				const x = -(m.intercept + b * yy) / a;
				if (x > XD[0] && x < XD[1]) pts.push({ x, y: yy });
			}
		return pts.length >= 2 ? [pts[0], pts[pts.length - 1]] : [];
	}

	// Handles ⇄ weights. Dragging keeps ‖w‖ and turns the line; the sliders move the handles back.
	const NORM_MAX = 4;
	function setHandles(next: Point[]) {
		const dx = next[1].x - next[0].x;
		const dy = next[1].y - next[0].y;
		const len = Math.hypot(dx, dy);
		if (len < 0.3) return;
		const k = Math.min(NORM_MAX, Math.max(0.2, Math.hypot(w1, w2)));
		const a = (-dy / len) * k;
		const b = (dx / len) * k;
		handles = next;
		w1 = Math.round(a * 1000) / 1000;
		w2 = Math.round(b * 1000) / 1000;
		bias = Math.round(-(a * next[0].x + b * next[0].y) * 100) / 100;
	}
	$effect(() => {
		// sliders (or flip, or reset) changed the line: move the handles onto it, unless they are already there
		const m = yours;
		const h = untrack(() => handles);
		const dist = (p: Point) =>
			Math.abs(m.intercept + m.weights[0] * p.x + m.weights[1] * p.y) /
			(Math.hypot(...m.weights) || 1);
		if (dist(h[0]) < 0.02 && dist(h[1]) < 0.02) return;
		const seg = boundary(m);
		if (seg.length < 2) return;
		const at = (f: number) => ({
			x: seg[0].x + (seg[1].x - seg[0].x) * f,
			y: seg[0].y + (seg[1].y - seg[0].y) * f
		});
		// order the handles so that the normal (to the left of h0 → h1) is +w
		const p = at(0.2);
		const q = at(0.8);
		const left = (q.x - p.x) * m.weights[1] - (q.y - p.y) * m.weights[0];
		handles = left < 0 ? [p, q] : [q, p];
	});

	function flip() {
		w1 = -w1;
		w2 = -w2;
		bias = -bias;
	}

	/** Arrow from the middle of the line towards the side where z > 0, drawn in screen space. */
	function arrowPath(
		m: LinearModel,
		sx: (v: number) => number,
		sy: (v: number) => number,
		kx: number,
		ky: number
	): string {
		const seg = boundary(m);
		if (seg.length < 2) return '';
		const px = sx((seg[0].x + seg[1].x) / 2);
		const py = sy((seg[0].y + seg[1].y) / 2);
		// gradient of z in screen coordinates (y runs downwards)
		const gx = m.weights[0] / kx;
		const gy = -m.weights[1] / ky;
		const g = Math.hypot(gx, gy);
		if (g < 1e-9) return '';
		const ux = gx / g;
		const uy = gy / g;
		const tx = px + ux * 30;
		const ty = py + uy * 30;
		const f = (n: number) => n.toFixed(1);
		return (
			`M${f(px)},${f(py)}L${f(tx)},${f(ty)}` +
			`M${f(tx - ux * 7 - uy * 5)},${f(ty - uy * 7 + ux * 5)}L${f(tx)},${f(ty)}` +
			`L${f(tx - ux * 7 + uy * 5)},${f(ty - uy * 7 - ux * 5)}`
		);
	}

	// The fruit shown in the neuron: pinned, hovered, or the one the algorithm just visited.
	const sampleIdx = $derived.by(() => {
		if (pinned !== null && pinned < data.length) return pinned;
		if (hover !== null && hover < data.length) return hover;
		if (showingAlg && step.index >= 0) return step.index;
		return null;
	});
	const sample = $derived(sampleIdx === null ? null : data[sampleIdx]);
	// the visit that just happened is explained with the weights from before it
	const neuronModel = $derived(
		showingAlg && sampleIdx === step.index && prevStep ? prevStep.model : shown
	);
	const sampleZ = $derived(sample ? perceptronZ(neuronModel, [sample.x1, sample.x2]) : 0);
	const sampleOut = $derived(sampleZ > 0 ? 1 : 0);

	let boxWidth = $state(0);
	const chartHeight = $derived(Math.round(Math.min(Math.max(boxWidth * 0.8, 300), 440)));

	const modeOptions = $derived([
		{ value: 'manual' as const, label: t(lang, 'fit.manual') },
		{ value: 'model' as const, label: t(lang, 'fit.model') }
	]);
	const dataOptions = $derived([
		{ value: 'clean' as const, label: L.clean },
		{ value: 'overlap' as const, label: L.overlap }
	]);
	const legendItems = $derived([
		{ label: L.legLime, color: 'var(--series-1)', kind: 'dot' as const },
		{ label: L.legLemon, color: 'var(--series-2)', kind: 'dot' as const },
		{ label: L.legWrong, color: 'var(--ink)', kind: 'dot' as const },
		{ label: L.legYours, color: 'var(--series-3)', dashed: showingAlg },
		...(showingAlg ? [{ label: L.legAlg, color: 'var(--series-2)' }] : [])
	]);
	const f1 = (v: number) => fmt(lang, v, 1);
	const f2 = (v: number) => fmt(lang, v, 2);
	const f3 = (v: number) => fmt(lang, v, 3);
	const sign = (v: number) => (v < 0 ? '−' : '+') + ' ' + f2(Math.abs(v));
	const fmtInt = (v: number) => fmt(lang, v, 0);
	const fmtLoss = (v: number) => fmt(lang, v, 2);
	const nameOf = (label: number) => (label === 1 ? L.lemon : L.lime);

	const updateInfo = $derived.by(() => {
		if (!showingAlg) return null;
		if (step.index < 0) return L.atStart;
		const d = data[step.index];
		const z0 = perceptronZ((prevStep ?? step).model, [d.x1, d.x2]);
		const head = fill(L.sample, { i: step.index + 1, name: nameOf(d.label), z: f2(z0) });
		return head + (step.updated ? fill(L.upd, { s: d.label === 1 ? '+1' : '−1' }) : L.ok);
	});
</script>

{#snippet neuron()}
	{@const s = sample}
	{@const [a, b] = neuronModel.weights}
	<svg class="neuron" viewBox="0 0 360 176" role="img" aria-label={L.neuronChart}>
		<g class="wires">
			<line x1="52" y1="52" x2="186" y2="92" />
			<line x1="52" y1="132" x2="186" y2="96" />
			<line x1="210" y1="30" x2="210" y2="66" />
			<line x1="234" y1="92" x2="262" y2="92" />
			<line x1="302" y1="92" x2="332" y2="92" />
		</g>
		<g class="node">
			<circle cx="34" cy="52" r="18" />
			<circle cx="34" cy="132" r="18" />
			<circle cx="210" cy="92" r="24" />
			<rect x="262" y="72" width="40" height="40" rx="6" />
		</g>
		<path class="step" d="M270,102H282V82H294" />
		<g class="txt">
			<text x="34" y="56" text-anchor="middle" class="strong">{s ? f1(s.x1) : 'x₁'}</text>
			<text x="34" y="136" text-anchor="middle" class="strong">{s ? f1(s.x2) : 'x₂'}</text>
			<text x="34" y="26" text-anchor="middle" class="dim">{L.xAxis.split(' ')[0]}</text>
			<text x="34" y="164" text-anchor="middle" class="dim">{L.yAxis.split(' ')[0]}</text>
			<text x="210" y="97" text-anchor="middle" class="strong big">Σ</text>
			<text x="216" y="20" class="strong">b = {f2(neuronModel.intercept)}</text>
			<text x="119" y="58" text-anchor="middle" class="w1">
				{s ? `${f2(a)}·${f1(s.x1)} = ${f2(a * s.x1)}` : `w₁ = ${f2(a)}`}
			</text>
			<text x="119" y="148" text-anchor="middle" class="w1">
				{s ? `${f2(b)}·${f1(s.x2)} = ${f2(b * s.x2)}` : `w₂ = ${f2(b)}`}
			</text>
			{#if s}
				<text x="252" y="62" text-anchor="middle" class="strong">z = {f2(sampleZ)}</text>
			{/if}
			<text
				x="345"
				y="97"
				text-anchor="middle"
				class="strong big"
				class:lemon={sampleOut === 1 && !!s}>{s ? sampleOut : 'ŷ'}</text
			>
		</g>
	</svg>
{/snippet}

<div class="panel sim">
	<div class="top">
		<div class="field">
			<span class="label">{t(lang, 'fit.mode')}</span>
			<SegmentedControl label={t(lang, 'fit.mode')} options={modeOptions} bind:value={mode} />
		</div>
		<div class="field">
			<span class="label">{L.data}</span>
			<SegmentedControl label={L.data} options={dataOptions} bind:value={dataset} />
		</div>
	</div>

	{#if mode === 'manual'}
		<div class="controls">
			<Slider label={L.w1} bind:value={w1} min={-4} max={4} step={0.05} format={f2} />
			<Slider label={L.w2} bind:value={w2} min={-4} max={4} step={0.05} format={f2} />
			<Slider label={L.bias} bind:value={bias} min={-45} max={45} step={0.1} format={f1} />
		</div>
		<div class="buttons">
			<Button onclick={flip}>{L.flip}</Button>
			<Button onclick={reset}>{t(lang, 'controls.reset')}</Button>
		</div>
	{:else}
		<div class="controls">
			<Slider label={L.eta} bind:value={eta} min={0.01} max={1} step={0.01} format={f2} />
			<div class="buttons">
				<Button variant="primary" onclick={runFit}>{L.run}</Button>
				<Button onclick={reset}>{t(lang, 'controls.reset')}</Button>
			</div>
		</div>
		<PlayControls {stepper} />
	{/if}

	<div class="main">
		<div class="plot" bind:clientWidth={boxWidth}>
			<Chart label={L.chart} height={chartHeight}>
				{#snippet children({ innerWidth, innerHeight })}
					{@const x = scaleLinear().domain(XD).range([0, innerWidth])}
					{@const yS = scaleLinear().domain(YD).range([innerHeight, 0])}
					<DecisionRegion
						probabilities={(px, py) => (perceptronPredict(shown, [px, py]) === 1 ? [0, 1] : [1, 0])}
						xScale={x}
						yScale={yS}
						{innerWidth}
						{innerHeight}
						boundary={false}
						cells={70}
						maxOpacity={0.16}
					/>
					<AxisY scale={yS} {innerWidth} label={L.yAxis} grid ticks={5} />
					<AxisX scale={x} {innerHeight} label={L.xAxis} ticks={6} />
					<Line
						points={boundary(yours)}
						xScale={x}
						yScale={yS}
						color="var(--series-3)"
						dashed={showingAlg}
						width={2.5}
					/>
					{#if showingAlg}
						{#if step.updated && prevStep}
							<g opacity="0.45">
								<Line
									points={boundary(prevStep.model)}
									xScale={x}
									yScale={yS}
									color="var(--series-2)"
									dashed
									width={2}
								/>
							</g>
						{/if}
						<Line
							points={boundary(step.model)}
							xScale={x}
							yScale={yS}
							color="var(--series-2)"
							width={2.5}
						/>
					{/if}
					{#each data as d, i (i)}
						{@const cx = x(d.x1)}
						{@const cy = yS(d.x2)}
						{@const col = d.label === 1 ? 'var(--series-2)' : 'var(--series-1)'}
						{#if perceptronPredict(shown, [d.x1, d.x2]) !== d.label}
							<circle class="wrong" {cx} {cy} r="10" />
						{/if}
						{#if sampleIdx === i}
							<circle class="current" {cx} {cy} r="14" />
						{/if}
						{#if d.label === 1}
							<rect class="pt" x={cx - 4.5} y={cy - 4.5} width="9" height="9" rx="1" fill={col} />
						{:else}
							<circle class="pt" {cx} {cy} r="5" fill={col} />
						{/if}
						<!-- svelte-ignore a11y_click_events_have_key_events, a11y_no_static_element_interactions -->
						<circle
							class="hit"
							{cx}
							{cy}
							r="11"
							onpointerenter={() => (hover = i)}
							onpointerleave={() => (hover = null)}
							onclick={() => (pinned = pinned === i ? null : i)}
						/>
					{/each}
					{#if mode === 'manual'}
						{@const kx = innerWidth / (XD[1] - XD[0])}
						{@const ky = innerHeight / (YD[1] - YD[0])}
						<path class="arrow" d={arrowPath(yours, x, yS, kx, ky)} />
						<DraggablePoints
							bind:points={() => handles, setHandles}
							xScale={x}
							yScale={yS}
							{innerWidth}
							{innerHeight}
							stepX={0.05}
							stepY={0.05}
							radius={8}
							color="var(--series-3)"
							describe={(p) => fill(L.handle, { x: f1(p.x), y: f1(p.y) })}
						/>
					{/if}
				{/snippet}
			</Chart>
			{#if mode === 'manual'}<p class="hint">{L.hint}</p>{/if}
			<Legend items={legendItems} />
		</div>

		<div class="readout">
			<Scoreboard
				metric={L.errors}
				yoursLabel={showingAlg ? t(lang, 'fit.current') : undefined}
				yoursColor={showingAlg ? 'var(--series-2)' : undefined}
				yours={shownErrors}
				best={finalErrors}
				bestLabel={L.algFinal}
				matchedText={finalErrors === 0 ? L.matched : ''}
				showGap={false}
				format={fmtInt}
				tolerance={0}
			/>
			<Scoreboard
				metric={L.loss}
				yoursLabel={showingAlg ? t(lang, 'fit.current') : undefined}
				yoursColor={showingAlg ? 'var(--series-2)' : undefined}
				yours={shownLoss}
				best={finalLoss}
				bestLabel={L.algFinal}
				matchedText=""
				showGap={false}
				format={fmtLoss}
			/>
			<p class="eq tabular">
				{fill(L.equation, {
					b: f2(shown.intercept),
					w1: sign(shown.weights[0]),
					w2: sign(shown.weights[1])
				})}
			</p>
			<p class="note">{fill(L.nWrong, { n: shownErrors, total: data.length })}</p>
			{#if boundary(shown).length === 0}<p class="note strong">{L.offPlot}</p>{/if}
			<p class="note">{L.noteStop}</p>
			{#if dataset === 'overlap'}<p class="note">{fill(L.noteStray, { max: MAX_EPOCHS })}</p>{/if}
		</div>
	</div>

	<div class="lower">
		<div class="neuronbox">
			<p class="box-title">{L.neuron}</p>
			{@render neuron()}
			<p class="note tabular">
				{#if sample}
					{fill(L.fires, {
						rel: sampleZ > 0 ? '>' : '≤',
						out: sampleOut,
						name: nameOf(sampleOut)
					})}
					{fill(L.truth, {
						name: nameOf(sample.label),
						verdict: sampleOut === sample.label ? L.right : L.wrong
					})}
				{:else}
					{L.noSample}
				{/if}
			</p>
		</div>
		{#if showingAlg}
			<div class="update tabular">
				<p class="note strong">
					{fill(L.epoch, {
						e: step.epoch,
						n: finalStep.epoch,
						u: updatesTo[Math.min(stepper.index, path.length - 1)]
					})}
				</p>
				<p class="note">{updateInfo}</p>
				{#if step.updated && prevStep}
					<table class="nums">
						<thead>
							<tr><th></th><th>w₁</th><th>w₂</th><th>b</th></tr>
						</thead>
						<tbody>
							<tr>
								<th>{L.before}</th>
								<td>{f3(prevStep.model.weights[0])}</td>
								<td>{f3(prevStep.model.weights[1])}</td>
								<td>{f3(prevStep.model.intercept)}</td>
							</tr>
							<tr>
								<th>{L.after}</th>
								<td>{f3(step.model.weights[0])}</td>
								<td>{f3(step.model.weights[1])}</td>
								<td>{f3(step.model.intercept)}</td>
							</tr>
						</tbody>
					</table>
				{/if}
			</div>
		{/if}
	</div>
</div>

<PythonPanel
	code={python({
		fruit: data,
		w1: yours.weights[0],
		w2: yours.weights[1],
		intercept: yours.intercept,
		eta,
		maxEpochs: MAX_EPOCHS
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
		gap: 0.75rem 2rem;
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
	}
	.pt {
		stroke: var(--surface);
		stroke-width: 1;
		pointer-events: none;
	}
	.hit {
		fill: transparent;
		cursor: pointer;
	}
	.wrong {
		fill: none;
		stroke: var(--ink);
		stroke-width: 1.5;
		pointer-events: none;
	}
	.current {
		fill: none;
		stroke: var(--ink);
		stroke-width: 2;
		stroke-dasharray: 3 3;
		pointer-events: none;
	}
	.arrow {
		fill: none;
		stroke: var(--series-3);
		stroke-width: 2;
		stroke-linecap: round;
		stroke-linejoin: round;
		pointer-events: none;
	}
	.readout {
		background: var(--surface-2);
		border-radius: 8px;
		padding: 0.8rem 1rem;
		display: grid;
		gap: 0.5rem;
	}
	.eq {
		font-weight: 700;
		margin: 0.25rem 0 0;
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
	.lower {
		display: grid;
		grid-template-columns: minmax(0, 1.5fr) minmax(220px, 1fr);
		gap: 1rem 1.5rem;
		align-items: start;
	}
	.neuronbox .box-title {
		margin: 0 0 0.25rem;
		font-size: 0.95rem;
		font-weight: 600;
	}
	.neuron {
		width: 100%;
		max-width: 460px;
		height: auto;
		display: block;
	}
	.neuron .wires line {
		stroke: var(--ink-2);
		stroke-width: 1.5;
	}
	.neuron .node circle,
	.neuron .node rect {
		fill: var(--surface);
		stroke: var(--ink-2);
		stroke-width: 1.5;
	}
	.neuron .step {
		fill: none;
		stroke: var(--ink);
		stroke-width: 2;
	}
	.neuron text {
		font-size: 11px;
		fill: var(--ink-2);
	}
	.neuron text.strong {
		fill: var(--ink);
		font-weight: 700;
	}
	.neuron text.big {
		font-size: 18px;
	}
	.neuron text.lemon {
		fill: var(--series-2-ink);
	}
	.update {
		background: var(--surface-2);
		border-radius: 8px;
		padding: 0.8rem 1rem;
		display: grid;
		gap: 0.5rem;
	}
	.nums {
		border-collapse: collapse;
		font-size: 0.85rem;
	}
	.nums th,
	.nums td {
		padding: 0.15rem 0.6rem;
		text-align: right;
		font-weight: 400;
		color: var(--ink);
	}
	.nums thead th {
		color: var(--ink-2);
	}
	.nums tbody th {
		text-align: left;
		color: var(--ink-2);
	}
	@media (max-width: 720px) {
		.main,
		.lower {
			grid-template-columns: minmax(0, 1fr);
		}
	}
</style>

<script lang="ts">
	import { untrack } from 'svelte';
	import { scaleLinear } from 'd3';
	import { currentLang, fmt, t } from '#lib/i18n/index.ts';
	import { citrus, CITRUS_BOUNDS, citrusGrams, CITRUS_GRAMS_BOUNDS } from '#lib/data/neural.ts';
	import { standardize, type LinearModel } from '#lib/ml/linear.ts';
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

	type Example = 'size' | 'grams';
	type Scaling = 'raw' | 'scaled';
	/** Your line in "geometry" units: plot units for size, standardised units for grams. */
	const START: Record<Example, LinearModel> = {
		size: { weights: [1, 0], intercept: -6 },
		// vertical through the mean weight (94 g)
		grams: { weights: [1, 0], intercept: 0 }
	};
	const START_ETA = 0.1;
	const MAX_EPOCHS: Record<Example, number> = { size: 100, grams: 10000 };
	/** Longer runs are played back compressed: every visit near the start and end, epoch ends between. */
	const FULL_PLAYBACK_EPOCHS = 100;
	/** Mean and population sd of weight and yellowness (StandardScaler). */
	const GRAMS = standardize(citrusGrams.map((p) => [p.x1, p.x2]));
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
				'Diagram of the neuron: the two inputs are multiplied by their weights, added with the bias, and passed through a step function.',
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
			after: 'after',
			exSize: 'Size (cm)',
			exGrams: 'Weight (g)',
			scenarioSize: '24 fruit on the belt: size in cm and yellowness on a scale of 0 to 10.',
			scenarioGrams:
				'24 other fruit, now weighed: weight in grams (42 to 161) next to the same yellowness score (0 to 10).',
			features: 'Features',
			raw: 'raw',
			scaled: 'standardised',
			xAxisGrams: 'Weight (g)',
			chartGrams:
				'Scatter plot of weight against yellowness for limes and lemons, with the neuron’s decision line, the side where it outputs 1 shaded, and the perceptron rule’s line while it runs.',
			handleGrams: 'Handle of your line at weight {x} g, yellowness {y}',
			w1Grams: 'Weight w₁ (weight)',
			w1Scaled: 'Weight w₁ (weight, standardised)',
			w2Scaled: 'Weight w₂ (yellowness, standardised)',
			inWeight: 'Weight',
			inYellow: 'Yellowness',
			eqGrams: 'z = {b} {w1}·weight {w2}·yellowness',
			eqScaled: 'z = {b} {w1}·weight* {w2}·yellowness*',
			starNote:
				'* standardised: (value − mean) / sd. Weight: mean {m1} g, sd {s1} g; yellowness: mean {m2}, sd {s2}.',
			noteRaw:
				'On raw grams an update moves w₁ by η × weight, about {d} for an average fruit, but b only by η = {eta}. The line jumps to near 0 g, off the plot, and b has to creep back step by step.',
			noteScaled:
				'Standardised, every input sits around 0 and spreads about ±1, so w₁, w₂ and b move by steps of the same size.',
			compare: 'From your line with η = {eta}:',
			compareRow: '{name}: the last update comes in epoch {e} ({u} updates).',
			compareLimit: '{name}: still updating after {max} epochs ({u} updates).',
			noteLimit:
				'The rule hit the limit of {max} epochs before every fruit was on its side. Try another start line.',
			jump: 'Jumped from the end of epoch {a} to the end of epoch {b}: {u} updates in between, {n} fruit on the wrong side.',
			endOf: 'epoch {e}'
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
				'Diagramm des Neurons: Die beiden Eingaben werden mit ihren Gewichten multipliziert, mit dem Bias addiert und durch eine Stufenfunktion geschickt.',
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
			after: 'nachher',
			exSize: 'Größe (cm)',
			exGrams: 'Gewicht (g)',
			scenarioSize:
				'24 Früchte auf dem Band: Größe in cm und Gelbheit auf einer Skala von 0 bis 10.',
			scenarioGrams:
				'24 andere Früchte, diesmal gewogen: Gewicht in Gramm (42 bis 161) neben derselben Gelbheit (0 bis 10).',
			features: 'Merkmale',
			raw: 'roh',
			scaled: 'standardisiert',
			xAxisGrams: 'Gewicht (g)',
			chartGrams:
				'Streudiagramm von Gewicht gegen Gelbheit für Limetten und Zitronen, mit der Entscheidungsgeraden des Neurons, der schattierten Seite, auf der es 1 ausgibt, und der Geraden der Perzeptron-Regel während des Laufs.',
			handleGrams: 'Griff deiner Geraden bei Gewicht {x} g, Gelbheit {y}',
			w1Grams: 'Gewicht w₁ (Gewicht)',
			w1Scaled: 'Gewicht w₁ (Gewicht, standardisiert)',
			w2Scaled: 'Gewicht w₂ (Gelbheit, standardisiert)',
			inWeight: 'Gewicht',
			inYellow: 'Gelbheit',
			eqGrams: 'z = {b} {w1}·Gewicht {w2}·Gelbheit',
			eqScaled: 'z = {b} {w1}·Gewicht* {w2}·Gelbheit*',
			starNote:
				'* standardisiert: (Wert − Mittelwert) / Standardabweichung. Gewicht: Mittelwert {m1} g, SD {s1} g; Gelbheit: Mittelwert {m2}, SD {s2}.',
			noteRaw:
				'Mit rohen Gramm ändert ein Update w₁ um η × Gewicht, bei einer durchschnittlichen Frucht etwa {d}, b aber nur um η = {eta}. Die Gerade springt nahe 0 g, aus dem Bild, und b muss sich Schritt für Schritt zurückarbeiten.',
			noteScaled:
				'Standardisiert liegt jede Eingabe um 0 und streut etwa ±1, also bewegen sich w₁, w₂ und b in gleich großen Schritten.',
			compare: 'Ab deiner Geraden mit η = {eta}:',
			compareRow: '{name}: Das letzte Update kommt in Epoche {e} ({u} Updates).',
			compareLimit: '{name}: nach {max} Epochen immer noch Updates ({u} Updates).',
			noteLimit:
				'Die Regel hat das Limit von {max} Epochen erreicht, bevor jede Frucht auf ihrer Seite lag. Probier eine andere Startgerade.',
			jump: 'Gesprungen vom Ende von Epoche {a} zum Ende von Epoche {b}: {u} Updates dazwischen, {n} Früchte auf der falschen Seite.',
			endOf: 'Epoche {e}'
		}
	};

	const lang = $derived(currentLang());
	const L = $derived(text[lang]);
	const cap = (s: string) => s.charAt(0).toUpperCase() + s.slice(1);
	const fill = (s: string, vars: Record<string, string | number>) =>
		s.replace(/\{(\w+)\}/g, (_, k) => String(vars[k]));

	let mode = $state<'manual' | 'model'>('manual');
	let example = $state<Example>('size');
	let dataset = $state<'clean' | 'overlap'>('clean');
	let scaling = $state<Scaling>('raw');
	// your line in geometry units (see START)
	let w1 = $state(START.size.weights[0]);
	let w2 = $state(START.size.weights[1]);
	let bias = $state(START.size.intercept);
	let eta = $state(START_ETA);
	let handles = $state<Point[]>([
		{ x: 6, y: 1.5 },
		{ x: 6, y: 8.5 }
	]);
	let hover = $state<number | null>(null);
	let pinned = $state<number | null>(null);
	const stepper = new Stepper({ interval: 25 });

	const isGrams = $derived(example === 'grams');
	const isScaled = $derived(isGrams && scaling === 'scaled');
	const bounds = $derived(isGrams ? CITRUS_GRAMS_BOUNDS : CITRUS_BOUNDS);
	const XD = $derived(bounds[0]);
	const YD = $derived(bounds[1]);
	const maxEpochs = $derived(MAX_EPOCHS[example]);

	const data = $derived(
		isGrams ? citrusGrams : dataset === 'overlap' ? [...citrus, STRAY] : citrus
	);
	/** Plot (raw) units. */
	const X = $derived(data.map((p) => [p.x1, p.x2]));
	const y = $derived(data.map((p) => p.label));
	/** What the neuron sees: raw or standardised inputs. */
	const Xm = $derived(isScaled ? GRAMS.Z : X);

	// Geometry ⇄ plot ⇄ model units. Geometry is the standardised space for grams, so the line you
	// placed stays put when you switch between raw and standardised features.
	const geoPoint = (p: Point): Point =>
		isGrams
			? { x: (p.x - GRAMS.mean[0]) / GRAMS.sd[0], y: (p.y - GRAMS.mean[1]) / GRAMS.sd[1] }
			: p;
	/** A model on standardised inputs as the same line in raw units. */
	const unscale = (m: LinearModel): LinearModel => ({
		weights: m.weights.map((w, j) => w / GRAMS.sd[j]),
		intercept: m.intercept - m.weights.reduce((a, w, j) => a + (w * GRAMS.mean[j]) / GRAMS.sd[j], 0)
	});
	/** A model on raw inputs as the same line in standardised units. */
	const rescale = (m: LinearModel): LinearModel => ({
		weights: m.weights.map((w, j) => w * GRAMS.sd[j]),
		intercept: m.intercept + m.weights.reduce((a, w, j) => a + w * GRAMS.mean[j], 0)
	});
	const toModel = (g: LinearModel) => (isGrams && !isScaled ? unscale(g) : g);
	const fromModel = (m: LinearModel) => (isGrams && !isScaled ? rescale(m) : m);
	const toPlot = (m: LinearModel) => (isScaled ? unscale(m) : m);

	const geo = $derived<LinearModel>({ weights: [w1, w2], intercept: bias });
	/** Your neuron in the units it sees. */
	const yours = $derived(toModel(geo));
	const yoursPlot = $derived(toPlot(yours));

	/** The perceptron rule from your line: every sample visit. Hidden controls keep `yours` fixed while it plays. */
	const path = $derived(perceptronPath(Xm, y, yours, { eta, maxEpochs }));
	const updatesTo = $derived.by(() => {
		let n = 0;
		return path.map((s) => (n += s.updated ? 1 : 0));
	});
	const finalStep = $derived(path[path.length - 1]);
	/**
	 * Path indices that are played back. Long runs keep every visit of the first two and the last two
	 * epochs and only epoch ends in between, at epochs 3–10 and then about 10 % apart.
	 */
	const view = $derived.by(() => {
		const last = finalStep.epoch;
		if (last <= FULL_PLAYBACK_EPOCHS) return path.map((_, i) => i);
		const ends = new Uint8Array(last + 1);
		for (let e = 3; e < last - 1; e = e < 10 ? e + 1 : Math.ceil(e * 1.1)) ends[e] = 1;
		const idx: number[] = [];
		path.forEach((s, i) => {
			const isEnd = i === path.length - 1 || path[i + 1].epoch !== s.epoch;
			if (s.epoch <= 2 || s.epoch >= last - 1 || (isEnd && ends[s.epoch])) idx.push(i);
		});
		return idx;
	});
	const at = $derived(Math.min(stepper.index, view.length - 1));
	const step = $derived(path[view[at]]);
	const showingAlg = $derived(mode === 'model');
	const shown = $derived(showingAlg ? step.model : yours);
	const shownPlot = $derived(toPlot(shown));
	const prevStep = $derived(at > 0 ? path[view[at - 1]] : null);
	/** Playback skipped epochs to reach this state. */
	const jumped = $derived(at > 0 && view[at] - view[at - 1] > 1);

	const errorsOf = (m: LinearModel) => perceptronErrors(m, Xm, y);
	const shownErrors = $derived(errorsOf(shown));
	const finalErrors = $derived(errorsOf(finalStep.model));
	const shownLoss = $derived(perceptronLoss(shown, Xm, y));
	const finalLoss = $derived(perceptronLoss(finalStep.model, Xm, y));

	/** Grams: the run from your line on raw and on standardised features. */
	const comparison = $derived.by(() => {
		if (!isGrams) return null;
		const g = geo;
		const run = (Xs: number[][], start: LinearModel) => {
			const p = perceptronPath(Xs, y, start, { eta, maxEpochs });
			const end = p[p.length - 1];
			const done = perceptronErrors(end.model, Xs, y) === 0 && !end.updated;
			return { done, lastUpdate: end.epoch - 1, updates: p.filter((s) => s.updated).length };
		};
		return { raw: run(X, unscale(g)), scaled: run(GRAMS.Z, g) };
	});
	const compareRows = $derived(
		comparison
			? [
					{ name: cap(L.raw), r: comparison.raw, current: !isScaled },
					{ name: cap(L.scaled), r: comparison.scaled, current: isScaled }
				]
			: []
	);
	const converged = $derived(errorsOf(finalStep.model) === 0 && !finalStep.updated);

	// Keep the playback in step with the path (new η, other data, other start): back to its first state.
	$effect(() => {
		const n = view.length;
		untrack(() => stepper.load(n, { play: false }));
	});
	$effect(() => () => stepper.pause());

	function runFit() {
		stepper.load(view.length);
	}

	function reset() {
		stepper.pause();
		w1 = START[example].weights[0];
		w2 = START[example].weights[1];
		bias = START[example].intercept;
		eta = START_ETA;
		hover = pinned = null;
	}

	function setExample(next: Example) {
		if (next === example) return;
		example = next;
		dataset = 'clean';
		scaling = 'raw';
		reset();
	}

	/** A slider moved weight j (j = 2: the bias) in the units the neuron sees. */
	function setModel(j: number, v: number) {
		const m = { weights: yours.weights.slice(), intercept: yours.intercept };
		if (j === 2) m.intercept = v;
		else m.weights[j] = v;
		const g = fromModel(m);
		w1 = g.weights[0];
		w2 = g.weights[1];
		bias = g.intercept;
	}
	const sliders = $derived(
		isScaled
			? { w: [4, 4], wStep: [0.05, 0.05], b: 10, bStep: 0.05, labels: [L.w1Scaled, L.w2Scaled] }
			: isGrams
				? { w: [0.1, 2], wStep: [0.001, 0.01], b: 40, bStep: 0.1, labels: [L.w1Grams, L.w2] }
				: { w: [4, 4], wStep: [0.05, 0.05], b: 45, bStep: 0.1, labels: [L.w1, L.w2] }
	);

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

	// Handles ⇄ weights, in geometry units. Dragging keeps ‖w‖ and turns the line; the sliders move
	// the handles back.
	const NORM_MAX = 4;
	function setHandles(next: Point[]) {
		const [g0, g1] = next.map(geoPoint);
		const dx = g1.x - g0.x;
		const dy = g1.y - g0.y;
		const len = Math.hypot(dx, dy);
		if (len < 0.3) return;
		const k = Math.min(NORM_MAX, Math.max(0.2, Math.hypot(w1, w2)));
		const a = (-dy / len) * k;
		const b = (dx / len) * k;
		handles = next;
		w1 = Math.round(a * 1000) / 1000;
		w2 = Math.round(b * 1000) / 1000;
		bias = Math.round(-(a * g0.x + b * g0.y) * 100) / 100;
	}
	$effect(() => {
		// sliders (or flip, or reset) changed the line: move the handles onto it, unless they are already there
		const g = geo;
		const m = yoursPlot;
		const h = untrack(() => handles).map(geoPoint);
		const dist = (p: Point) =>
			Math.abs(g.intercept + g.weights[0] * p.x + g.weights[1] * p.y) /
			(Math.hypot(...g.weights) || 1);
		if (dist(h[0]) < 0.02 && dist(h[1]) < 0.02) return;
		const seg = boundary(m);
		if (seg.length < 2) return;
		const lerp = (f: number) => ({
			x: seg[0].x + (seg[1].x - seg[0].x) * f,
			y: seg[0].y + (seg[1].y - seg[0].y) * f
		});
		// order the handles so that the normal (to the left of h0 → h1) is +w
		const p = lerp(0.2);
		const q = lerp(0.8);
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
		if (showingAlg && step.index >= 0 && !jumped) return step.index;
		return null;
	});
	const sample = $derived(sampleIdx === null ? null : data[sampleIdx]);
	/** The sample's inputs as the neuron sees them. */
	const sampleIn = $derived(sampleIdx === null ? null : Xm[sampleIdx]);
	// the visit that just happened is explained with the weights from before it
	const neuronModel = $derived(
		showingAlg && !jumped && sampleIdx === step.index && prevStep ? prevStep.model : shown
	);
	const sampleZ = $derived(sampleIn ? perceptronZ(neuronModel, sampleIn) : 0);
	const sampleOut = $derived(sampleZ > 0 ? 1 : 0);

	let boxWidth = $state(0);
	const chartHeight = $derived(Math.round(Math.min(Math.max(boxWidth * 0.8, 300), 440)));

	const modeOptions = $derived([
		{ value: 'manual' as const, label: t(lang, 'fit.manual') },
		{ value: 'model' as const, label: t(lang, 'fit.model') }
	]);
	const exampleOptions = $derived([
		{ value: 'size' as const, label: L.exSize },
		{ value: 'grams' as const, label: L.exGrams }
	]);
	const scalingOptions = $derived([
		{ value: 'raw' as const, label: L.raw },
		{ value: 'scaled' as const, label: L.scaled }
	]);
	const inputLabels = $derived(
		isGrams
			? [L.inWeight, L.inYellow].map((s) => (isScaled ? `${s}*` : s))
			: [L.xAxis.split(' ')[0], L.yAxis.split(' ')[0]]
	);
	const xAxisLabel = $derived(isGrams ? L.xAxisGrams : L.xAxis);
	const fIn = (v: number) => (isScaled ? f2(v) : isGrams ? fmt(lang, v, v % 1 ? 1 : 0) : f1(v));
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
	const sign = (v: number) => (v < 0 ? '−' : '+') + ' ' + fW(Math.abs(v));
	const fmtInt = (v: number) => fmt(lang, v, 0);
	/** Weights: three decimals when small (raw grams). */
	const fW = (v: number) => (v !== 0 && Math.abs(v) < 0.1 ? f3(v) : f2(v));
	const fmtLoss = (v: number) => fmt(lang, v, 2);
	const nameOf = (label: number) => (label === 1 ? L.lemon : L.lime);

	const updateInfo = $derived.by(() => {
		if (!showingAlg) return null;
		if (step.index < 0) return L.atStart;
		if (jumped && prevStep)
			return fill(L.jump, {
				a: prevStep.epoch,
				b: step.epoch,
				u: fmtInt(updatesTo[view[at]] - updatesTo[view[at - 1]]),
				n: shownErrors
			});
		const d = data[step.index];
		const z0 = perceptronZ((prevStep ?? step).model, Xm[step.index]);
		const head = fill(L.sample, { i: step.index + 1, name: nameOf(d.label), z: f2(z0) });
		return head + (step.updated ? fill(L.upd, { s: d.label === 1 ? '+1' : '−1' }) : L.ok);
	});
</script>

{#snippet neuron()}
	{@const s = sampleIn}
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
			<text x="34" y="56" text-anchor="middle" class="strong">{s ? fIn(s[0]) : 'x₁'}</text>
			<text x="34" y="136" text-anchor="middle" class="strong">{s ? fIn(s[1]) : 'x₂'}</text>
			<text x="34" y="26" text-anchor="middle" class="dim">{inputLabels[0]}</text>
			<text x="34" y="164" text-anchor="middle" class="dim">{inputLabels[1]}</text>
			<text x="210" y="97" text-anchor="middle" class="strong big">Σ</text>
			<text x="216" y="20" class="strong">b = {f2(neuronModel.intercept)}</text>
			<text x="124" y="58" text-anchor="middle" class="w1">
				{s ? `${fW(a)}·${fIn(s[0])} = ${f2(a * s[0])}` : `w₁ = ${fW(a)}`}
			</text>
			<text x="124" y="148" text-anchor="middle" class="w1">
				{s ? `${fW(b)}·${fIn(s[1])} = ${f2(b * s[1])}` : `w₂ = ${fW(b)}`}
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
			<span class="label">{t(lang, 'fit.example')}</span>
			<SegmentedControl
				label={t(lang, 'fit.example')}
				options={exampleOptions}
				bind:value={() => example, setExample}
			/>
		</div>
		<p class="note scenario">{isGrams ? L.scenarioGrams : L.scenarioSize}</p>
	</div>
	<div class="top">
		<div class="field">
			<span class="label">{t(lang, 'fit.mode')}</span>
			<SegmentedControl label={t(lang, 'fit.mode')} options={modeOptions} bind:value={mode} />
		</div>
		{#if isGrams}
			<div class="field">
				<span class="label">{L.features}</span>
				<SegmentedControl label={L.features} options={scalingOptions} bind:value={scaling} />
			</div>
		{:else}
			<div class="field">
				<span class="label">{L.data}</span>
				<SegmentedControl label={L.data} options={dataOptions} bind:value={dataset} />
			</div>
		{/if}
	</div>

	{#if mode === 'manual'}
		<div class="controls">
			<Slider
				label={sliders.labels[0]}
				bind:value={() => yours.weights[0], (v) => setModel(0, v)}
				min={-sliders.w[0]}
				max={sliders.w[0]}
				step={sliders.wStep[0]}
				format={fW}
			/>
			<Slider
				label={sliders.labels[1]}
				bind:value={() => yours.weights[1], (v) => setModel(1, v)}
				min={-sliders.w[1]}
				max={sliders.w[1]}
				step={sliders.wStep[1]}
				format={fW}
			/>
			<Slider
				label={L.bias}
				bind:value={() => yours.intercept, (v) => setModel(2, v)}
				min={-sliders.b}
				max={sliders.b}
				step={sliders.bStep}
				format={isGrams ? f2 : f1}
			/>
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
			<Chart label={isGrams ? L.chartGrams : L.chart} height={chartHeight}>
				{#snippet children({ innerWidth, innerHeight })}
					{@const x = scaleLinear().domain(XD).range([0, innerWidth])}
					{@const yS = scaleLinear().domain(YD).range([innerHeight, 0])}
					<DecisionRegion
						probabilities={(px, py) =>
							perceptronPredict(shownPlot, [px, py]) === 1 ? [0, 1] : [1, 0]}
						xScale={x}
						yScale={yS}
						{innerWidth}
						{innerHeight}
						boundary={false}
						cells={70}
						maxOpacity={0.16}
					/>
					<AxisY scale={yS} {innerWidth} label={L.yAxis} grid ticks={5} />
					<AxisX scale={x} {innerHeight} label={xAxisLabel} ticks={6} />
					<Line
						points={boundary(yoursPlot)}
						xScale={x}
						yScale={yS}
						color="var(--series-3)"
						dashed={showingAlg}
						width={2.5}
					/>
					{#if showingAlg}
						{#if (step.updated || jumped) && prevStep}
							<g opacity="0.45">
								<Line
									points={boundary(toPlot(prevStep.model))}
									xScale={x}
									yScale={yS}
									color="var(--series-2)"
									dashed
									width={2}
								/>
							</g>
						{/if}
						<Line
							points={boundary(toPlot(step.model))}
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
						{#if perceptronPredict(shown, Xm[i]) !== d.label}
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
						<path class="arrow" d={arrowPath(yoursPlot, x, yS, kx, ky)} />
						<DraggablePoints
							bind:points={() => handles, setHandles}
							xScale={x}
							yScale={yS}
							{innerWidth}
							{innerHeight}
							stepX={isGrams ? 1 : 0.05}
							stepY={0.05}
							radius={8}
							color="var(--series-3)"
							describe={(p) =>
								isGrams
									? fill(L.handleGrams, { x: fmtInt(p.x), y: f1(p.y) })
									: fill(L.handle, { x: f1(p.x), y: f1(p.y) })}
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
				{fill(isScaled ? L.eqScaled : isGrams ? L.eqGrams : L.equation, {
					b: f2(shown.intercept),
					w1: sign(shown.weights[0]),
					w2: sign(shown.weights[1])
				})}
			</p>
			{#if isScaled}
				<p class="note">
					{fill(L.starNote, {
						m1: f1(GRAMS.mean[0]),
						s1: f1(GRAMS.sd[0]),
						m2: f2(GRAMS.mean[1]),
						s2: f2(GRAMS.sd[1])
					})}
				</p>
			{/if}
			<p class="note">{fill(L.nWrong, { n: shownErrors, total: data.length })}</p>
			{#if boundary(shownPlot).length === 0}<p class="note strong">{L.offPlot}</p>{/if}
			{#if isGrams}
				<p class="note">
					{isScaled ? L.noteScaled : fill(L.noteRaw, { d: f1(eta * GRAMS.mean[0]), eta: f2(eta) })}
				</p>
				{#if comparison}
					<p class="note strong">{fill(L.compare, { eta: f2(eta) })}</p>
					<ul class="note compare">
						{#each compareRows as { name, r, current } (name)}
							<li class:current-row={current}>
								{r.done
									? fill(L.compareRow, {
											name,
											e: fmtInt(r.lastUpdate),
											u: fmtInt(r.updates)
										})
									: fill(L.compareLimit, { name, max: fmtInt(maxEpochs), u: fmtInt(r.updates) })}
							</li>
						{/each}
					</ul>
				{/if}
				{#if !converged}<p class="note">{fill(L.noteLimit, { max: fmtInt(maxEpochs) })}</p>{/if}
			{:else}
				<p class="note">{L.noteStop}</p>
			{/if}
			{#if !isGrams && dataset === 'overlap'}
				<p class="note">{fill(L.noteStray, { max: maxEpochs })}</p>
			{/if}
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
						e: fmtInt(step.epoch),
						n: fmtInt(finalStep.epoch),
						u: fmtInt(updatesTo[view[at]])
					})}
				</p>
				<p class="note">{updateInfo}</p>
				{#if (step.updated || jumped) && prevStep}
					<table class="nums">
						<thead>
							<tr><th></th><th>w₁</th><th>w₂</th><th>b</th></tr>
						</thead>
						<tbody>
							<tr>
								<th>{jumped ? fill(L.endOf, { e: fmtInt(prevStep.epoch) }) : L.before}</th>
								<td>{f3(prevStep.model.weights[0])}</td>
								<td>{f3(prevStep.model.weights[1])}</td>
								<td>{f3(prevStep.model.intercept)}</td>
							</tr>
							<tr>
								<th>{jumped ? fill(L.endOf, { e: fmtInt(step.epoch) }) : L.after}</th>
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
		// grams: the start line in raw units (the snippet standardises it itself)
		w1: (isGrams ? yoursPlot : yours).weights[0],
		w2: (isGrams ? yoursPlot : yours).weights[1],
		intercept: (isGrams ? yoursPlot : yours).intercept,
		eta,
		maxEpochs,
		example,
		scaled: isScaled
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
		align-items: end;
	}
	.scenario {
		flex: 1 1 240px;
	}
	.compare {
		margin: 0;
		padding-left: 1.1rem;
	}
	.compare .current-row {
		color: var(--ink);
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

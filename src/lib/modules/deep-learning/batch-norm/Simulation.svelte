<script lang="ts">
	import { scaleLinear } from 'd3';
	import { currentLang, fmt, t } from '#lib/i18n/index.ts';
	import { tidalTrain, tidalVal, TIDAL_BOUNDS, tideLine } from '#lib/data/deep.ts';
	import { deepAccuracy, predictDeep, type DeepTrainer } from '#lib/ml/deep.ts';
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
	import LayerChart from './LayerChart.svelte';
	import {
		DEFAULTS,
		EPOCHS,
		HIDDEN,
		HIDDEN_LAYERS,
		LOSS_BOTTOM,
		LOSS_TOP,
		LRS,
		createRun,
		layerStats,
		startNet,
		unitStats,
		valLabels
	} from './setup.ts';
	import { python } from './python.ts';

	const text = {
		en: {
			layer: 'Hidden layer',
			unit: 'Unit',
			scenario:
				'A network with six hidden sigmoid layers, on the 60 tidal-flat spots. Look at one unit and the 20 rows of the first batch.',
			shift: 'Shift μ̂',
			spread: 'Spread σ̂ (log scale)',
			gamma: 'Scale γ',
			beta: 'Shift β',
			reveal: 'Show the exact values',
			hide: 'Hide the exact values',
			setExact: 'Set to batch norm’s values',
			resetBy: 'Reset the sliders',
			hintYou:
				'The 20 rows of the batch give this unit 20 almost equal values z (grey rings). Choose μ̂ and σ̂ so that x̂ = (z − μ̂) / σ̂ has mean 0 and spread 1, then see what γ and β do to the sigmoid outputs.',
			sigChart:
				'Chart of the sigmoid curve. The 20 pre-activation values of one unit are rings on the x axis, your transformed values are dots on the axis and on the curve.',
			xhatChart:
				'Number line of the 20 normalised values x̂: yours as dots, the exact ones as rings once revealed.',
			xSig: 'Value going into the sigmoid',
			ySig: 'Sigmoid output',
			xXhat: 'x̂ (normalised value)',
			legRaw: 'raw z',
			legYours: 'your y = γ·x̂ + β, and σ(y)',
			legCurve: 'sigmoid',
			legXhat: 'your x̂',
			legExact: 'exact x̂',
			legTarget: 'mean 0, spread ±1',
			offscreen: 'Values outside the chart are drawn at its edge.',
			readXhat: 'Your x̂: mean {m}, spread {s} (exact batch norm: 0 and {t}).',
			readOut:
				'Spread of the 20 outputs σ(y): {a} (without normalising: {b}; with exact batch norm: {c}).',
			exact:
				'Exact: batch mean μ_B = {m}, variance σ²_B = {v}, √(σ²_B + ε) = {s}. Batch norm also starts with γ = 1, β = 0. (The spread of x̂ is a little below 1 when σ²_B is as small as here, because ε is not negligible next to it.)',
			scoreMetric: 'Distance of your x̂ from the exact x̂ (mean |difference|)',
			yoursLabel: 'Your x̂',
			exactLabel: 'Exact standardisation',
			close: 'Within 0.05 of the exact x̂: that is the standardisation batch norm computes.',
			stripTitle: 'The blur grows with depth, and batch norm undoes it',
			stripNote:
				'Spread over the 20 rows of one unit’s pre-activation z at the start, averaged over the {h} units of each layer.',
			stripChart:
				'Chart of the spread of a unit’s values over the batch for each of the six hidden layers, without and with batch norm.',
			xLayer: 'Hidden layer',
			ySpread: 'Spread of z',
			legPlain: 'without batch norm',
			legBn: 'with batch norm',
			lr: 'Learning rate',
			speed: 'Speed',
			normal: 'normal',
			fast: 'fast',
			train: 'Train both nets',
			pause: 'Pause',
			resume: 'Continue',
			again: 'Train again',
			epochSlider: 'Epoch shown',
			epochOf: 'Epoch {e} of {n}',
			hintAlgo:
				'Both networks start from the same weights, see the same batches and use the same learning rate. Only one of them standardises each unit over the batch.',
			lossChart:
				'Line chart of training loss (dashed) and validation loss (solid) against the epoch, for the network without and with batch norm.',
			xLoss: 'Epoch',
			yLoss: 'Log loss',
			legTrainPlain: 'train, without',
			legValPlain: 'validation, without',
			legTrainBn: 'train, with batch norm',
			legValBn: 'validation, with batch norm',
			caret: '▲ marks a curve that continues above the chart.',
			gradChart:
				'Chart of the mean size of the weight gradient in each of the seven dense layers, for the network without and with batch norm.',
			gradTitle: 'How much gradient reaches each layer',
			gradNote:
				'Mean |∂L/∂W| of each dense layer (7 is the output layer) on the first batch, at the epoch shown.',
			xDense: 'Dense layer (7 = output)',
			yGrad: 'Mean |∂L/∂W|',
			mapPlain: 'Without batch norm',
			mapBn: 'With batch norm',
			regionChart:
				'Map of the tidal flat: the prediction of the network as background colour, the dashed true high-water line and the spots.',
			xMap: 'Along the shore (100 m)',
			yMap: 'Inland (100 m)',
			legDry: 'dry',
			legFlooded: 'flooded',
			legLine: 'true high-water line',
			showTrain: 'Training spots',
			showVal: 'Validation spots',
			spots: 'Spots shown',
			readout: '{name}: training loss {a}, validation loss {b}, validation accuracy {c} %.',
			scoreAlgo: 'Validation loss after epoch {n}',
			algoNote:
				'Without batch norm the loss never leaves {a}, which is guessing 50 : 50. With it, the validation loss falls to {b}.',
			running:
				'Unit {u} of hidden layer {l} at epoch {e}, on the first batch: batch mean {bm}, variance {bv}. Running averages that evaluation uses: mean {rm}, variance {rv}.'
		},
		de: {
			layer: 'Versteckte Schicht',
			unit: 'Einheit',
			scenario:
				'Ein Netz mit sechs versteckten Sigmoid-Schichten, auf den 60 Wattstellen. Sieh dir eine Einheit und die 20 Zeilen des ersten Batches an.',
			shift: 'Verschiebung μ̂',
			spread: 'Streuung σ̂ (logarithmisch)',
			gamma: 'Skalierung γ',
			beta: 'Verschiebung β',
			reveal: 'Exakte Werte zeigen',
			hide: 'Exakte Werte verbergen',
			setExact: 'Auf die Werte der Batch-Norm setzen',
			resetBy: 'Regler zurücksetzen',
			hintYou:
				'Die 20 Zeilen des Batches geben dieser Einheit 20 fast gleiche Werte z (graue Ringe). Wähle μ̂ und σ̂ so, dass x̂ = (z − μ̂) / σ̂ den Mittelwert 0 und die Streuung 1 hat, und sieh dann, was γ und β mit den Sigmoid-Ausgaben machen.',
			sigChart:
				'Diagramm der Sigmoid-Kurve. Die 20 Vorwerte einer Einheit sind Ringe auf der x-Achse, deine umgerechneten Werte sind Punkte auf der Achse und auf der Kurve.',
			xhatChart:
				'Zahlengerade der 20 normierten Werte x̂: deine als Punkte, die exakten als Ringe, sobald sie gezeigt werden.',
			xSig: 'Wert, der in die Sigmoid-Funktion geht',
			ySig: 'Sigmoid-Ausgabe',
			xXhat: 'x̂ (normierter Wert)',
			legRaw: 'rohes z',
			legYours: 'dein y = γ·x̂ + β und σ(y)',
			legCurve: 'Sigmoid',
			legXhat: 'dein x̂',
			legExact: 'exaktes x̂',
			legTarget: 'Mittelwert 0, Streuung ±1',
			offscreen: 'Werte außerhalb des Diagramms werden am Rand gezeichnet.',
			readXhat: 'Dein x̂: Mittelwert {m}, Streuung {s} (exakte Batch-Norm: 0 und {t}).',
			readOut:
				'Streuung der 20 Ausgaben σ(y): {a} (ohne Normierung: {b}; mit exakter Batch-Norm: {c}).',
			exact:
				'Exakt: Batch-Mittelwert μ_B = {m}, Varianz σ²_B = {v}, √(σ²_B + ε) = {s}. Batch-Norm startet außerdem mit γ = 1, β = 0. (Die Streuung von x̂ liegt etwas unter 1, wenn σ²_B so klein ist wie hier, weil ε dann neben ihr nicht vernachlässigbar ist.)',
			scoreMetric: 'Abstand deines x̂ vom exakten x̂ (mittlere |Differenz|)',
			yoursLabel: 'Dein x̂',
			exactLabel: 'Exakte Standardisierung',
			close:
				'Höchstens 0,05 vom exakten x̂ entfernt: Das ist die Standardisierung, die die Batch-Norm berechnet.',
			stripTitle: 'Die Unschärfe wächst mit der Tiefe, die Batch-Norm macht sie rückgängig',
			stripNote:
				'Streuung der Vorwerte z einer Einheit über die 20 Zeilen, am Start, gemittelt über die {h} Einheiten jeder Schicht.',
			stripChart:
				'Diagramm der Streuung der Werte einer Einheit über den Batch für jede der sechs versteckten Schichten, ohne und mit Batch-Norm.',
			xLayer: 'Versteckte Schicht',
			ySpread: 'Streuung von z',
			legPlain: 'ohne Batch-Norm',
			legBn: 'mit Batch-Norm',
			lr: 'Lernrate',
			speed: 'Tempo',
			normal: 'normal',
			fast: 'schnell',
			train: 'Beide Netze trainieren',
			pause: 'Pause',
			resume: 'Weiter',
			again: 'Noch einmal trainieren',
			epochSlider: 'Gezeigte Epoche',
			epochOf: 'Epoche {e} von {n}',
			hintAlgo:
				'Beide Netze starten mit denselben Gewichten, sehen dieselben Batches und nutzen dieselbe Lernrate. Nur eines standardisiert jede Einheit über den Batch.',
			lossChart:
				'Liniendiagramm von Trainingsverlust (gestrichelt) und Validierungsverlust (durchgezogen) gegen die Epoche, für das Netz ohne und mit Batch-Norm.',
			xLoss: 'Epoche',
			yLoss: 'Log-Loss',
			legTrainPlain: 'Training, ohne',
			legValPlain: 'Validierung, ohne',
			legTrainBn: 'Training, mit Batch-Norm',
			legValBn: 'Validierung, mit Batch-Norm',
			caret: '▲ markiert eine Kurve, die oberhalb des Diagramms weitergeht.',
			gradChart:
				'Diagramm der mittleren Größe des Gewichtsgradienten in jeder der sieben Dense-Schichten, für das Netz ohne und mit Batch-Norm.',
			gradTitle: 'Wie viel Gradient jede Schicht erreicht',
			gradNote:
				'Mittleres |∂L/∂W| jeder Dense-Schicht (7 ist die Ausgabeschicht) auf dem ersten Batch, in der gezeigten Epoche.',
			xDense: 'Dense-Schicht (7 = Ausgabe)',
			yGrad: 'Mittleres |∂L/∂W|',
			mapPlain: 'Ohne Batch-Norm',
			mapBn: 'Mit Batch-Norm',
			regionChart:
				'Karte des Wattenmeers: die Vorhersage des Netzes als Hintergrundfarbe, die gestrichelte wahre Hochwasserlinie und die Stellen.',
			xMap: 'Entlang der Küste (100 m)',
			yMap: 'Landeinwärts (100 m)',
			legDry: 'trocken',
			legFlooded: 'überflutet',
			legLine: 'wahre Hochwasserlinie',
			showTrain: 'Trainingsstellen',
			showVal: 'Validierungsstellen',
			spots: 'Gezeigte Stellen',
			readout:
				'{name}: Trainingsverlust {a}, Validierungsverlust {b}, Validierungsgenauigkeit {c} %.',
			scoreAlgo: 'Validierungsverlust nach Epoche {n}',
			algoNote:
				'Ohne Batch-Norm verlässt der Verlust nie {a}, das ist Raten im Verhältnis 50 : 50. Mit ihr sinkt der Validierungsverlust auf {b}.',
			running:
				'Einheit {u} der versteckten Schicht {l} in Epoche {e}, auf dem ersten Batch: Batch-Mittelwert {bm}, Varianz {bv}. Gleitende Mittel, die die Auswertung nutzt: Mittelwert {rm}, Varianz {rv}.'
		}
	};

	const lang = $derived(currentLang());
	const L = $derived(text[lang]);
	const fill = (s: string, vars: Record<string, string | number>) =>
		s.replace(/\{(\w+)\}/g, (_, k) => String(vars[k]));
	const f2 = (v: number) => fmt(lang, v, 2);
	const f3 = (v: number) => fmt(lang, v, 3);
	/** A value with enough decimals to show its first digits, however small. */
	const fSmart = (v: number) => {
		const a = Math.abs(v);
		return fmt(lang, v, a >= 1 ? 2 : a >= 0.1 ? 3 : a >= 0.01 ? 4 : a >= 0.001 ? 5 : 6);
	};
	const fLr = (v: number) =>
		v.toLocaleString(lang === 'de' ? 'de-DE' : 'en-US', { maximumFractionDigits: 4 });
	const sig = (v: number) => (v >= 0 ? 1 / (1 + Math.exp(-v)) : Math.exp(v) / (1 + Math.exp(v)));
	const mean = (v: number[]) => v.reduce((s, a) => s + a, 0) / v.length;
	const sd = (v: number[]) => {
		const m = mean(v);
		return Math.sqrt(mean(v.map((a) => (a - m) ** 2)));
	};

	let mode = $state<'manual' | 'model'>('manual');
	let layer = $state<number>(DEFAULTS.layer);
	let unit = $state<number>(DEFAULTS.unit);

	// --- You: normalise one unit by hand ---
	const plainStart = startNet(false);
	const bnStart = startNet(true);
	const startStats = { plain: layerStats(plainStart, false), bn: layerStats(bnStart, true) };
	const u = $derived(unitStats(plainStart, false, layer, unit));

	const BY_HAND = { mu: 0, logSigma: 0, gamma: 1, beta: 0 };
	let mu = $state(BY_HAND.mu);
	let logSigma = $state(BY_HAND.logSigma);
	let gamma = $state(BY_HAND.gamma);
	let beta = $state(BY_HAND.beta);
	let exactShown = $state(false);

	function resetBy() {
		({ mu, logSigma, gamma, beta } = BY_HAND);
	}
	function pickUnit(l: number, n: number) {
		layer = l;
		unit = n;
		resetBy();
		exactShown = false;
	}
	function setExact() {
		mu = u.mean;
		logSigma = Math.log10(u.std);
		gamma = 1;
		beta = 0;
	}

	const sigma = $derived(10 ** logSigma);
	const xhat = $derived(u.z.map((z) => (z - mu) / sigma));
	const yIn = $derived(xhat.map((v) => gamma * v + beta));
	const outYours = $derived(yIn.map(sig));
	const distance = $derived(mean(xhat.map((v, i) => Math.abs(v - u.xhat[i]))));
	const MATCH = 0.05;
	/** μ̂ can be moved over the cloud of values, and over 0, where the unchanged values start. */
	const muPad = $derived(Math.max(Math.max(...u.z) - Math.min(...u.z), 0.02));
	/** A round step, so that 0 (where the unchanged values start) lies on the slider's grid. */
	const muStep = $derived(10 ** Math.floor(Math.log10(muPad / 300)));
	const muMin = $derived(Math.floor(Math.min(0, Math.min(...u.z) - muPad) / muStep) * muStep);
	const muMax = $derived(Math.ceil(Math.max(0, Math.max(...u.z) + muPad) / muStep) * muStep);

	const AX = 6;
	const XH = 4;
	const clampTo = (v: number, a: number) => Math.min(a, Math.max(-a, v));
	/** Dot-plot stacking: dots in the same bin go on top of each other. */
	function stack(values: number[], width: number) {
		const seen: Record<number, number> = {};
		return values.map((v) => {
			const bin = Math.round(clampTo(v, XH) / width);
			const level = seen[bin] ?? 0;
			seen[bin] = level + 1;
			return level;
		});
	}
	const levelsYours = $derived(stack(xhat, 0.2));
	const levelsExact = $derived(stack(u.xhat, 0.2));
	const curve = Array.from({ length: 61 }, (_, i) => ({ x: -AX + (i / 60) * 2 * AX, y: 0 })).map(
		(p) => ({ x: p.x, y: sig(p.x) })
	);
	const anyOff = $derived(yIn.some((v) => Math.abs(v) > AX) || xhat.some((v) => Math.abs(v) > XH));

	// --- Algorithm: train both nets ---
	let learningRate = $state<number>(DEFAULTS.learningRate);
	let speed = $state<'normal' | 'fast'>('normal');
	let split = $state<'train' | 'val'>('val');
	let aRev = $state(0);
	let viewEpoch = $state<number | null>(null);
	let playing = $state(false);

	// Runs are advanced in place, one epoch at a time, so the cache is a plain Map and `tick` tells
	// the deriveds that it grew.
	// eslint-disable-next-line svelte/prefer-svelte-reactivity -- deliberately not reactive, see `tick`
	const runs = new Map<string, DeepTrainer>();
	let tick = $state(0);
	function getRun(lr: number, bn: boolean): DeepTrainer {
		const key = `${lr}|${bn}`;
		let r = runs.get(key);
		if (!r) runs.set(key, (r = createRun(lr, bn)));
		return r;
	}
	const runPlain = $derived(getRun(learningRate, false));
	const runBn = $derived(getRun(learningRate, true));
	const reducedMotion = () => matchMedia('(prefers-reduced-motion: reduce)').matches;

	function ensure(epoch: number) {
		for (const r of [runPlain, runBn]) while (r.epoch < epoch) r.step();
		tick++;
	}
	function advance() {
		aRev = Math.min(EPOCHS, aRev + (speed === 'fast' ? 4 : 1));
		ensure(aRev);
		if (aRev >= EPOCHS) playing = false;
	}

	// One loop: reveal an epoch, then spend a few milliseconds on training ahead.
	$effect(() => {
		void [mode, learningRate, playing];
		if (mode !== 'model') return;
		let raf = 0;
		const frame = () => {
			const t0 = performance.now();
			if (playing) advance();
			let more = false;
			let stepped = false;
			for (const r of [getRun(learningRate, true), getRun(learningRate, false)]) {
				while (r.epoch < EPOCHS && performance.now() - t0 < 8) {
					r.step();
					stepped = true;
				}
				if (r.epoch < EPOCHS) more = true;
			}
			if (stepped) tick++;
			if (more || playing) raf = requestAnimationFrame(frame);
		};
		raf = requestAnimationFrame(frame);
		return () => cancelAnimationFrame(raf);
	});

	function startOver() {
		playing = false;
		aRev = 0;
		viewEpoch = null;
	}
	function setLr(v: number) {
		learningRate = v;
		startOver();
	}
	function setMode(next: 'manual' | 'model') {
		if (next === mode) return;
		playing = false;
		mode = next;
	}
	function trainAlgo() {
		if (reducedMotion()) {
			aRev = EPOCHS;
			ensure(EPOCHS);
			viewEpoch = null;
			return;
		}
		if (aRev >= EPOCHS) {
			aRev = 0;
			viewEpoch = null;
			playing = true;
		} else {
			viewEpoch = null;
			playing = !playing;
		}
	}
	const shown = $derived(Math.min(viewEpoch ?? aRev, aRev));
	function setView(v: number) {
		playing = false;
		viewEpoch = v;
	}

	const curve2 = (r: DeepTrainer, key: 'train' | 'val') => {
		void tick;
		return r.points.map((p) => p[key]);
	};
	const plainTrain = $derived(curve2(runPlain, 'train'));
	const plainVal = $derived(curve2(runPlain, 'val'));
	const bnTrain = $derived(curve2(runBn, 'train'));
	const bnVal = $derived(curve2(runBn, 'val'));
	const pointOf = (r: DeepTrainer) => {
		void tick;
		return r.points[Math.min(shown, r.points.length - 1)];
	};
	const pPlain = $derived(pointOf(runPlain));
	const pBn = $derived(pointOf(runBn));
	const statsPlain = $derived(layerStats(pPlain.net, false));
	const statsBn = $derived(layerStats(pBn.net, true));
	const bnUnit = $derived(unitStats(pBn.net, true, layer, unit));
	const valX = tidalVal.map((p) => [p.x1, p.x2]);
	const accPlain = $derived(deepAccuracy(pPlain.net, valX, valLabels));
	const accBn = $derived(deepAccuracy(pBn.net, valX, valLabels));
	const done = $derived(aRev >= EPOCHS && plainVal.length > EPOCHS);

	const series = (v: readonly number[], to: number) =>
		v.slice(0, to + 1).map((y, x) => ({ x, y: Math.min(y, LOSS_TOP * 2) }));
	const firstAbove = (v: readonly number[], to: number) => {
		const i = v.slice(0, to + 1).findIndex((y) => y > LOSS_TOP);
		return i < 0 ? null : i;
	};
	const caretsOf = (to: number) =>
		[
			{ i: firstAbove(plainTrain, to), c: 'var(--ink-2)' },
			{ i: firstAbove(plainVal, to), c: 'var(--ink-2)' },
			{ i: firstAbove(bnTrain, to), c: 'var(--series-2)' },
			{ i: firstAbove(bnVal, to), c: 'var(--series-2)' }
		].filter((c) => c.i !== null) as { i: number; c: string }[];
	const carets = $derived(caretsOf(aRev));

	let boxWidth = $state(0);
	const chartHeight = $derived(Math.round(Math.min(Math.max(boxWidth * 0.75, 240), 320)));
	const uid = $props.id();
	const clipId = `bn-${uid}`;

	const modeOptions = $derived([
		{ value: 'manual' as const, label: t(lang, 'fit.manual') },
		{ value: 'model' as const, label: t(lang, 'fit.model') }
	]);
	const layerOptions = $derived(
		Array.from({ length: HIDDEN_LAYERS }, (_, i) => ({ value: i + 1, label: String(i + 1) }))
	);
	const lrOptions = $derived(LRS.map((v) => ({ value: v as number, label: fLr(v) })));
	const speedOptions = $derived([
		{ value: 'normal' as const, label: L.normal },
		{ value: 'fast' as const, label: L.fast }
	]);
	const splitOptions = $derived([
		{ value: 'val' as const, label: L.showVal },
		{ value: 'train' as const, label: L.showTrain }
	]);
	const sigLegend = $derived([
		{ label: L.legRaw, color: 'var(--ink-2)', kind: 'ring' as const },
		{ label: L.legYours, color: 'var(--series-3)', kind: 'dot' as const },
		{ label: L.legCurve, color: 'var(--ink-2)' }
	]);
	const xhatLegend = $derived([
		{ label: L.legXhat, color: 'var(--series-3)', kind: 'dot' as const },
		...(exactShown ? [{ label: L.legExact, color: 'var(--series-2)', kind: 'ring' as const }] : []),
		{ label: L.legTarget, color: 'var(--ink-2)', dashed: true }
	]);
	const lossLegend = $derived([
		{ label: L.legTrainPlain, color: 'var(--ink-2)', dashed: true },
		{ label: L.legValPlain, color: 'var(--ink-2)' },
		{ label: L.legTrainBn, color: 'var(--series-2)', dashed: true },
		{ label: L.legValBn, color: 'var(--series-2)' }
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
	const maps = $derived([
		{ name: L.mapPlain, net: pPlain.net },
		{ name: L.mapBn, net: pBn.net }
	]);
	const fE = (v: number) => {
		const [m, e] = v.toExponential(1).split('e');
		const sup = String(+e)
			.replace('-', '⁻')
			.replace(/\d/g, (d) => '⁰¹²³⁴⁵⁶⁷⁸⁹'[+d]);
		return (lang === 'de' ? m.replace('.', ',') : m) + '·10' + sup;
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

	<div class="controls">
		<div class="field">
			<span class="label">{L.layer}</span>
			<SegmentedControl
				label={L.layer}
				options={layerOptions}
				bind:value={() => layer, (v) => pickUnit(v, unit)}
			/>
		</div>
		<Slider
			label={L.unit}
			bind:value={() => unit, (v) => pickUnit(layer, v)}
			min={0}
			max={HIDDEN - 1}
			step={1}
			format={(v) => String(v)}
		/>
	</div>

	{#if mode === 'manual'}
		<div class="controls">
			<Slider
				label={L.shift}
				bind:value={mu}
				min={muMin}
				max={muMax}
				step={muStep}
				format={fSmart}
			/>
			<Slider
				label={L.spread}
				bind:value={logSigma}
				min={-6}
				max={0.5}
				step={0.005}
				format={(v) => fSmart(10 ** v)}
			/>
			<Slider label={L.gamma} bind:value={gamma} min={0.2} max={4} step={0.05} format={f2} />
			<Slider label={L.beta} bind:value={beta} min={-3} max={3} step={0.05} format={f2} />
		</div>
		<div class="buttons">
			<Button onclick={() => (exactShown = !exactShown)}>{exactShown ? L.hide : L.reveal}</Button>
			{#if exactShown}<Button onclick={setExact}>{L.setExact}</Button>{/if}
			<Button onclick={resetBy}>{L.resetBy}</Button>
		</div>
		<p class="note">{L.hintYou}</p>

		<div class="main">
			<div class="plot">
				<Chart label={L.sigChart} height={240}>
					{#snippet children({ innerWidth, innerHeight })}
						{@const x = scaleLinear().domain([-AX, AX]).range([0, innerWidth])}
						{@const y = scaleLinear().domain([0, 1]).range([innerHeight, 0])}
						<AxisY
							scale={y}
							{innerWidth}
							label={L.ySig}
							ticks={4}
							format={(v) => fmt(lang, v, 1)}
						/>
						<AxisX scale={x} {innerHeight} label={L.xSig} ticks={6} />
						<Line points={curve} xScale={x} yScale={y} color="var(--ink-2)" />
						{#each yIn as v, i (i)}
							{@const px = x(clampTo(v, AX))}
							<line class="drop" x1={px} x2={px} y1={innerHeight} y2={y(outYours[i])} />
						{/each}
						{#each u.z as z, i (i)}
							<circle class="raw" cx={x(clampTo(z, AX))} cy={innerHeight} r="5" />
						{/each}
						{#each yIn as v, i (i)}
							<circle class="you" cx={x(clampTo(v, AX))} cy={innerHeight} r="3.5" />
							<circle class="you" cx={x(clampTo(v, AX))} cy={y(outYours[i])} r="3.5" />
						{/each}
					{/snippet}
				</Chart>
				<Legend items={sigLegend} />
			</div>
			<div class="plot">
				<Chart label={L.xhatChart} height={240}>
					{#snippet children({ innerWidth, innerHeight })}
						{@const x = scaleLinear().domain([-XH, XH]).range([0, innerWidth])}
						<AxisX scale={x} {innerHeight} label={L.xXhat} ticks={8} />
						{#each [-1, 0, 1] as g (g)}
							<line class="guide" x1={x(g)} x2={x(g)} y1="0" y2={innerHeight} />
						{/each}
						{#if exactShown}
							{#each u.xhat as v, i (i)}
								<circle
									class="ex"
									cx={x(clampTo(v, XH))}
									cy={innerHeight - 8 - levelsExact[i] * 7}
									r="3.5"
								/>
							{/each}
						{/if}
						{#each xhat as v, i (i)}
							<circle
								class="you"
								cx={x(clampTo(v, XH))}
								cy={innerHeight - 8 - levelsYours[i] * 7}
								r="2.5"
							/>
						{/each}
					{/snippet}
				</Chart>
				<Legend items={xhatLegend} />
			</div>
		</div>
		{#if anyOff}<p class="hint">{L.offscreen}</p>{/if}

		<div class="readout">
			<div class="stats tabular">
				<span>{fill(L.readXhat, { m: f3(mean(xhat)), s: f3(sd(xhat)), t: f3(sd(u.xhat)) })}</span>
				<span>
					{fill(L.readOut, {
						a: f3(sd(outYours)),
						b: f3(sd(u.z.map(sig))),
						c: f3(sd(u.xhat.map(sig)))
					})}
				</span>
				{#if exactShown}
					<span>
						{fill(L.exact, { m: fSmart(u.mean), v: fE(u.variance), s: fSmart(u.std) })}
					</span>
				{/if}
			</div>
			<Scoreboard
				metric={L.scoreMetric}
				yours={distance}
				yoursLabel={L.yoursLabel}
				best={0}
				bestLabel={L.exactLabel}
				matchedText=""
				showGap={false}
				format={f3}
			/>
			{#if distance <= MATCH}<p class="note">{L.close}</p>{/if}
		</div>

		<div class="stripbox">
			<h3>{L.stripTitle}</h3>
			<p class="note">{fill(L.stripNote, { h: HIDDEN })}</p>
			<LayerChart
				label={L.stripChart}
				domain={[1e-6, 1]}
				xLabel={L.xLayer}
				yLabel={L.ySpread}
				marker={layer}
				height={220}
				series={[
					{ label: L.legPlain, color: 'var(--ink-2)', values: startStats.plain.spread },
					{ label: L.legBn, color: 'var(--series-2)', values: startStats.bn.spread }
				]}
			/>
		</div>
	{:else}
		<div class="controls">
			<div class="field">
				<span class="label">{L.lr}</span>
				<SegmentedControl label={L.lr} options={lrOptions} bind:value={() => learningRate, setLr} />
			</div>
			<div class="field">
				<span class="label">{L.speed}</span>
				<SegmentedControl label={L.speed} options={speedOptions} bind:value={speed} />
			</div>
			{#if aRev > 0}
				<Slider
					label={L.epochSlider}
					bind:value={() => shown, setView}
					min={0}
					max={aRev}
					step={1}
					format={(v) => String(v)}
				/>
			{/if}
		</div>
		<div class="buttons">
			<Button variant="primary" onclick={trainAlgo}>
				{playing ? L.pause : done ? L.again : aRev > 0 ? L.resume : L.train}
			</Button>
			<Button onclick={startOver}>{t(lang, 'controls.reset')}</Button>
		</div>
		<p class="note">{L.hintAlgo}</p>

		<div class="main">
			<div class="plot" bind:clientWidth={boxWidth}>
				<Chart label={L.lossChart} height={chartHeight}>
					{#snippet children({ innerWidth, innerHeight })}
						{@const x = scaleLinear().domain([0, EPOCHS]).range([0, innerWidth])}
						{@const y = scaleLinear().domain([LOSS_BOTTOM, LOSS_TOP]).range([innerHeight, 0])}
						<AxisY
							scale={y}
							{innerWidth}
							label={L.yLoss}
							grid
							ticks={5}
							format={(v) => fmt(lang, v, 1)}
						/>
						<AxisX scale={x} {innerHeight} label={L.xLoss} ticks={5} />
						<clipPath id={clipId}><rect width={innerWidth} height={innerHeight} /></clipPath>
						<g clip-path="url(#{clipId})">
							<Line
								points={series(plainTrain, aRev)}
								xScale={x}
								yScale={y}
								color="var(--ink-2)"
								dashed
							/>
							<Line points={series(plainVal, aRev)} xScale={x} yScale={y} color="var(--ink-2)" />
							<Line
								points={series(bnTrain, aRev)}
								xScale={x}
								yScale={y}
								color="var(--series-2)"
								dashed
							/>
							<Line
								points={series(bnVal, aRev)}
								xScale={x}
								yScale={y}
								color="var(--series-2)"
								width={2.5}
							/>
						</g>
						{#each carets as c, k (k)}
							<path
								d="M{x(c.i)},1 l-5,8 h10 z"
								fill={c.c}
								stroke="var(--surface)"
								stroke-width="1"
							/>
						{/each}
						{#if aRev > 0}
							<line class="guide" x1={x(shown)} x2={x(shown)} y1="0" y2={innerHeight} />
						{/if}
					{/snippet}
				</Chart>
				<Legend items={lossLegend} />
				{#if carets.length}<p class="hint">{L.caret}</p>{/if}
			</div>

			<div class="plot">
				<LayerChart
					label={L.gradChart}
					domain={[1e-8, 1]}
					xLabel={L.xDense}
					yLabel={L.yGrad}
					height={chartHeight}
					series={[
						{ label: L.legPlain, color: 'var(--ink-2)', values: statsPlain.gradient },
						{ label: L.legBn, color: 'var(--series-2)', values: statsBn.gradient }
					]}
				/>
				<p class="hint">{L.gradNote}</p>
			</div>
		</div>

		<div class="main">
			{#each maps as m (m.name)}
				<div class="plot">
					<h3>{m.name}</h3>
					<Chart label={L.regionChart} height={chartHeight}>
						{#snippet children({ innerWidth, innerHeight })}
							{@const x = scaleLinear().domain(TIDAL_BOUNDS[0]).range([0, innerWidth])}
							{@const y = scaleLinear().domain(TIDAL_BOUNDS[1]).range([innerHeight, 0])}
							<DecisionRegion
								probabilities={(px, py) => {
									const p = predictDeep(m.net, [[px, py]])[0][0];
									return [1 - p, p];
								}}
								xScale={x}
								yScale={y}
								{innerWidth}
								{innerHeight}
								cells={32}
							/>
							<AxisY
								scale={y}
								{innerWidth}
								label={L.yMap}
								ticks={4}
								format={(v) => fmt(lang, v, 1)}
							/>
							<AxisX
								scale={x}
								{innerHeight}
								label={L.xMap}
								ticks={6}
								format={(v) => fmt(lang, v, 1)}
							/>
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
				</div>
			{/each}
		</div>
		<div class="split">
			<SegmentedControl label={L.spots} options={splitOptions} bind:value={split} />
		</div>
		<Legend items={mapLegend} />

		<div class="readout">
			<div class="stats tabular">
				<strong>{fill(L.epochOf, { e: shown, n: EPOCHS })}</strong>
				<span>
					{fill(L.readout, {
						name: L.legPlain,
						a: f3(pPlain.train),
						b: f3(pPlain.val),
						c: fmt(lang, accPlain * 100, 1)
					})}
				</span>
				<span>
					{fill(L.readout, {
						name: L.legBn,
						a: f3(pBn.train),
						b: f3(pBn.val),
						c: fmt(lang, accBn * 100, 1)
					})}
				</span>
				<span>
					{fill(L.running, {
						u: unit,
						l: layer,
						e: shown,
						bm: f3(bnUnit.mean),
						bv: f3(bnUnit.variance),
						rm: f3(bnUnit.running?.mean ?? 0),
						rv: f3(bnUnit.running?.variance ?? 0)
					})}
				</span>
			</div>
			{#if done}
				<Scoreboard
					metric={fill(L.scoreAlgo, { n: EPOCHS })}
					yours={plainVal[EPOCHS]}
					yoursLabel={L.legPlain}
					yoursColor="var(--ink-2)"
					best={bnVal[EPOCHS]}
					bestLabel={L.legBn}
					matchedText=""
					showGap={false}
					format={f3}
				/>
				<p class="note">
					{fill(L.algoNote, { a: f3(plainTrain[EPOCHS]), b: f3(bnVal[EPOCHS]) })}
				</p>
			{/if}
		</div>
	{/if}
</div>

<PythonPanel code={python({ learningRate, layer, unit })} />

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
		grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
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
	.hint,
	.note {
		margin: 0.25rem 0 0.5rem;
		font-size: 0.85rem;
		color: var(--ink-2);
	}
	.note {
		margin: 0;
	}
	h3 {
		margin: 0 0 0.25rem;
		font-size: 1rem;
	}
	.guide {
		stroke: var(--axis);
		stroke-dasharray: 4 3;
	}
	.drop {
		stroke: var(--series-3);
		stroke-opacity: 0.35;
	}
	.raw {
		fill: none;
		stroke: var(--ink-2);
		stroke-width: 1.5;
	}
	.you {
		fill: var(--series-3);
		stroke: var(--surface);
		stroke-width: 1;
	}
	.ex {
		fill: none;
		stroke: var(--series-2);
		stroke-width: 2;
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
		gap: 0.25rem;
		font-size: 0.9rem;
	}
	.stripbox {
		display: grid;
		gap: 0.3rem;
	}
	.stripbox h3 {
		margin: 0;
	}
	@media (max-width: 720px) {
		.main {
			grid-template-columns: minmax(0, 1fr);
		}
	}
</style>

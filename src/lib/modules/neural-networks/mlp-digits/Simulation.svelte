<script lang="ts">
	import { untrack } from 'svelte';
	import { scaleLinear } from 'd3';
	import { currentLang, fmt, t } from '#lib/i18n/index.ts';
	import { DIGIT_PIXELS, DIGIT_SIDE, loadDigits } from '#lib/data/digits.ts';
	import {
		createTrainer,
		forward,
		initMlp,
		mlpAccuracy,
		mlpLoss,
		predictClass,
		targetRows,
		type Mlp
	} from '#lib/ml/nn.ts';
	import { createRng } from '#lib/ml/rng.ts';
	import Chart from '#lib/viz/Chart.svelte';
	import AxisX from '#lib/viz/AxisX.svelte';
	import AxisY from '#lib/viz/AxisY.svelte';
	import Line from '#lib/viz/Line.svelte';
	import Legend from '#lib/viz/Legend.svelte';
	import Slider from '#lib/ui/Slider.svelte';
	import NumberInput from '#lib/ui/NumberInput.svelte';
	import Button from '#lib/ui/Button.svelte';
	import SegmentedControl from '#lib/ui/SegmentedControl.svelte';
	import Scoreboard from '#lib/ui/Scoreboard.svelte';
	import PlayControls from '#lib/ui/PlayControls.svelte';
	import { Stepper } from '#lib/ui/stepper.svelte.ts';
	import PythonPanel from '#lib/python/PythonPanel.svelte';
	import HeatMap from './HeatMap.svelte';
	import DrawPad from '#lib/ui/DrawPad.svelte';
	import { python } from './python.ts';
	import { DIRECTIONS, augment, shiftTestSet } from './shift.ts';
	import type { TrainMessage, TrainRequest } from './train.worker.ts';

	const N_TRAIN = 480;
	const LRS = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1];
	/** The algorithm's reference setup (Algorithm mode, and the bar to beat in You mode). */
	const REF = {
		hidden: 32,
		optimizer: 'adam' as 'adam' | 'sgd',
		learningRate: 0.01,
		batchSize: 32,
		epochs: 40,
		alpha: 1,
		seed: 1
	};

	const text = {
		en: {
			loading: 'Loading the digits …',
			exScanned: 'As scanned',
			exShifted: 'Shifted test digits',
			scenarioScanned:
				'600 handwritten digits, 14×14 pixels each: the network learns from the first 480 and is scored on the last 120.',
			scenarioShifted:
				'The same network, but every test digit has moved by one pixel: right, left, down or up in turn. The training digits are unchanged, unless you add shifted copies of them.',
			augment: 'Training digits',
			aug: { off: 'As scanned (480)', on: '+ shifted copies (2400)' },
			failed: 'The background worker could not run, so there is no training in this browser.',
			you: 'You choose how to train',
			hidden: 'Hidden units',
			optimizer: 'Optimiser',
			opt: { adam: 'Adam', sgd: 'SGD' },
			lr: 'Learning rate',
			batch: 'Batch size',
			batchFull: '480 (all)',
			epochs: 'Epochs',
			alpha: 'L2 penalty α',
			seed: 'Seed (random start)',
			train: 'Train',
			pause: 'Pause',
			resume: 'Continue',
			again: 'Train again',
			reset: 'Back to the random start',
			setup: 'Reference setup',
			setupText:
				'{h} hidden ReLU units, Adam with learning rate {lr}, batches of {b}, {e} epochs, α = {a}, seed {s}. Batches follow a fixed order, so the run can be repeated exactly in Python.',
			playHint: 'Play it back epoch by epoch, or drag the slider.',
			computing: 'Computing the reference run …',
			epoch: 'Epoch {e} of {n}',
			curves: 'Training curves',
			lossChart:
				'Line chart of the training loss after each epoch, starting from the random network.',
			accChart:
				'Line chart of the accuracy on the training digits (dashed) and on the 120 test digits (solid) after each epoch.',
			lossTitle: 'Training loss',
			accTitle: 'Accuracy',
			epochAxis: 'epoch',
			legTrain: 'training digits ({n})',
			legTest: 'test digits (120)',
			legTestShifted: 'shifted test digits (120)',
			legTestScanned: 'test digits as scanned',
			testScanned: 'as scanned',
			testAcc: 'Test accuracy',
			algo: 'Reference setup',
			trainAcc: 'Training accuracy',
			unitsTitle: 'What the hidden units look at',
			unitsText:
				'Each hidden unit has one weight per pixel. Drawn as a 14×14 picture, blue pixels excite the unit and orange pixels inhibit it; full colour means |w| ≥ {m}. The bar under each picture shows how strongly the unit fires for the digit on the drawing pad. Pick a unit to look closer.',
			unit: 'Unit {n}',
			unitDesc: 'Hidden unit {n}, activation {a}',
			weightsOf: 'Weights of unit {n}',
			contrib: 'Its input: weight × pixel',
			cellW: 'Row {r}, column {c}: weight {sign}{v}',
			cellC: 'Row {r}, column {c}: contribution {sign}{v}',
			detail:
				'z = {z} (sum of the contributions {s} plus the bias {b}), so the activation is ReLU(z) = {a}.',
			drawTitle: 'Draw a digit',
			drawLabel: 'Drawing pad, 14 by 14 pixels',
			drawHint:
				'Paint with mouse or finger; or move with the arrow keys and press Space to switch a pixel on or off.',
			cellName: 'Row {r}, column {c}, value {v} of 16',
			paint: 'Paint',
			erase: 'Erase',
			tool: 'Pen',
			clear: 'Clear',
			prev: 'Previous test digit',
			next: 'Next test digit',
			testImage: 'Test digit {i} of 120, true label {l}',
			testImageShifted: 'Test digit {i} of 120, true label {l}, moved one pixel {dir}',
			dir: { right: 'right', left: 'left', down: 'down', up: 'up' },
			yourDrawing: 'Your drawing',
			readsAs: 'The network reads this as {d} ({p} %).',
			probs: 'Probabilities of the ten classes',
			probRow: 'Digit {d}: {p} %',
			wrongTitle: 'Test digits it gets wrong',
			wrongNone: 'None: all 120 test digits are right.',
			wrongCount:
				'{n} of 120 test digits are wrong (up to 12 shown). Pick one to load it onto the pad.',
			trueRead: 'true {t}, read {p}',
			loadOne: 'Test digit {i}: true {t}, read as {p}. Load it onto the drawing pad.',
			you2: 'You'
		},
		de: {
			loading: 'Die Ziffern werden geladen …',
			exScanned: 'Wie gescannt',
			exShifted: 'Verschobene Testziffern',
			scenarioScanned:
				'600 handgeschriebene Ziffern zu je 14×14 Pixeln: Das Netz lernt aus den ersten 480 und wird auf den letzten 120 bewertet.',
			scenarioShifted:
				'Dasselbe Netz, aber jede Testziffer ist um einen Pixel gerutscht: abwechselnd nach rechts, links, unten und oben. Die Trainingsziffern bleiben, wie sie sind, außer du nimmst verschobene Kopien dazu.',
			augment: 'Trainingsziffern',
			aug: { off: 'Wie gescannt (480)', on: '+ verschobene Kopien (2400)' },
			failed:
				'Der Hintergrund-Worker konnte nicht laufen, deshalb gibt es in diesem Browser kein Training.',
			you: 'Du wählst, wie trainiert wird',
			hidden: 'Versteckte Neuronen',
			optimizer: 'Optimierer',
			opt: { adam: 'Adam', sgd: 'SGD' },
			lr: 'Lernrate',
			batch: 'Batchgröße',
			batchFull: '480 (alle)',
			epochs: 'Epochen',
			alpha: 'L2-Strafe α',
			seed: 'Seed (zufälliger Start)',
			train: 'Trainieren',
			pause: 'Pause',
			resume: 'Weitermachen',
			again: 'Nochmal trainieren',
			reset: 'Zurück zum zufälligen Start',
			setup: 'Referenz-Setup',
			setupText:
				'{h} versteckte ReLU-Neuronen, Adam mit Lernrate {lr}, Batches zu {b}, {e} Epochen, α = {a}, Seed {s}. Die Batches folgen einer festen Reihenfolge, deshalb lässt sich der Lauf in Python exakt wiederholen.',
			playHint: 'Spiel ihn Epoche für Epoche ab oder zieh am Regler.',
			computing: 'Der Referenzlauf wird berechnet …',
			epoch: 'Epoche {e} von {n}',
			curves: 'Trainingskurven',
			lossChart:
				'Liniendiagramm des Trainings-Loss nach jeder Epoche, beginnend beim zufälligen Netz.',
			accChart:
				'Liniendiagramm der Genauigkeit auf den Trainingsziffern (gestrichelt) und auf den 120 Testziffern (durchgezogen) nach jeder Epoche.',
			lossTitle: 'Trainings-Loss',
			accTitle: 'Genauigkeit',
			epochAxis: 'Epoche',
			legTrain: 'Trainingsziffern ({n})',
			legTest: 'Testziffern (120)',
			legTestShifted: 'verschobene Testziffern (120)',
			legTestScanned: 'Testziffern wie gescannt',
			testScanned: 'wie gescannt',
			testAcc: 'Testgenauigkeit',
			algo: 'Referenz-Setup',
			trainAcc: 'Trainingsgenauigkeit',
			unitsTitle: 'Worauf die versteckten Neuronen achten',
			unitsText:
				'Jedes versteckte Neuron hat ein Gewicht pro Pixel. Als 14×14-Bild gezeichnet, regen blaue Pixel das Neuron an und orange Pixel hemmen es; volle Farbe heißt |w| ≥ {m}. Der Balken unter jedem Bild zeigt, wie stark das Neuron bei der Ziffer auf dem Zeichenfeld feuert. Wähl ein Neuron, um genauer hinzusehen.',
			unit: 'Neuron {n}',
			unitDesc: 'Verstecktes Neuron {n}, Aktivierung {a}',
			weightsOf: 'Gewichte von Neuron {n}',
			contrib: 'Seine Eingabe: Gewicht × Pixel',
			cellW: 'Zeile {r}, Spalte {c}: Gewicht {sign}{v}',
			cellC: 'Zeile {r}, Spalte {c}: Beitrag {sign}{v}',
			detail:
				'z = {z} (Summe der Beiträge {s} plus Bias {b}), die Aktivierung ist also ReLU(z) = {a}.',
			drawTitle: 'Zeichne eine Ziffer',
			drawLabel: 'Zeichenfeld, 14 mal 14 Pixel',
			drawHint:
				'Mal mit Maus oder Finger; oder bewege dich mit den Pfeiltasten und schalte mit der Leertaste einen Pixel an oder aus.',
			cellName: 'Zeile {r}, Spalte {c}, Wert {v} von 16',
			paint: 'Malen',
			erase: 'Radieren',
			tool: 'Stift',
			clear: 'Leeren',
			prev: 'Vorherige Testziffer',
			next: 'Nächste Testziffer',
			testImage: 'Testziffer {i} von 120, richtig ist {l}',
			testImageShifted:
				'Testziffer {i} von 120, richtig ist {l}, um einen Pixel nach {dir} verschoben',
			dir: { right: 'rechts', left: 'links', down: 'unten', up: 'oben' },
			yourDrawing: 'Deine Zeichnung',
			readsAs: 'Das Netz liest das als {d} ({p} %).',
			probs: 'Wahrscheinlichkeiten der zehn Klassen',
			probRow: 'Ziffer {d}: {p} %',
			wrongTitle: 'Testziffern, die es falsch liest',
			wrongNone: 'Keine: alle 120 Testziffern stimmen.',
			wrongCount:
				'{n} von 120 Testziffern sind falsch (bis zu 12 gezeigt). Wähl eine aus, um sie aufs Zeichenfeld zu laden.',
			trueRead: 'richtig {t}, gelesen {p}',
			loadOne: 'Testziffer {i}: richtig {t}, gelesen als {p}. Aufs Zeichenfeld laden.',
			you2: 'Du'
		}
	};

	const lang = $derived(currentLang());
	const L = $derived(text[lang]);
	const fill = (s: string, vars: Record<string, string | number>) =>
		s.replace(/\{(\w+)\}/g, (_, k) => String(vars[k]));
	const pct = (v: number, d = 1) => `${fmt(lang, v * 100, d)} %`;

	// --- data ---
	/** One training set: the 480 digits as scanned, or with four shifted copies (2400). */
	interface TrainSet {
		X: number[][];
		y: number[];
		Y: number[][];
	}
	interface Data {
		pixels: number[][];
		train: { off: TrainSet; on: TrainSet };
		/** The 120 test digits' pixels (0–16) as scanned [0] and shifted [1]. */
		testPixels: [number[][], number[][]];
		Xte: [number[][], number[][]];
		yte: number[];
	}
	let data = $state.raw<Data | null>(null);
	$effect(() => {
		loadDigits().then((d) => {
			const pixels = d.map((x) => x.pixels);
			const scale = (rows: number[][]) => rows.map((p) => p.map((v) => v / 16));
			const y = d.map((x) => x.label);
			const ytr = y.slice(0, N_TRAIN);
			const yAug = Array.from({ length: 5 }, () => ytr).flat();
			const testPixels: [number[][], number[][]] = [
				pixels.slice(N_TRAIN),
				shiftTestSet(pixels.slice(N_TRAIN))
			];
			data = {
				pixels,
				train: {
					off: { X: scale(pixels.slice(0, N_TRAIN)), y: ytr, Y: targetRows('softmax', ytr, 10) },
					on: {
						X: scale(augment(pixels.slice(0, N_TRAIN))),
						y: yAug,
						Y: targetRows('softmax', yAug, 10)
					}
				},
				testPixels,
				Xte: [scale(testPixels[0]), scale(testPixels[1])],
				yte: y.slice(N_TRAIN)
			};
			pad = [...testPixels[exIdx][0]];
		});
	});

	/** A network after some epochs, scored on its training set and on both test sets. */
	interface Snap {
		net: Mlp;
		loss: number;
		tr: number;
		/** Test accuracy on the digits as scanned [0] and shifted [1]. */
		te: number[];
	}
	function snap(net: Mlp, set: TrainSet, d: Data): Snap {
		return {
			net,
			loss: mlpLoss(net, set.X, set.Y),
			tr: mlpAccuracy(net, set.X, set.y),
			te: d.Xte.map((X) => mlpAccuracy(net, X, d.yte))
		};
	}
	const startNet = (hidden: number, seed: number) =>
		initMlp([DIGIT_PIXELS, hidden, 10], 'relu', 'softmax', createRng(seed));

	// --- the example ---
	let example = $state<'scanned' | 'shifted'>('scanned');
	const exIdx = $derived(example === 'shifted' ? 1 : 0);

	// --- your choices ---
	let mode = $state<'manual' | 'model'>('manual');
	let hiddenS = $state<'4' | '16' | '32'>('16');
	let optimizer = $state<'adam' | 'sgd'>('adam');
	let lrIdx = $state({ adam: 2, sgd: 4 });
	let batchS = $state<'8' | '32' | '480'>('32');
	let epochs = $state(30);
	let alphaS = $state<'0' | '0.0001' | '0.01' | '0.1' | '1'>('0.0001');
	let seed = $state(1);
	let augS = $state<'off' | 'on'>('off');
	const cfg = $derived({
		example,
		augment: example === 'shifted' ? augS : ('off' as const),
		hidden: Number(hiddenS),
		optimizer,
		learningRate: LRS[lrIdx[optimizer]],
		batchSize: Number(batchS),
		epochs,
		alpha: Number(alphaS),
		seed
	});

	// --- your run: one epoch per request to a Web Worker (2400 digits take ~60–110 ms an epoch) ---
	let you = $state.raw<Snap[] | null>(null);
	let training = $state(false);
	let failed = $state(false);
	let worker: Worker | null = null;
	/** A step request is on its way; its answer continues the run, so resuming must not send another. */
	let pending = false;
	const youSet = $derived(data ? data.train[cfg.augment] : null);
	const youStart = $derived(
		data && youSet ? snap(startNet(cfg.hidden, cfg.seed), youSet, data) : null
	);
	const youSteps = $derived(you ?? (youStart ? [youStart] : []));
	const youEpoch = $derived(youSteps.length - 1);

	function stopTraining() {
		training = false;
	}
	function requestStep() {
		pending = true;
		worker?.postMessage({ type: 'step' } satisfies TrainRequest);
	}
	function onEpoch(m: TrainMessage) {
		pending = false;
		you = [...(you ?? []), { net: m.net, loss: m.loss, tr: m.tr, te: m.te }];
		if (m.epoch >= cfg.epochs) training = false;
		else if (training) requestStep();
	}
	function launch(): boolean {
		if (!data || !youSet || !youStart) return false;
		worker?.terminate();
		try {
			worker = new Worker(new URL('./train.worker.ts', import.meta.url), { type: 'module' });
		} catch {
			failed = true;
			return false;
		}
		worker.onmessage = (e: MessageEvent<TrainMessage>) => onEpoch(e.data);
		worker.onerror = () => {
			failed = true;
			training = false;
		};
		pending = false;
		worker.postMessage({
			type: 'init',
			start: youStart.net,
			X: youSet.X,
			Y: youSet.Y,
			y: youSet.y,
			tests: data.Xte.map((X) => ({ X, y: data!.yte })),
			opts: {
				optimizer: cfg.optimizer,
				learningRate: cfg.learningRate,
				batchSize: cfg.batchSize,
				alpha: cfg.alpha
			}
		} satisfies TrainRequest);
		return true;
	}
	function train() {
		if (!youStart) return;
		if (!worker || youEpoch >= cfg.epochs) {
			if (!launch()) return;
			you = [youStart];
		}
		training = true;
		if (!pending) requestStep();
	}
	function resetYou() {
		stopTraining();
		worker?.terminate();
		worker = null;
		pending = false;
		you = null;
	}
	// Any change of a choice (or of the example) throws the current run away.
	$effect(() => {
		void JSON.stringify(cfg);
		untrack(resetYou);
	});
	$effect(() => () => {
		worker?.terminate();
		stepper.pause();
	});

	// --- the algorithm's reference run, computed in small chunks after the digits have loaded ---
	const stepper = new Stepper({ interval: 120 });
	let ref = $state.raw<{ steps: Snap[]; done: boolean }>({ steps: [], done: false });
	$effect(() => {
		const d = data;
		if (!d) return;
		const start = startNet(REF.hidden, REF.seed);
		const set = d.train.off;
		const tr = createTrainer(start, set.X, set.Y, {
			optimizer: { kind: REF.optimizer, learningRate: REF.learningRate },
			batchSize: REF.batchSize,
			alpha: REF.alpha
		});
		const steps = [snap(start, set, d)];
		ref = { steps, done: false };
		let id = 0;
		const tick = () => {
			steps.push(snap(tr.step(), set, d)); // one epoch (~30 ms) per frame
			const done = tr.epoch >= REF.epochs;
			ref = { steps: [...steps], done };
			if (done) stepper.load(steps.length, { play: false });
			else id = requestAnimationFrame(tick);
		};
		id = requestAnimationFrame(tick);
		return () => cancelAnimationFrame(id);
	});
	const refFinal = $derived(ref.done ? ref.steps[ref.steps.length - 1] : null);
	function runReference() {
		stepper.load(ref.steps.length);
	}
	function setExample(next: 'scanned' | 'shifted') {
		if (next === example || !data) return;
		stepper.pause();
		if (ref.done) stepper.load(ref.steps.length, { play: false });
		example = next;
		const ex = next === 'shifted' ? 1 : 0;
		if (testIdx !== null) pad = [...data.testPixels[ex][testIdx]];
	}
	const exampleOptions = $derived([
		{ value: 'scanned' as const, label: L.exScanned },
		{ value: 'shifted' as const, label: L.exShifted }
	]);
	const augOptions = $derived([
		{ value: 'off' as const, label: L.aug.off },
		{ value: 'on' as const, label: L.aug.on }
	]);

	// --- what is shown ---
	const showingAlgo = $derived(mode === 'model');
	const steps = $derived.by(() => {
		if (showingAlgo) return ref.steps.slice(0, Math.min(stepper.index, ref.steps.length - 1) + 1);
		return youSteps;
	});
	const now = $derived(steps[steps.length - 1] ?? null);
	const epochNow = $derived(steps.length - 1);
	const epochsTotal = $derived(showingAlgo ? REF.epochs : cfg.epochs);
	const accent = $derived(showingAlgo ? 'var(--series-2)' : 'var(--series-3)');

	// --- the drawing pad ---
	let pad = $state<number[]>(Array(DIGIT_PIXELS).fill(0));
	let testIdx = $state<number | null>(0);
	let tool = $state<'paint' | 'erase'>('paint');
	function onDraw(next: number[]) {
		pad = next;
		testIdx = null;
	}
	function loadTest(i: number) {
		if (!data) return;
		const n = data.Xte.length;
		testIdx = ((i % n) + n) % n;
		pad = [...data.testPixels[exIdx][testIdx]];
	}
	const passed = $derived(
		now
			? forward(
					now.net,
					pad.map((v) => v / 16)
				)
			: null
	);
	const probs = $derived(passed ? passed.a[2] : Array(10).fill(0));
	const hiddenAct = $derived(passed ? passed.a[1] : []);
	const best = $derived(probs.indexOf(Math.max(...probs)));

	// --- hidden units ---
	let selUnit = $state(0);
	const nHidden = $derived(now ? now.net.layers[0].b.length : 0);
	const sel = $derived(Math.min(selUnit, Math.max(0, nHidden - 1)));
	const W1 = $derived(now ? now.net.layers[0].W : []);
	const unitW = (j: number) => W1.map((row) => row[j]);
	const wMax = $derived(Math.max(1e-9, ...W1.flat().map(Math.abs)));
	const actMax = $derived(Math.max(1e-9, ...hiddenAct));
	const contrib = $derived(unitW(sel).map((w, i) => w * (pad[i] / 16)));
	const cMax = $derived(Math.max(1e-9, ...contrib.map(Math.abs)));
	const zSel = $derived(now ? now.net.layers[0].b[sel] + contrib.reduce((a, b) => a + b, 0) : 0);
	const f2 = (v: number) => fmt(lang, v, 2);
	const signOf = (v: number) => (v >= 0 ? '+' : '−');

	// --- misclassified test digits ---
	const wrong = $derived.by(() => {
		if (!now || !data) return [];
		const out: { i: number; truth: number; read: number }[] = [];
		data.Xte[exIdx].forEach((x, i) => {
			const read = predictClass(now.net, x);
			if (read !== data!.yte[i]) out.push({ i, truth: data!.yte[i], read });
		});
		return out;
	});

	// --- charts ---
	let boxWidth = $state(0);
	const chartHeight = 190;
	const chartMargin = { top: 8, right: 12, bottom: 34, left: 48 };
	const lossTop = $derived(
		Math.max(2.5, ...steps.map((s) => s.loss), ...(youStart ? [youStart.loss] : [])) * 1.02
	);
	const trainCount = $derived(showingAlgo ? N_TRAIN : (youSet?.y.length ?? N_TRAIN));
	const legendItems = $derived([
		{ label: example === 'shifted' ? L.legTestShifted : L.legTest, color: accent },
		{ label: fill(L.legTrain, { n: trainCount }), color: accent, dashed: true },
		...(example === 'shifted' ? [{ label: L.legTestScanned, color: 'var(--ink-2)' }] : [])
	]);

	const modeOptions = $derived([
		{ value: 'manual' as const, label: t(lang, 'fit.manual') },
		{ value: 'model' as const, label: t(lang, 'fit.model') }
	]);
	const hiddenOptions = [
		{ value: '4' as const, label: '4' },
		{ value: '16' as const, label: '16' },
		{ value: '32' as const, label: '32' }
	];
	const optOptions = $derived([
		{ value: 'adam' as const, label: L.opt.adam },
		{ value: 'sgd' as const, label: L.opt.sgd }
	]);
	const batchOptions = $derived([
		{ value: '8' as const, label: '8' },
		{ value: '32' as const, label: '32' },
		{ value: '480' as const, label: L.batchFull }
	]);
	const alphaOptions = [
		{ value: '0' as const, label: '0' },
		{ value: '0.0001' as const, label: '10⁻⁴' },
		{ value: '0.01' as const, label: '10⁻²' },
		{ value: '0.1' as const, label: '10⁻¹' },
		{ value: '1' as const, label: '1' }
	];
	const toolOptions = $derived([
		{ value: 'paint' as const, label: L.paint },
		{ value: 'erase' as const, label: L.erase }
	]);
	const lrLabel = $derived(fmt(lang, LRS[lrIdx[optimizer]], 3));

	const pyParams = $derived(
		showingAlgo
			? { ...REF, drawing: pad, example }
			: {
					hidden: cfg.hidden,
					optimizer: cfg.optimizer,
					learningRate: cfg.learningRate,
					batchSize: cfg.batchSize,
					epochs: cfg.epochs,
					alpha: cfg.alpha,
					seed: cfg.seed,
					drawing: pad,
					example,
					augment: cfg.augment === 'on'
				}
	);
</script>

{#snippet digit(px: readonly number[], size: number)}
	<svg
		width={size}
		height={size}
		viewBox="0 0 {DIGIT_SIDE} {DIGIT_SIDE}"
		aria-hidden="true"
		class="digit"
	>
		<rect width={DIGIT_SIDE} height={DIGIT_SIDE} fill="var(--surface)" />
		{#each px as v, i (i)}
			{#if v > 0}
				<rect
					x={i % DIGIT_SIDE}
					y={Math.floor(i / DIGIT_SIDE)}
					width="1.02"
					height="1.02"
					fill="var(--ink)"
					fill-opacity={v / 16}
				/>
			{/if}
		{/each}
	</svg>
{/snippet}

<div class="panel sim">
	{#if !data || !now}
		<p class="note" role="status">{L.loading}</p>
	{:else}
		<div class="example">
			<div class="field">
				<span class="label">{t(lang, 'fit.example')}</span>
				<SegmentedControl
					label={t(lang, 'fit.example')}
					options={exampleOptions}
					bind:value={() => example, setExample}
				/>
			</div>
			<p class="note scenario">
				{example === 'shifted' ? L.scenarioShifted : L.scenarioScanned}
			</p>
		</div>
		<div class="topbar">
			<div class="field">
				<span class="label">{t(lang, 'fit.mode')}</span>
				<SegmentedControl label={t(lang, 'fit.mode')} options={modeOptions} bind:value={mode} />
			</div>
		</div>

		{#if mode === 'manual'}
			<h3>{L.you}</h3>
			<div class="controls">
				{#if example === 'shifted'}
					<div class="field">
						<span class="label">{L.augment}</span>
						<SegmentedControl label={L.augment} options={augOptions} bind:value={augS} />
					</div>
				{/if}
				<div class="field">
					<span class="label">{L.hidden}</span>
					<SegmentedControl label={L.hidden} options={hiddenOptions} bind:value={hiddenS} />
				</div>
				<div class="field">
					<span class="label">{L.optimizer}</span>
					<SegmentedControl label={L.optimizer} options={optOptions} bind:value={optimizer} />
				</div>
				<div class="field">
					<span class="label">{L.batch}</span>
					<SegmentedControl label={L.batch} options={batchOptions} bind:value={batchS} />
				</div>
				<div class="field">
					<span class="label">{L.alpha}</span>
					<SegmentedControl label={L.alpha} options={alphaOptions} bind:value={alphaS} />
				</div>
				<div class="slider">
					<Slider
						label={L.lr}
						bind:value={lrIdx[optimizer]}
						min={0}
						max={LRS.length - 1}
						step={1}
						format={() => lrLabel}
					/>
				</div>
				<div class="slider">
					<Slider label={L.epochs} bind:value={epochs} min={10} max={100} step={10} />
				</div>
				<div class="slider seedbox">
					<NumberInput label={L.seed} bind:value={seed} min={0} max={9999} step={1} />
				</div>
			</div>
			<div class="buttons">
				{#if training}
					<Button variant="primary" onclick={stopTraining}>{L.pause}</Button>
				{:else}
					<Button variant="primary" onclick={train}>
						{epochNow === 0 ? L.train : epochNow >= cfg.epochs ? L.again : L.resume}
					</Button>
				{/if}
				<Button onclick={resetYou} disabled={epochNow === 0}>{L.reset}</Button>
			</div>
			{#if failed}
				<p class="note" role="alert">{L.failed}</p>
			{/if}
		{:else}
			<h3>{L.setup}</h3>
			<p class="note">
				{fill(L.setupText, {
					h: REF.hidden,
					lr: fmt(lang, REF.learningRate, 2),
					b: REF.batchSize,
					e: REF.epochs,
					a: fmt(lang, REF.alpha, 0),
					s: REF.seed
				})}
			</p>
			<div class="buttons">
				<Button variant="primary" onclick={runReference} disabled={!ref.done}>
					{t(lang, 'fit.run')}
				</Button>
			</div>
			<PlayControls {stepper} />
			<p class="note">{ref.done ? L.playHint : L.computing}</p>
		{/if}

		<p class="status tabular" role="status">
			{fill(L.epoch, { e: epochNow, n: epochsTotal })} ·
			{L.trainAcc}: {pct(now.tr)} · {L.testAcc}: {pct(now.te[exIdx])}{example === 'shifted'
				? ` (${L.testScanned}: ${pct(now.te[0])})`
				: ''}
		</p>

		<div class="charts">
			<div class="plot" bind:clientWidth={boxWidth}>
				<h3>{L.lossTitle}</h3>
				<Chart label={L.lossChart} height={chartHeight} margin={chartMargin}>
					{#snippet children({ innerWidth, innerHeight })}
						{@const sx = scaleLinear().domain([0, epochsTotal]).range([0, innerWidth])}
						{@const sy = scaleLinear().domain([0, lossTop]).range([innerHeight, 0])}
						<AxisY scale={sy} {innerWidth} ticks={4} format={(v) => fmt(lang, v, 1)} grid />
						<AxisX scale={sx} {innerHeight} ticks={5} label={L.epochAxis} />
						<Line
							points={steps.map((s, i) => ({ x: i, y: s.loss }))}
							xScale={sx}
							yScale={sy}
							color={accent}
						/>
					{/snippet}
				</Chart>
			</div>
			<div class="plot">
				<h3>{L.accTitle}</h3>
				<Chart label={L.accChart} height={chartHeight} margin={chartMargin}>
					{#snippet children({ innerWidth, innerHeight })}
						{@const sx = scaleLinear().domain([0, epochsTotal]).range([0, innerWidth])}
						{@const sy = scaleLinear().domain([0, 1]).range([innerHeight, 0])}
						<AxisY scale={sy} {innerWidth} ticks={5} format={(v) => pct(v, 0)} grid />
						<AxisX scale={sx} {innerHeight} ticks={5} label={L.epochAxis} />
						{#if example === 'shifted'}
							<Line
								points={steps.map((s, i) => ({ x: i, y: s.te[0] }))}
								xScale={sx}
								yScale={sy}
								color="var(--ink-2)"
								width={1.4}
							/>
						{/if}
						<Line
							points={steps.map((s, i) => ({ x: i, y: s.tr }))}
							xScale={sx}
							yScale={sy}
							color={accent}
							width={1.8}
							dashed
						/>
						<Line
							points={steps.map((s, i) => ({ x: i, y: s.te[exIdx] }))}
							xScale={sx}
							yScale={sy}
							color={accent}
						/>
					{/snippet}
				</Chart>
				<Legend items={legendItems} />
			</div>
		</div>

		<div class="board">
			<Scoreboard
				metric={L.testAcc}
				yours={now.te[exIdx]}
				yoursLabel={showingAlgo ? t(lang, 'fit.current') : undefined}
				yoursColor={showingAlgo ? 'var(--series-2)' : undefined}
				best={refFinal ? refFinal.te[exIdx] : null}
				bestLabel={L.algo}
				format={(v) => pct(v)}
				higherIsBetter
				matchedText={showingAlgo ? '' : undefined}
				showGap={!showingAlgo}
			/>
		</div>

		<div class="units">
			<h3>{L.unitsTitle}</h3>
			<p class="note">{fill(L.unitsText, { m: fmt(lang, wMax, 2) })}</p>
			<div class="unitgrid" role="group" aria-label={L.unitsTitle}>
				{#each Array.from({ length: nHidden }, (_, i) => i) as j (j)}
					<button
						type="button"
						class="unit"
						class:on={j === sel}
						aria-pressed={j === sel}
						aria-label={fill(L.unitDesc, { n: j + 1, a: f2(hiddenAct[j] ?? 0) })}
						onclick={() => (selUnit = j)}
					>
						<HeatMap
							values={unitW(j)}
							max={wMax}
							size={nHidden > 16 ? 50 : 64}
							describe={(r, c, v) =>
								fill(L.cellW, { r, c, sign: signOf(v), v: fmt(lang, Math.abs(v), 3) })}
						/>
						<span class="bar"
							><span style="width: {(100 * (hiddenAct[j] ?? 0)) / actMax}%"></span></span
						>
						<span class="n">{j + 1}</span>
					</button>
				{/each}
			</div>
			<div class="detail">
				<div>
					<span class="label">{fill(L.weightsOf, { n: sel + 1 })}</span>
					<HeatMap
						values={unitW(sel)}
						max={wMax}
						size={120}
						describe={(r, c, v) =>
							fill(L.cellW, { r, c, sign: signOf(v), v: fmt(lang, Math.abs(v), 3) })}
					/>
				</div>
				<div>
					<span class="label">{L.contrib}</span>
					<HeatMap
						values={contrib}
						max={cMax}
						size={120}
						describe={(r, c, v) =>
							fill(L.cellC, { r, c, sign: signOf(v), v: fmt(lang, Math.abs(v), 3) })}
					/>
				</div>
				<p class="note tabular">
					{fill(L.detail, {
						z: f2(zSel),
						s: f2(contrib.reduce((a, b) => a + b, 0)),
						b: f2(now.net.layers[0].b[sel]),
						a: f2(Math.max(0, zSel))
					})}
				</p>
			</div>
		</div>

		<div class="draw">
			<div class="padbox">
				<h3>{L.drawTitle}</h3>
				<DrawPad
					pixels={pad}
					onchange={onDraw}
					erase={tool === 'erase'}
					label={L.drawLabel}
					hint={L.drawHint}
					cellName={(r, c, v) => fill(L.cellName, { r, c, v })}
				/>
				<div class="buttons">
					<SegmentedControl label={L.tool} options={toolOptions} bind:value={tool} />
					<Button
						onclick={() => {
							pad = Array(DIGIT_PIXELS).fill(0);
							testIdx = null;
						}}>{L.clear}</Button
					>
				</div>
				<div class="buttons">
					<Button onclick={() => loadTest((testIdx ?? -1) - 1)} aria-label={L.prev}>←</Button>
					<Button onclick={() => loadTest((testIdx ?? -1) + 1)} aria-label={L.next}>→</Button>
				</div>
				<p class="note tabular">
					{testIdx === null
						? L.yourDrawing
						: example === 'shifted'
							? fill(L.testImageShifted, {
									i: testIdx + 1,
									l: data.yte[testIdx],
									dir: L.dir[DIRECTIONS[testIdx % 4]]
								})
							: fill(L.testImage, { i: testIdx + 1, l: data.yte[testIdx] })}
				</p>
			</div>
			<div class="probbox">
				<h3>{L.probs}</h3>
				<p class="note" role="status">
					{fill(L.readsAs, { d: best, p: fmt(lang, 100 * probs[best], 1) })}
				</p>
				<ul class="probs">
					{#each probs as p, d (d)}
						<li
							class:top={d === best}
							aria-label={fill(L.probRow, { d, p: fmt(lang, 100 * p, 1) })}
						>
							<span class="d">{d}</span>
							<span class="track"
								><span
									class="fillbar"
									style="width: {100 * p}%; background: {d === best ? accent : 'var(--series-1)'}"
								></span></span
							>
							<span class="pc tabular">{fmt(lang, 100 * p, 1)} %</span>
						</li>
					{/each}
				</ul>
			</div>
		</div>

		<div class="wrong">
			<h3>{L.wrongTitle}</h3>
			<p class="note">
				{wrong.length === 0 ? L.wrongNone : fill(L.wrongCount, { n: wrong.length })}
			</p>
			<ul class="strip">
				{#each wrong.slice(0, 12) as w (w.i)}
					<li>
						<button
							type="button"
							onclick={() => loadTest(w.i)}
							aria-label={fill(L.loadOne, { i: w.i + 1, t: w.truth, p: w.read })}
						>
							{@render digit(data.testPixels[exIdx][w.i], 56)}
							<span class="cap tabular">{fill(L.trueRead, { t: w.truth, p: w.read })}</span>
						</button>
					</li>
				{/each}
			</ul>
		</div>
	{/if}
</div>

<PythonPanel code={python(pyParams)} />

<style>
	.sim {
		margin: 1.5rem 0;
		display: grid;
		gap: 1rem;
	}
	h3 {
		margin: 0;
		font-size: 0.95rem;
	}
	.example {
		display: flex;
		flex-wrap: wrap;
		gap: 0.5rem 1.5rem;
		align-items: end;
	}
	.scenario {
		flex: 1 1 280px;
		max-width: 60ch;
	}
	.topbar,
	.controls {
		display: flex;
		flex-wrap: wrap;
		gap: 0.75rem 1.5rem;
		align-items: end;
	}
	.slider {
		min-width: 180px;
		flex: 1 1 180px;
	}
	.seedbox {
		flex: 0 0 130px;
		min-width: 130px;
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
	.note {
		font-size: 0.85rem;
		color: var(--ink-2);
		margin: 0;
	}
	.status {
		margin: 0;
		font-size: 0.9rem;
	}
	.buttons {
		display: flex;
		flex-wrap: wrap;
		gap: 0.4rem;
		align-items: center;
	}
	.charts {
		display: grid;
		grid-template-columns: repeat(2, minmax(0, 1fr));
		gap: 1rem 1.5rem;
		align-items: start;
	}
	.plot {
		min-width: 0;
		display: grid;
		gap: 0.25rem;
	}
	.board {
		background: var(--surface-2);
		border-radius: 8px;
		padding: 0.8rem 1rem;
	}
	.units {
		display: grid;
		gap: 0.5rem;
	}
	.unitgrid {
		display: flex;
		flex-wrap: wrap;
		gap: 0.4rem;
	}
	.unit {
		display: grid;
		gap: 3px;
		justify-items: center;
		padding: 4px;
		border-radius: 6px;
		border: 2px solid transparent;
		background: var(--surface-2);
		color: var(--ink);
		cursor: pointer;
		font: inherit;
	}
	.unit.on {
		border-color: var(--ink);
	}
	.unit .bar {
		display: block;
		width: 100%;
		height: 5px;
		background: var(--surface);
		border-radius: 2px;
		overflow: hidden;
	}
	.unit .bar span {
		display: block;
		height: 100%;
		background: var(--ink-2);
	}
	.unit .n {
		font-size: 0.75rem;
		color: var(--ink-2);
	}
	.detail {
		display: flex;
		flex-wrap: wrap;
		gap: 0.75rem 1.5rem;
		align-items: end;
	}
	.detail > div {
		display: grid;
		gap: 0.25rem;
	}
	.detail p {
		flex: 1 1 220px;
	}
	.draw {
		display: grid;
		grid-template-columns: minmax(0, 260px) minmax(0, 1fr);
		gap: 1rem 2rem;
		align-items: start;
	}
	.padbox {
		display: grid;
		gap: 0.5rem;
		justify-items: start;
	}
	.probbox {
		display: grid;
		gap: 0.4rem;
	}
	.probs {
		list-style: none;
		margin: 0;
		padding: 0;
		display: grid;
		gap: 3px;
	}
	.probs li {
		display: grid;
		grid-template-columns: 1.2rem 1fr 4.2rem;
		gap: 0.5rem;
		align-items: center;
		font-size: 0.85rem;
	}
	.probs .top .d,
	.probs .top .pc {
		font-weight: 700;
	}
	.probs .d {
		text-align: right;
	}
	.probs .pc {
		text-align: right;
		color: var(--ink-2);
	}
	.probs .top .pc {
		color: var(--ink);
	}
	.track {
		display: block;
		height: 12px;
		background: var(--surface-2);
		border-radius: 3px;
		overflow: hidden;
	}
	.fillbar {
		display: block;
		height: 100%;
		min-width: 1px;
	}
	.wrong {
		display: grid;
		gap: 0.5rem;
	}
	.strip {
		list-style: none;
		margin: 0;
		padding: 0;
		display: flex;
		flex-wrap: wrap;
		gap: 0.5rem;
	}
	.strip button {
		display: grid;
		gap: 2px;
		justify-items: center;
		padding: 4px;
		border: 1px solid var(--border);
		border-radius: 6px;
		background: var(--surface-2);
		color: var(--ink);
		cursor: pointer;
		font: inherit;
	}
	.cap {
		font-size: 0.72rem;
		color: var(--ink-2);
	}
	.digit {
		display: block;
		border: 1px solid var(--axis);
	}
	@media (max-width: 720px) {
		.charts,
		.draw {
			grid-template-columns: minmax(0, 1fr);
		}
	}
</style>

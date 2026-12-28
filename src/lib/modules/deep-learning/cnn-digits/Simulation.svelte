<script lang="ts">
	import { scaleLinear } from 'd3';
	import { currentLang, fmt, t } from '#lib/i18n/index.ts';
	import { DIGIT_PIXELS, DIGIT_SIDE, loadDigits } from '#lib/data/digits.ts';
	import type { Grid } from '#lib/ml/conv.ts';
	import { forwardBatch, predictDeep, type DeepNet } from '#lib/ml/deep.ts';
	import Chart from '#lib/viz/Chart.svelte';
	import AxisX from '#lib/viz/AxisX.svelte';
	import AxisY from '#lib/viz/AxisY.svelte';
	import Line from '#lib/viz/Line.svelte';
	import Legend from '#lib/viz/Legend.svelte';
	import Button from '#lib/ui/Button.svelte';
	import SegmentedControl from '#lib/ui/SegmentedControl.svelte';
	import Scoreboard from '#lib/ui/Scoreboard.svelte';
	import PythonPanel from '#lib/python/PythonPanel.svelte';
	import Heatmap from './Heatmap.svelte';
	import KernelEditor from './KernelEditor.svelte';
	import DrawPad from '#lib/ui/DrawPad.svelte';
	import { python } from './python.ts';
	import {
		EDGE_KERNELS,
		EPOCHS,
		FILTERS_1,
		FILTERS_2,
		N_TRAIN,
		firstConv,
		prepareData,
		secondConv,
		startNet,
		toKernel,
		withKernels,
		type DigitData,
		type EpochPoint,
		type Kernel
	} from './setup.ts';
	import type { TrainMessage, TrainRequest } from './train.worker.ts';

	const PRESETS: { id: string; kernel: number[] }[] = [
		{ id: 'vertical', kernel: [-1, 0, 1, -1, 0, 1, -1, 0, 1] },
		{ id: 'horizontal', kernel: [-1, -1, -1, 0, 0, 0, 1, 1, 1] },
		{ id: 'diagonal', kernel: EDGE_KERNELS[2] },
		{ id: 'anti', kernel: EDGE_KERNELS[3] },
		{ id: 'blur', kernel: Array(9).fill(0.1111) },
		{ id: 'centre', kernel: [-0.125, -0.125, -0.125, -0.125, 1, -0.125, -0.125, -0.125, -0.125] },
		{ id: 'zero', kernel: Array(9).fill(0) },
		{ id: 'identity', kernel: [0, 0, 0, 0, 1, 0, 0, 0, 0] }
	];

	const text = {
		en: {
			loading: 'Loading the digits …',
			youTitle: 'You design the first layer',
			youText:
				'Four 3×3 kernels slide over the 14×14 picture. Edit the numbers or load a preset. When you press the button, these four kernels (bias 0) stay fixed and the rest of the network, a second convolution and the dense layer, learns around them for 20 epochs.',
			filter: 'Filter {n}',
			kernelLabel: 'Kernel of filter {n}',
			cellName: 'Filter {n}, kernel row {r}, column {c}',
			presetLabel: 'Preset for filter {n}',
			presetPick: 'Preset …',
			preset: {
				vertical: 'Vertical edge',
				horizontal: 'Horizontal edge',
				diagonal: 'Diagonal',
				anti: 'Anti-diagonal',
				blur: 'Blur (mean)',
				centre: 'Centre-surround',
				zero: 'Zero',
				identity: 'Identity'
			},
			train: 'Train the rest',
			trainAgain: 'Train again',
			stop: 'Stop',
			edgeReset: 'Back to the four edge kernels',
			notTrained: 'Not trained yet. Editing a kernel throws a finished run away.',
			youRunning: 'Training with your first layer: epoch {e} of {n} …',
			youDone: 'Your net after epoch {e}: test accuracy {a}, test loss {l}.',
			failed: 'The background worker could not run, so there is no training in this browser.',
			algoTitle: 'The algorithm learns every layer',
			algoText:
				'The same network, the same random start and the same 20 epochs, but nothing is fixed: the first-layer kernels are learned too. This run starts by itself in the background a moment after the page has loaded, so the scoreboard already has a target when you train yours.',
			algoWaiting: 'The learned run starts in a moment …',
			algoRunning: 'Learning every layer: epoch {e} of {n} …',
			algoDone: 'Learned net after epoch {e}: test accuracy {a}, test loss {l}.',
			kernels1: 'Layer 1: the four kernels it found',
			kernels2:
				'Layer 2: eight filters, each with one 3×3 kernel for each of the four maps coming in',
			kernelsNote:
				'Orange is positive, blue negative, no colour zero; full colour means |w| ≥ {m}. The numbers in layer 1 are the weights.',
			k1Label: 'Learned kernel {n} of layer 1',
			k2Label: 'Layer 2, filter {o}, kernel for incoming map {c}',
			kCell: 'Row {r}, column {c}: weight {v}',
			accChart:
				'Line chart of the accuracy on the 120 test digits after each epoch, for your first layer and for the learned net.',
			lossChart:
				'Line chart of the loss on the training digits (dashed) and the test digits (solid) after each epoch, for your first layer and for the learned net.',
			accTitle: 'Test accuracy',
			lossTitle: 'Loss',
			epochAxis: 'epoch',
			legYoursTest: 'your first layer, test',
			legYoursTrain: 'your first layer, training',
			legLearnedTest: 'learned, test',
			legLearnedTrain: 'learned, training',
			board: 'Test accuracy',
			yoursLabel: 'Your first layer',
			yoursLabelAt: 'Your first layer (epoch {e})',
			learnedLabel: 'Learned net',
			boardWait: 'Train your first layer to compare it with the learned net.',
			lossNote: 'Test loss after epoch {n}: yours {y}, learned {l}.',
			lossNoteLearning: 'Test loss after epoch {n}: yours {y}; the learned net is still running.',
			seeTitle: 'What the layers see',
			seeText:
				'Each row is one stage of the net named below, for the digit on the pad. Darker means a stronger response; the strongest value in a row gets full ink. The ten bars at the end are the probabilities of the classes.',
			netYouStart: 'Net shown: your kernels in layer 1, the random start in the rest.',
			netYou: 'Net shown: your first layer, trained to epoch {e}.',
			netAlgoStart: 'Net shown: the random start (the learned run has not reported yet).',
			netAlgo: 'Net shown: the learned net after epoch {e}.',
			stage1: 'Layer 1: 4 maps after convolution and ReLU (14×14)',
			stage1p: 'After 2×2 max pooling (7×7)',
			stage2: 'Layer 2: 8 maps after convolution and ReLU (7×7)',
			stage2p: 'After pooling (3×3): these 72 numbers are all the dense layer gets to see',
			mapName: 'Map {n}, {stage}',
			cell: 'Row {r}, column {c}: {v}',
			drawLabel: 'Drawing pad, 14 by 14 pixels',
			drawHint:
				'Paint with mouse or finger; or move with the arrow keys and press Space to switch a pixel on or off.',
			padCell: 'Row {r}, column {c}, value {v} of 16',
			paint: 'Paint',
			erase: 'Erase',
			tool: 'Pen',
			clear: 'Clear',
			shift: 'Shift one pixel right',
			prev: 'Previous test digit',
			next: 'Next test digit',
			testImage: 'Test digit {i} of 120, true label {l}',
			yourDrawing: 'Your drawing',
			readsAs: 'The net reads this as {d} ({p} %).',
			probs: 'Probabilities of the ten classes',
			probRow: 'Digit {d}: {p} %',
			wrongTitle: 'Test digits it gets wrong',
			wrongNone: 'None: all 120 test digits are right.',
			wrongCount:
				'{n} of 120 test digits are wrong (up to 12 shown). Pick one to load it onto the pad.',
			trueRead: 'true {t}, read {p}',
			loadOne: 'Test digit {i}: true {t}, read as {p}. Load it onto the drawing pad.'
		},
		de: {
			loading: 'Die Ziffern werden geladen …',
			youTitle: 'Du entwirfst die erste Schicht',
			youText:
				'Vier 3×3-Kernel gleiten über das 14×14-Bild. Ändere die Zahlen oder lade eine Vorlage. Wenn du auf den Knopf drückst, bleiben diese vier Kernel (Bias 0) fest, und der Rest des Netzes, eine zweite Faltung und die dichte Schicht, lernt 20 Epochen lang um sie herum.',
			filter: 'Filter {n}',
			kernelLabel: 'Kernel von Filter {n}',
			cellName: 'Filter {n}, Kernel-Zeile {r}, Spalte {c}',
			presetLabel: 'Vorlage für Filter {n}',
			presetPick: 'Vorlage …',
			preset: {
				vertical: 'Senkrechte Kante',
				horizontal: 'Waagerechte Kante',
				diagonal: 'Diagonale',
				anti: 'Gegendiagonale',
				blur: 'Weichzeichnen (Mittelwert)',
				centre: 'Zentrum-Umfeld',
				zero: 'Null',
				identity: 'Identität'
			},
			train: 'Den Rest trainieren',
			trainAgain: 'Nochmal trainieren',
			stop: 'Stopp',
			edgeReset: 'Zurück zu den vier Kantenkerneln',
			notTrained: 'Noch nicht trainiert. Ein geänderter Kernel verwirft einen fertigen Lauf.',
			youRunning: 'Training mit deiner ersten Schicht: Epoche {e} von {n} …',
			youDone: 'Dein Netz nach Epoche {e}: Testgenauigkeit {a}, Test-Loss {l}.',
			failed:
				'Der Hintergrund-Worker konnte nicht laufen, deshalb gibt es in diesem Browser kein Training.',
			algoTitle: 'Der Algorithmus lernt jede Schicht',
			algoText:
				'Dasselbe Netz, derselbe zufällige Start und dieselben 20 Epochen, aber nichts ist festgelegt: Die Kernel der ersten Schicht werden mitgelernt. Dieser Lauf startet von selbst im Hintergrund, kurz nachdem die Seite geladen ist, damit die Wertung schon ein Ziel hat, wenn du deinen trainierst.',
			algoWaiting: 'Der Lauf des gelernten Netzes startet gleich …',
			algoRunning: 'Alle Schichten werden gelernt: Epoche {e} von {n} …',
			algoDone: 'Gelerntes Netz nach Epoche {e}: Testgenauigkeit {a}, Test-Loss {l}.',
			kernels1: 'Schicht 1: die vier gefundenen Kernel',
			kernels2:
				'Schicht 2: acht Filter, jeder mit einem 3×3-Kernel für jede der vier eingehenden Karten',
			kernelsNote:
				'Orange ist positiv, Blau negativ, ohne Farbe null; volle Farbe heißt |w| ≥ {m}. Die Zahlen in Schicht 1 sind die Gewichte.',
			k1Label: 'Gelernter Kernel {n} von Schicht 1',
			k2Label: 'Schicht 2, Filter {o}, Kernel für eingehende Karte {c}',
			kCell: 'Zeile {r}, Spalte {c}: Gewicht {v}',
			accChart:
				'Liniendiagramm der Genauigkeit auf den 120 Testziffern nach jeder Epoche, für deine erste Schicht und für das gelernte Netz.',
			lossChart:
				'Liniendiagramm des Loss auf den Trainingsziffern (gestrichelt) und den Testziffern (durchgezogen) nach jeder Epoche, für deine erste Schicht und für das gelernte Netz.',
			accTitle: 'Testgenauigkeit',
			lossTitle: 'Loss',
			epochAxis: 'Epoche',
			legYoursTest: 'deine erste Schicht, Test',
			legYoursTrain: 'deine erste Schicht, Training',
			legLearnedTest: 'gelernt, Test',
			legLearnedTrain: 'gelernt, Training',
			board: 'Testgenauigkeit',
			yoursLabel: 'Deine erste Schicht',
			yoursLabelAt: 'Deine erste Schicht (Epoche {e})',
			learnedLabel: 'Gelerntes Netz',
			boardWait: 'Trainiere deine erste Schicht, um sie mit dem gelernten Netz zu vergleichen.',
			lossNote: 'Test-Loss nach Epoche {n}: deiner {y}, gelernt {l}.',
			lossNoteLearning: 'Test-Loss nach Epoche {n}: deiner {y}; das gelernte Netz läuft noch.',
			seeTitle: 'Was die Schichten sehen',
			seeText:
				'Jede Zeile ist eine Stufe des unten genannten Netzes, für die Ziffer auf dem Zeichenfeld. Dunkler heißt stärkere Antwort; der stärkste Wert einer Zeile bekommt volle Tinte. Die zehn Balken am Ende sind die Wahrscheinlichkeiten der Klassen.',
			netYouStart: 'Gezeigtes Netz: deine Kernel in Schicht 1, der zufällige Start im Rest.',
			netYou: 'Gezeigtes Netz: deine erste Schicht, trainiert bis Epoche {e}.',
			netAlgoStart:
				'Gezeigtes Netz: der zufällige Start (der gelernte Lauf hat sich noch nicht gemeldet).',
			netAlgo: 'Gezeigtes Netz: das gelernte Netz nach Epoche {e}.',
			stage1: 'Schicht 1: 4 Karten nach Faltung und ReLU (14×14)',
			stage1p: 'Nach 2×2-Max-Pooling (7×7)',
			stage2: 'Schicht 2: 8 Karten nach Faltung und ReLU (7×7)',
			stage2p:
				'Nach dem Pooling (3×3): Diese 72 Zahlen sind alles, was die dichte Schicht zu sehen bekommt',
			mapName: 'Karte {n}, {stage}',
			cell: 'Zeile {r}, Spalte {c}: {v}',
			drawLabel: 'Zeichenfeld, 14 mal 14 Pixel',
			drawHint:
				'Mal mit Maus oder Finger; oder bewege dich mit den Pfeiltasten und schalte mit der Leertaste einen Pixel an oder aus.',
			padCell: 'Zeile {r}, Spalte {c}, Wert {v} von 16',
			paint: 'Malen',
			erase: 'Radieren',
			tool: 'Stift',
			clear: 'Leeren',
			shift: 'Ein Pixel nach rechts schieben',
			prev: 'Vorherige Testziffer',
			next: 'Nächste Testziffer',
			testImage: 'Testziffer {i} von 120, richtig ist {l}',
			yourDrawing: 'Deine Zeichnung',
			readsAs: 'Das Netz liest das als {d} ({p} %).',
			probs: 'Wahrscheinlichkeiten der zehn Klassen',
			probRow: 'Ziffer {d}: {p} %',
			wrongTitle: 'Testziffern, die es falsch liest',
			wrongNone: 'Keine: alle 120 Testziffern stimmen.',
			wrongCount:
				'{n} von 120 Testziffern sind falsch (bis zu 12 gezeigt). Wähl eine aus, um sie aufs Zeichenfeld zu laden.',
			trueRead: 'richtig {t}, gelesen {p}',
			loadOne: 'Testziffer {i}: richtig {t}, gelesen als {p}. Aufs Zeichenfeld laden.'
		}
	};

	const lang = $derived(currentLang());
	const L = $derived(text[lang]);
	const fill = (s: string, vars: Record<string, string | number>) =>
		s.replace(/\{(\w+)\}/g, (_, k) => String(vars[k]));
	const pct = (v: number, d = 1) => `${fmt(lang, v * 100, d)} %`;
	const f2 = (v: number) => fmt(lang, v, 2);
	const f3 = (v: number) => fmt(lang, v, 3);
	const roundK = (v: number) => Math.round(v * 1e4) / 1e4;

	// --- data ---
	let data = $state.raw<DigitData | null>(null);
	/** The raw digits, sent to the training workers (the data is bundled only once, with the page). */
	let rawDigits: TrainRequest['digits'] = [];
	$effect(() => {
		loadDigits().then((d) => {
			rawDigits = d.map((x) => ({ pixels: x.pixels, label: x.label }));
			data = prepareData(rawDigits);
			pad = [...data.pixels[N_TRAIN]];
		});
	});

	// --- your four kernels ---
	let mode = $state<'manual' | 'model'>('manual');
	let kernels = $state<Kernel[]>(EDGE_KERNELS.map(toKernel));
	const flatKernels = $derived(kernels.map((k) => k.flat()));
	const isEdge = $derived(JSON.stringify(flatKernels) === JSON.stringify(EDGE_KERNELS));
	function loadPreset(f: number, e: Event) {
		const el = e.currentTarget as HTMLSelectElement;
		const p = PRESETS.find((x) => x.id === el.value);
		el.value = '';
		if (p) kernels[f] = toKernel(p.kernel);
	}

	// --- the two runs, each in its own Web Worker ---
	interface Run {
		points: EpochPoint[];
		net: DeepNet | null;
		running: boolean;
		failed: boolean;
	}
	const noRun: Run = { points: [], net: null, running: false, failed: false };
	let yours = $state.raw<Run>(noRun);
	let learned = $state.raw<Run>(noRun);
	let yoursWorker: Worker | null = null;
	let learnedWorker: Worker | null = null;

	function launch(first: number[][] | null, update: (r: Run) => void): Worker | null {
		let run: Run = { ...noRun, running: true };
		update(run);
		let w: Worker;
		try {
			w = new Worker(new URL('./train.worker.ts', import.meta.url), { type: 'module' });
		} catch {
			update({ ...noRun, failed: true });
			return null;
		}
		w.onmessage = (event: MessageEvent<TrainMessage>) => {
			const { point, net } = event.data;
			run = { points: [...run.points, point], net, running: point.epoch < EPOCHS, failed: false };
			update(run);
			if (!run.running) w.terminate();
		};
		w.onerror = () => update({ ...run, running: false, failed: true });
		w.postMessage({ kernels: first, digits: rawDigits } satisfies TrainRequest);
		return w;
	}
	function trainYours() {
		yoursWorker?.terminate();
		yoursWorker = launch(flatKernels, (r) => (yours = r));
	}
	function stopYours() {
		yoursWorker?.terminate();
		yoursWorker = null;
		yours = { ...yours, running: false };
	}
	function resetYours() {
		yoursWorker?.terminate();
		yoursWorker = null;
		yours = noRun;
	}
	function startLearned() {
		if (learnedWorker || !data) return;
		learnedWorker = launch(null, (r) => (learned = r));
	}
	// Any edit of a kernel throws your run away (it belongs to the old kernels).
	let seen = '';
	$effect(() => {
		const now = JSON.stringify(kernels);
		if (now !== seen) {
			seen = now;
			resetYours();
		}
	});
	// The learned run starts by itself shortly after the page is ready, or at once in Algorithm mode.
	$effect(() => {
		if (!data) return;
		const id = setTimeout(startLearned, 1500);
		return () => clearTimeout(id);
	});
	$effect(() => {
		if (mode === 'model' && data) startLearned();
	});
	$effect(() => () => {
		yoursWorker?.terminate();
		learnedWorker?.terminate();
	});

	// --- what is shown ---
	const START = startNet();
	const algo = $derived(mode === 'model');
	const accent = $derived(algo ? 'var(--series-2)' : 'var(--series-3)');
	const shownRun = $derived(algo ? learned : yours);
	const net = $derived<DeepNet>(
		algo ? (learned.net ?? START) : (yours.net ?? withKernels(START, flatKernels))
	);
	const epochShown = $derived(shownRun.points.length ? shownRun.points.length - 1 : 0);
	const netNote = $derived(
		algo
			? learned.net
				? fill(L.netAlgo, { e: epochShown })
				: L.netAlgoStart
			: yours.net
				? fill(L.netYou, { e: epochShown })
				: L.netYouStart
	);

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
		const n = data.test.X.length;
		testIdx = ((i % n) + n) % n;
		pad = [...data.pixels[N_TRAIN + testIdx]];
	}
	function shiftPad() {
		pad = pad.map((_, i) => (i % DIGIT_SIDE === 0 ? 0 : pad[i - 1]));
		testIdx = null;
	}

	// 14 → pool 2 → 7 → pool 2 → 3 (the odd last row and column are dropped)
	const S1 = DIGIT_SIDE / 2;
	const S2 = Math.floor(S1 / 2);
	const mapsOf = (row: readonly number[], C: number, H: number, W: number): Grid[] =>
		Array.from({ length: C }, (_, c) =>
			Array.from({ length: H }, (_, y) => row.slice(c * H * W + y * W, c * H * W + (y + 1) * W))
		);
	const pass = $derived(forwardBatch(net, [pad.map((v) => v / 16)]).acts);
	const stages = $derived({
		l1: mapsOf(pass[2][0], FILTERS_1, DIGIT_SIDE, DIGIT_SIDE),
		p1: mapsOf(pass[3][0], FILTERS_1, S1, S1),
		l2: mapsOf(pass[5][0], FILTERS_2, S1, S1),
		p2: mapsOf(pass[6][0], FILTERS_2, S2, S2)
	});
	const maxOf = (g: Grid[]) => Math.max(1e-9, ...g.flat(2));
	const max1 = $derived(maxOf(stages.l1));
	const max2 = $derived(maxOf(stages.l2));
	const probs = $derived(predictDeep(net, [pad.map((v) => v / 16)])[0]);
	const best = $derived(probs.indexOf(Math.max(...probs)));

	// --- the kernels of the learned net ---
	const k1 = $derived(
		Array.from({ length: FILTERS_1 }, (_, f) => toKernel(firstConv(net).K.slice(f * 9, f * 9 + 9)))
	);
	const k2 = $derived(
		Array.from({ length: FILTERS_2 }, (_, o) =>
			Array.from({ length: FILTERS_1 }, (_, c) => {
				const at = (o * FILTERS_1 + c) * 9;
				return toKernel(secondConv(net).K.slice(at, at + 9));
			})
		)
	);
	const k1Max = $derived(Math.max(1e-9, ...k1.flat(2).map(Math.abs)));
	const k2Max = $derived(Math.max(1e-9, ...k2.flat(3).map(Math.abs)));

	// --- misclassified test digits ---
	const wrong = $derived.by(() => {
		if (!data) return [];
		const d = data;
		const p = predictDeep(net, d.test.X);
		const out: { i: number; truth: number; read: number }[] = [];
		p.forEach((row, i) => {
			const read = row.indexOf(Math.max(...row));
			if (read !== d.testLabels[i]) out.push({ i, truth: d.testLabels[i], read });
		});
		return out;
	});

	// --- status, charts, scoreboard ---
	const last = (r: Run) => r.points[r.points.length - 1];
	const yoursLast = $derived(last(yours));
	const learnedLast = $derived(last(learned));
	const learnedDone = $derived(!learned.running && learned.points.length === EPOCHS + 1);
	const status = $derived.by(() => {
		const r = shownRun;
		const p = last(r);
		if (r.failed) return L.failed;
		if (algo) {
			if (!p) return L.algoWaiting;
			if (r.running) return fill(L.algoRunning, { e: p.epoch, n: EPOCHS });
			return fill(L.algoDone, { e: p.epoch, a: pct(p.testAcc), l: f3(p.testLoss) });
		}
		if (!p) return L.notTrained;
		if (r.running) return fill(L.youRunning, { e: p.epoch, n: EPOCHS });
		return fill(L.youDone, { e: p.epoch, a: pct(p.testAcc), l: f3(p.testLoss) });
	});

	const chartHeight = 190;
	const chartMargin = { top: 8, right: 12, bottom: 34, left: 48 };
	const lossTop = $derived(
		Math.max(
			2.4,
			...yours.points.flatMap((p) => [p.testLoss, p.trainLoss]),
			...learned.points.flatMap((p) => [p.testLoss, p.trainLoss])
		) * 1.02
	);
	const lossLegend = $derived([
		{ label: L.legYoursTest, color: 'var(--series-3)' },
		{ label: L.legYoursTrain, color: 'var(--series-3)', dashed: true },
		{ label: L.legLearnedTest, color: 'var(--series-2)' },
		{ label: L.legLearnedTrain, color: 'var(--series-2)', dashed: true }
	]);
	const accLegend = $derived([
		{ label: L.legYoursTest, color: 'var(--series-3)' },
		{ label: L.legLearnedTest, color: 'var(--series-2)' }
	]);
	const series = $derived([
		{ run: yours, color: 'var(--series-3)' },
		{ run: learned, color: 'var(--series-2)' }
	]);
	const lossNote = $derived(
		yoursLast
			? learnedLast && learnedDone
				? fill(L.lossNote, {
						n: yoursLast.epoch,
						y: f3(yoursLast.testLoss),
						l: f3(learnedLast.testLoss)
					})
				: fill(L.lossNoteLearning, { n: yoursLast.epoch, y: f3(yoursLast.testLoss) })
			: ''
	);

	const modeOptions = $derived([
		{ value: 'manual' as const, label: t(lang, 'fit.manual') },
		{ value: 'model' as const, label: t(lang, 'fit.model') }
	]);
	const toolOptions = $derived([
		{ value: 'paint' as const, label: L.paint },
		{ value: 'erase' as const, label: L.erase }
	]);

	const pyParams = $derived({ kernels: algo ? null : flatKernels, drawing: pad });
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
			<rect
				x={i % DIGIT_SIDE}
				y={Math.floor(i / DIGIT_SIDE)}
				width="1"
				height="1"
				fill="var(--ink)"
				fill-opacity={v / 16}
			/>
		{/each}
	</svg>
{/snippet}

{#snippet mapRow(title: string, maps: Grid[], max: number, size: string)}
	<div class="stage">
		<span class="label">{title}</span>
		<div class="maps">
			{#each maps as g, n (n)}
				<div class="mapbox" style:width={size}>
					<Heatmap
						grid={g}
						kind="grey"
						{max}
						label={fill(L.mapName, { n: n + 1, stage: title })}
						cellLabel={(r, c, v) => fill(L.cell, { r: r + 1, c: c + 1, v: f2(v) })}
					/>
				</div>
			{/each}
		</div>
	</div>
{/snippet}

<div class="panel sim">
	{#if !data}
		<p class="note" role="status">{L.loading}</p>
	{:else}
		<div class="topbar">
			<div class="field">
				<span class="label">{t(lang, 'fit.mode')}</span>
				<SegmentedControl label={t(lang, 'fit.mode')} options={modeOptions} bind:value={mode} />
			</div>
		</div>

		{#if !algo}
			<h3>{L.youTitle}</h3>
			<p class="note">{L.youText}</p>
			<div class="filters">
				{#each kernels as kernel, f (f)}
					<div class="filter">
						<span class="label">{fill(L.filter, { n: f + 1 })}</span>
						<KernelEditor
							{kernel}
							label={fill(L.kernelLabel, { n: f + 1 })}
							cellName={(r, c) => fill(L.cellName, { n: f + 1, r: r + 1, c: c + 1 })}
							onchange={(r, c, v) => (kernels[f][r][c] = roundK(v))}
						/>
						<select
							class="preset"
							aria-label={fill(L.presetLabel, { n: f + 1 })}
							value=""
							onchange={(e) => loadPreset(f, e)}
						>
							<option value="" disabled>{L.presetPick}</option>
							{#each PRESETS as p (p.id)}
								<option value={p.id}>{L.preset[p.id as keyof typeof L.preset]}</option>
							{/each}
						</select>
					</div>
				{/each}
			</div>
			<div class="buttons">
				{#if yours.running}
					<Button variant="primary" onclick={stopYours}>{L.stop}</Button>
				{:else}
					<Button variant="primary" onclick={trainYours}>
						{yours.points.length > 1 ? L.trainAgain : L.train}
					</Button>
				{/if}
				<Button onclick={() => (kernels = EDGE_KERNELS.map(toKernel))} disabled={isEdge}
					>{L.edgeReset}</Button
				>
			</div>
		{:else}
			<h3>{L.algoTitle}</h3>
			<p class="note">{L.algoText}</p>
		{/if}

		<p class="status tabular" role="status">{status}</p>

		{#if algo}
			<div class="kernels">
				<span class="label">{L.kernels1}</span>
				<div class="kgroup">
					{#each k1 as k, n (n)}
						<div class="kmap">
							<Heatmap
								grid={k}
								kind="div"
								max={k1Max}
								numbers
								format={(v) => fmt(lang, v, 1)}
								label={fill(L.k1Label, { n: n + 1 })}
								cellLabel={(r, c, v) => fill(L.kCell, { r: r + 1, c: c + 1, v: f2(v) })}
							/>
						</div>
					{/each}
				</div>
				<span class="label">{L.kernels2}</span>
				<div class="kgroup">
					{#each k2 as filter, o (o)}
						<div class="k2filter">
							{#each filter as k, c (c)}
								<div class="k2map">
									<Heatmap
										grid={k}
										kind="div"
										max={k2Max}
										label={fill(L.k2Label, { o: o + 1, c: c + 1 })}
										cellLabel={(r, c2, v) => fill(L.kCell, { r: r + 1, c: c2 + 1, v: f2(v) })}
									/>
								</div>
							{/each}
						</div>
					{/each}
				</div>
				<p class="note">{fill(L.kernelsNote, { m: f2(k1Max) })}</p>
			</div>
		{/if}

		<div class="charts">
			<div class="plot">
				<h3>{L.accTitle}</h3>
				<Chart label={L.accChart} height={chartHeight} margin={chartMargin}>
					{#snippet children({ innerWidth, innerHeight })}
						{@const sx = scaleLinear().domain([0, EPOCHS]).range([0, innerWidth])}
						{@const sy = scaleLinear().domain([0, 1]).range([innerHeight, 0])}
						<AxisY scale={sy} {innerWidth} ticks={5} format={(v) => pct(v, 0)} grid />
						<AxisX scale={sx} {innerHeight} ticks={5} label={L.epochAxis} />
						{#each series as s (s.color)}
							<Line
								points={s.run.points.map((p) => ({ x: p.epoch, y: p.testAcc }))}
								xScale={sx}
								yScale={sy}
								color={s.color}
							/>
						{/each}
					{/snippet}
				</Chart>
				<Legend items={accLegend} />
			</div>
			<div class="plot">
				<h3>{L.lossTitle}</h3>
				<Chart label={L.lossChart} height={chartHeight} margin={chartMargin}>
					{#snippet children({ innerWidth, innerHeight })}
						{@const sx = scaleLinear().domain([0, EPOCHS]).range([0, innerWidth])}
						{@const sy = scaleLinear().domain([0, lossTop]).range([innerHeight, 0])}
						<AxisY scale={sy} {innerWidth} ticks={4} format={(v) => fmt(lang, v, 1)} grid />
						<AxisX scale={sx} {innerHeight} ticks={5} label={L.epochAxis} />
						{#each series as s (s.color)}
							<Line
								points={s.run.points.map((p) => ({ x: p.epoch, y: p.trainLoss }))}
								xScale={sx}
								yScale={sy}
								color={s.color}
								width={1.8}
								dashed
							/>
							<Line
								points={s.run.points.map((p) => ({ x: p.epoch, y: p.testLoss }))}
								xScale={sx}
								yScale={sy}
								color={s.color}
							/>
						{/each}
					{/snippet}
				</Chart>
				<Legend items={lossLegend} />
			</div>
		</div>

		<div class="board">
			{#if yoursLast && yoursLast.epoch > 0}
				<Scoreboard
					metric={L.board}
					yours={yoursLast.testAcc}
					yoursLabel={yours.running ? fill(L.yoursLabelAt, { e: yoursLast.epoch }) : L.yoursLabel}
					best={learnedDone ? learnedLast.testAcc : null}
					bestLabel={L.learnedLabel}
					format={(v) => pct(v)}
					higherIsBetter
				/>
				<p class="note tabular">{lossNote}</p>
			{:else}
				<p class="note" role="status">{L.boardWait}</p>
			{/if}
		</div>

		<div class="see">
			<h3>{L.seeTitle}</h3>
			<p class="note">{L.seeText}</p>
			<p class="note" role="status">{netNote}</p>
			<div class="draw">
				<div class="padbox">
					<DrawPad
						pixels={pad}
						onchange={onDraw}
						erase={tool === 'erase'}
						label={L.drawLabel}
						hint={L.drawHint}
						cellName={(r, c, v) => fill(L.padCell, { r, c, v })}
						size={200}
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
						<Button onclick={shiftPad}>{L.shift}</Button>
					</div>
					<p class="note tabular">
						{testIdx === null
							? L.yourDrawing
							: fill(L.testImage, { i: testIdx + 1, l: data.testLabels[testIdx] })}
					</p>
				</div>
				<div class="pipeline">
					{@render mapRow(L.stage1, stages.l1, max1, '5.6rem')}
					{@render mapRow(L.stage1p, stages.p1, max1, '4.2rem')}
					{@render mapRow(L.stage2, stages.l2, max2, '4.2rem')}
					{@render mapRow(L.stage2p, stages.p2, max2, '3.2rem')}
				</div>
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
							{@render digit(data.pixels[N_TRAIN + w.i], 56)}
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
	.topbar {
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
	.filters {
		display: flex;
		flex-wrap: wrap;
		gap: 1rem 1.5rem;
	}
	.filter {
		display: grid;
		gap: 0.3rem;
		align-content: start;
	}
	.preset {
		font: inherit;
		font-size: 0.85rem;
		padding: 0.3rem 0.4rem;
		color: var(--ink);
		background: var(--surface);
		border: 1px solid var(--border);
		border-radius: 6px;
		max-width: 100%;
	}
	.preset:focus-visible {
		outline: 2px solid var(--accent);
		outline-offset: 1px;
	}
	.kernels {
		display: grid;
		gap: 0.5rem;
	}
	.kgroup {
		display: flex;
		flex-wrap: wrap;
		gap: 0.6rem 1rem;
	}
	.kmap {
		width: 6.6rem;
	}
	.k2filter {
		display: flex;
		gap: 0.2rem;
		padding: 0.25rem;
		background: var(--surface-2);
		border-radius: 6px;
	}
	.k2map {
		width: 2.6rem;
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
		display: grid;
		gap: 0.4rem;
	}
	.see {
		display: grid;
		gap: 0.6rem;
	}
	.draw {
		display: grid;
		grid-template-columns: minmax(0, 220px) minmax(0, 1fr);
		gap: 1rem 2rem;
		align-items: start;
	}
	.padbox {
		display: grid;
		gap: 0.5rem;
		justify-items: start;
	}
	.pipeline {
		display: grid;
		gap: 0.8rem;
		min-width: 0;
	}
	.stage {
		display: grid;
		gap: 0.25rem;
	}
	.maps {
		display: flex;
		flex-wrap: wrap;
		gap: 0.4rem;
	}
	.mapbox {
		max-width: 100%;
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

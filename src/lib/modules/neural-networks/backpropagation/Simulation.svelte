<script lang="ts">
	import { untrack } from 'svelte';
	import { scaleLinear } from 'd3';
	import { currentLang, fmt, t } from '#lib/i18n/index.ts';
	import type { Activation } from '#lib/ml/nn.ts';
	import Chart from '#lib/viz/Chart.svelte';
	import AxisX from '#lib/viz/AxisX.svelte';
	import AxisY from '#lib/viz/AxisY.svelte';
	import Line from '#lib/viz/Line.svelte';
	import Legend from '#lib/viz/Legend.svelte';
	import NetworkDiagram, { type NetworkSelection } from '#lib/viz/NetworkDiagram.svelte';
	import Slider from '#lib/ui/Slider.svelte';
	import Button from '#lib/ui/Button.svelte';
	import SegmentedControl from '#lib/ui/SegmentedControl.svelte';
	import Scoreboard from '#lib/ui/Scoreboard.svelte';
	import PlayControls from '#lib/ui/PlayControls.svelte';
	import { Stepper } from '#lib/ui/stepper.svelte.ts';
	import PythonPanel from '#lib/python/PythonPanel.svelte';
	import { python, pythonChain } from './python.ts';
	import {
		chainNet,
		chainSteps,
		gradStep,
		gradVector,
		layerGradientSize,
		lossRange,
		paramRefs,
		runChain,
		type Chain
	} from './spec.ts';

	/** One training example for both examples. */
	const X = [1, 0.5];
	const T = 1;
	/** Start parameters, per layer W row by row, then the biases (w₁₁, w₁₂, w₂₁, w₂₂, b₁, b₂, v₁, v₂, c). */
	const V_SINGLE = [0.5, -0.3, 0.8, 0.2, 0.1, -0.2, 0.6, -0.4, 0.1];
	const V_CHAIN = [0.6, 0.4, 0.8, -0.2, 0.1, -0.1, 0.9, 0.7, -0.5, 0.6, 0.1, 0.2, 0.8, -0.7, 0.1];
	const TOLERANCE = 0.1;
	const RANGE = 0.5;

	type Example = 'single' | 'chain';
	type HiddenAct = Extract<Activation, 'logistic' | 'relu'>;

	/** Names of units, pre-activations, weights, biases and δs, one array per column (inputs first). */
	const NAMING = {
		single: {
			units: [['x₁', 'x₂'], ['h₁', 'h₂'], ['ŷ']],
			zs: [[], ['z₁', 'z₂'], ['zₒ']],
			w: ['w', 'v'],
			b: ['b', 'c'],
			deltas: [[], ['δ₁', 'δ₂'], ['δₒ']]
		},
		chain: {
			units: [['x₁', 'x₂'], ['h₁', 'h₂'], ['g₁', 'g₂'], ['ŷ']],
			zs: [[], ['z₁', 'z₂'], ['s₁', 's₂'], ['zₒ']],
			w: ['w', 'u', 'v'],
			b: ['b', 'd', 'c'],
			deltas: [[], ['δʰ₁', 'δʰ₂'], ['δᵍ₁', 'δᵍ₂'], ['δₒ']]
		}
	} satisfies Record<Example, Record<string, string[] | string[][]>>;
	const SUB = '₀₁₂₃₄₅₆₇₈₉';

	const text = {
		en: {
			exSingle: 'One hidden layer',
			exChain: 'Deeper chain (2-2-2-1)',
			scenario:
				'One training example: input x = (1, 0.5), target t = 1. Sigmoid hidden units, sigmoid output, log loss.',
			scenarioChain:
				'The same example through two hidden layers of two units each: 15 parameters. Switch the hidden units between sigmoid and ReLU; the output stays a sigmoid with log loss.',
			hiddenAct: 'Hidden activation',
			actNames: { logistic: 'Sigmoid', relu: 'ReLU' },
			output: 'output',
			biasOf: 'bias of {u}',
			biasOut: 'bias of the output',
			pickHint: 'Pick a weight: click an edge or a unit in the network, or a row in the table.',
			selected: 'Selected weight',
			nudge: 'Nudge Δw',
			lossBefore: 'Loss before',
			lossAfter: 'Loss after the nudge',
			slope: 'Slope estimate ΔL/Δw',
			nudgeZero: 'Move the slider away from 0 to nudge the weight.',
			save: 'Save estimate',
			saved: 'Saved estimate: {v}',
			clear: 'Start over',
			table: 'Gradient table',
			colParam: 'Weight',
			colNow: 'Value',
			colEst: 'Your estimate',
			colTrue: '∂L/∂w from backprop',
			colNew: 'After update',
			hidden: '?',
			close: 'within 10 %',
			far: 'off by more than 10 %',
			tableNote:
				'Every row shows ∂L/∂w, how fast the loss changes when that weight grows. Click a row to select it.',
			scoreMetric: 'Estimates within 10 % of the true gradient',
			yoursLabel: 'Your estimates',
			bestLabel: 'Backpropagation',
			passes:
				'Forward passes you used for your nudges: {n}. All {count} gradients by nudging need {k} + 1 = {k1} forward passes; backpropagation needs one forward and one backward pass, whatever the number of weights.',
			count: { 9: 'nine', 15: 'fifteen' } as Record<number, string>,
			netLabel:
				'The 2-2-1 network with its weights and the numbers of the current pass. Solid blue edges are positive weights, dashed grey ones negative.',
			netLabelChain:
				'The 2-2-2-1 network with its weights and the numbers of the current pass. Solid blue edges are positive weights, dashed grey ones negative.',
			colInput: 'input',
			colHidden: 'hidden',
			colHiddenN: 'hidden {i}',
			colOut: 'output',
			edgeDesc: 'Weight {w}, from {a} to {b}',
			nodeDesc: 'Unit {n}',
			chartTitle: 'Loss while you nudge {name}',
			chartLabel:
				'Line chart of the loss as the selected weight is moved by Δw between −0.5 and 0.5, with your secant and, once known, the true tangent.',
			chartNoteChain:
				'The loss axis is the same for every weight, so a flat curve means a small gradient.',
			xAxis: 'Δw',
			yAxis: 'loss',
			legCurve: 'loss as the weight moves',
			legSecant: 'your slope estimate (secant)',
			legTangent: 'true gradient (tangent)',
			eta: 'Learning rate η',
			play: 'Run the backward pass',
			again: 'Run again',
			restart: 'Back to the start',
			stepOf: 'Step {i} of {n}',
			stepTitles: [
				'Start: the example and the weights',
				'Forward pass: the hidden layer',
				'Forward pass: output and loss',
				'Backward: the error at the output',
				'Backward: gradients of the output weights',
				'Backward: the error reaches the hidden units',
				'Backward: gradients of the first layer',
				'Update: one gradient-descent step'
			],
			stepIntro: [
				'Nothing is computed yet. Step through to see every number appear in the network and in the table. Weights that are not involved in a step are faded.',
				'Each hidden unit takes a weighted sum of the inputs and squeezes it through the sigmoid σ.',
				'The output unit does the same with the hidden activations, and the loss compares ŷ with the target.',
				'For a sigmoid output with log loss the chain rule collapses to a very simple δ: prediction minus target. It says how much the loss would change per unit change of the output’s sum zₒ.',
				'A weight’s gradient is the input it carries times the δ of the unit it feeds. For the output weights those inputs are h₁ and h₂, for the bias it is 1.',
				'The δ of the output is sent back along the weights v, then multiplied by the slope of the sigmoid, σ′ = h(1 − h). This is the reuse: no new forward pass is needed.',
				'Same rule one layer down: input times δ. The inputs are now x₁ and x₂.',
				'Every weight moves a little against its gradient. The loss should be lower afterwards.'
			],
			stepTitlesChain: [
				'Start: the example and the weights',
				'Forward pass: the first hidden layer',
				'Forward pass: the second hidden layer',
				'Forward pass: output and loss',
				'Backward: the error at the output',
				'Backward: gradients of the output weights',
				'Backward: the error reaches the second hidden layer',
				'Backward: gradients of the middle weights',
				'Backward: the error reaches the first hidden layer',
				'Backward: gradients of the first layer',
				'Update: one gradient-descent step'
			],
			stepIntroChain: [
				'Nothing is computed yet. Step through to see every number appear in the network and in the table. Weights that are not involved in a step are faded.',
				'Each unit of the first hidden layer takes a weighted sum of the inputs and passes it through {f}.',
				'The second hidden layer does the same, with h₁ and h₂ as its inputs.',
				'The output unit squeezes its weighted sum of g₁ and g₂ through the sigmoid, and the loss compares ŷ with the target.',
				'For a sigmoid output with log loss the chain rule collapses to a very simple δ: prediction minus target.',
				'Input times δ, as before. The inputs of the output weights are g₁ and g₂, for the bias it is 1.',
				'Each unit of the second hidden layer has one weight to the output, so its δ is that weight times δₒ, times the slope {slope}.',
				'Input times δ: the inputs of the middle weights are h₁ and h₂.',
				'Each unit of the first hidden layer feeds both units above, so its δ is a sum over both paths, again times the slope {slope}. On its way back δ has now been multiplied by a slope twice.',
				'Same rule one layer down: input times δ. The inputs are now x₁ and x₂.',
				'Every weight moves a little against its gradient. The loss should be lower afterwards.'
			],
			slopeOf: { logistic: 'σ′ = h(1 − h)', relu: 'ReLU′, which is 1 where z > 0 and 0 elsewhere' },
			vanish:
				'Notice σ′ = h(1 − h) is at most 0.25, and close to 0 when h is near 0 or 1. Each sigmoid layer shrinks the signal going back.',
			vanishChain:
				'σ′ is at most 0.25. Compare these δs with the ones of the layer above: every sigmoid layer on the way back multiplies by σ′ once more.',
			vanishRelu:
				'ReLU′ is 1 for every unit with z > 0, so δ goes back without shrinking; only the weights scale it. A unit with z < 0 would pass back nothing at all.',
			lossFrom: 'loss: {a} → {b}',
			sizeTitle: 'Gradient size by layer',
			sizeNote: 'Mean |∂L/∂w| over the weights of each layer (biases left out).',
			colLayer: 'Weights',
			colYours: 'Your estimates',
			colBackprop: 'Backprop',
			colShare: 'Share of the output layer’s',
			otherAct:
				'With {other} hidden units instead, the first layer gets {a} of the output layer’s gradient size and the middle layer {b}.'
		},
		de: {
			exSingle: 'Eine versteckte Schicht',
			exChain: 'Tiefere Kette (2-2-2-1)',
			scenario:
				'Ein Trainingsbeispiel: Eingabe x = (1, 0,5), Ziel t = 1. Sigmoid-Neuronen in der Mitte, Sigmoid am Ausgang, Log-Loss.',
			scenarioChain:
				'Dasselbe Beispiel durch zwei versteckte Schichten mit je zwei Neuronen: 15 Parameter. Schalte die versteckten Neuronen zwischen Sigmoid und ReLU um; der Ausgang bleibt ein Sigmoid mit Log-Loss.',
			hiddenAct: 'Aktivierung in der Mitte',
			actNames: { logistic: 'Sigmoid', relu: 'ReLU' },
			output: 'Ausgabe',
			biasOf: 'Bias von {u}',
			biasOut: 'Bias der Ausgabe',
			pickHint:
				'Such dir ein Gewicht aus: Klick im Netz auf eine Kante oder ein Neuron, oder auf eine Zeile der Tabelle.',
			selected: 'Gewähltes Gewicht',
			nudge: 'Anstoß Δw',
			lossBefore: 'Loss vorher',
			lossAfter: 'Loss nach dem Anstoß',
			slope: 'Steigungsschätzung ΔL/Δw',
			nudgeZero: 'Schieb den Regler weg von 0, um das Gewicht anzustoßen.',
			save: 'Schätzung speichern',
			saved: 'Gespeicherte Schätzung: {v}',
			clear: 'Von vorn',
			table: 'Gradiententabelle',
			colParam: 'Gewicht',
			colNow: 'Wert',
			colEst: 'Deine Schätzung',
			colTrue: '∂L/∂w per Backprop',
			colNew: 'Nach dem Update',
			hidden: '?',
			close: 'innerhalb von 10 %',
			far: 'mehr als 10 % daneben',
			tableNote:
				'Jede Zeile zeigt ∂L/∂w, also wie schnell sich der Loss ändert, wenn das Gewicht wächst. Klick auf eine Zeile, um sie auszuwählen.',
			scoreMetric: 'Schätzungen innerhalb von 10 % des wahren Gradienten',
			yoursLabel: 'Deine Schätzungen',
			bestLabel: 'Backpropagation',
			passes:
				'Vorwärtsdurchläufe, die du für deine Anstöße gebraucht hast: {n}. Alle {count} Gradienten durch Anstoßen brauchen {k} + 1 = {k1} Vorwärtsdurchläufe; Backpropagation braucht einen Vorwärts- und einen Rückwärtsdurchlauf, egal wie viele Gewichte es gibt.',
			count: { 9: 'neun', 15: 'fünfzehn' } as Record<number, string>,
			netLabel:
				'Das 2-2-1-Netz mit seinen Gewichten und den Zahlen des aktuellen Durchlaufs. Durchgezogene blaue Kanten sind positive Gewichte, gestrichelte graue negative.',
			netLabelChain:
				'Das 2-2-2-1-Netz mit seinen Gewichten und den Zahlen des aktuellen Durchlaufs. Durchgezogene blaue Kanten sind positive Gewichte, gestrichelte graue negative.',
			colInput: 'Eingabe',
			colHidden: 'versteckt',
			colHiddenN: 'versteckt {i}',
			colOut: 'Ausgabe',
			edgeDesc: 'Gewicht {w}, von {a} nach {b}',
			nodeDesc: 'Neuron {n}',
			chartTitle: 'Loss, wenn du {name} anstößt',
			chartLabel:
				'Liniendiagramm des Loss, wenn das gewählte Gewicht um Δw zwischen −0,5 und 0,5 verschoben wird, mit deiner Sekante und, sobald bekannt, der wahren Tangente.',
			chartNoteChain:
				'Die Loss-Achse ist für jedes Gewicht dieselbe, eine flache Kurve heißt also: kleiner Gradient.',
			xAxis: 'Δw',
			yAxis: 'Loss',
			legCurve: 'Loss, wenn das Gewicht wandert',
			legSecant: 'deine Steigungsschätzung (Sekante)',
			legTangent: 'wahrer Gradient (Tangente)',
			eta: 'Lernrate η',
			play: 'Rückwärtsdurchlauf starten',
			again: 'Nochmal abspielen',
			restart: 'Zurück zum Anfang',
			stepOf: 'Schritt {i} von {n}',
			stepTitles: [
				'Start: das Beispiel und die Gewichte',
				'Vorwärts: die versteckte Schicht',
				'Vorwärts: Ausgabe und Loss',
				'Rückwärts: der Fehler am Ausgang',
				'Rückwärts: Gradienten der Ausgabegewichte',
				'Rückwärts: der Fehler erreicht die versteckten Neuronen',
				'Rückwärts: Gradienten der ersten Schicht',
				'Update: ein Schritt des Gradientenabstiegs'
			],
			stepIntro: [
				'Noch ist nichts berechnet. Geh die Schritte durch, dann erscheint jede Zahl im Netz und in der Tabelle. Gewichte, die ein Schritt nicht braucht, sind ausgeblendet.',
				'Jedes versteckte Neuron bildet eine gewichtete Summe der Eingaben und schickt sie durch das Sigmoid σ.',
				'Das Ausgabeneuron macht dasselbe mit den versteckten Aktivierungen, und der Loss vergleicht ŷ mit dem Ziel.',
				'Bei Sigmoid-Ausgang und Log-Loss fällt die Kettenregel zu einem ganz einfachen δ zusammen: Vorhersage minus Ziel. Es sagt, wie stark sich der Loss pro Einheit Änderung der Ausgabesumme zₒ ändern würde.',
				'Der Gradient eines Gewichts ist die Eingabe, die es trägt, mal das δ des Neurons, das es speist. Bei den Ausgabegewichten sind die Eingaben h₁ und h₂, beim Bias ist es 1.',
				'Das δ der Ausgabe wird über die Gewichte v zurückgeschickt und dann mit der Steigung des Sigmoids multipliziert, σ′ = h(1 − h). Das ist die Wiederverwendung: Ein neuer Vorwärtsdurchlauf ist nicht nötig.',
				'Dieselbe Regel eine Schicht tiefer: Eingabe mal δ. Die Eingaben sind jetzt x₁ und x₂.',
				'Jedes Gewicht bewegt sich ein Stück gegen seinen Gradienten. Danach sollte der Loss kleiner sein.'
			],
			stepTitlesChain: [
				'Start: das Beispiel und die Gewichte',
				'Vorwärts: die erste versteckte Schicht',
				'Vorwärts: die zweite versteckte Schicht',
				'Vorwärts: Ausgabe und Loss',
				'Rückwärts: der Fehler am Ausgang',
				'Rückwärts: Gradienten der Ausgabegewichte',
				'Rückwärts: der Fehler erreicht die zweite versteckte Schicht',
				'Rückwärts: Gradienten der mittleren Gewichte',
				'Rückwärts: der Fehler erreicht die erste versteckte Schicht',
				'Rückwärts: Gradienten der ersten Schicht',
				'Update: ein Schritt des Gradientenabstiegs'
			],
			stepIntroChain: [
				'Noch ist nichts berechnet. Geh die Schritte durch, dann erscheint jede Zahl im Netz und in der Tabelle. Gewichte, die ein Schritt nicht braucht, sind ausgeblendet.',
				'Jedes Neuron der ersten versteckten Schicht bildet eine gewichtete Summe der Eingaben und schickt sie durch {f}.',
				'Die zweite versteckte Schicht macht dasselbe, mit h₁ und h₂ als Eingaben.',
				'Das Ausgabeneuron schickt seine gewichtete Summe von g₁ und g₂ durch das Sigmoid, und der Loss vergleicht ŷ mit dem Ziel.',
				'Bei Sigmoid-Ausgang und Log-Loss fällt die Kettenregel zu einem ganz einfachen δ zusammen: Vorhersage minus Ziel.',
				'Eingabe mal δ, wie zuvor. Die Eingaben der Ausgabegewichte sind g₁ und g₂, beim Bias ist es 1.',
				'Jedes Neuron der zweiten versteckten Schicht hat ein Gewicht zur Ausgabe, sein δ ist also dieses Gewicht mal δₒ, mal die Steigung {slope}.',
				'Eingabe mal δ: Die Eingaben der mittleren Gewichte sind h₁ und h₂.',
				'Jedes Neuron der ersten versteckten Schicht speist beide Neuronen darüber, sein δ ist also eine Summe über beide Wege, wieder mal die Steigung {slope}. Auf dem Rückweg wurde δ jetzt schon zweimal mit einer Steigung multipliziert.',
				'Dieselbe Regel eine Schicht tiefer: Eingabe mal δ. Die Eingaben sind jetzt x₁ und x₂.',
				'Jedes Gewicht bewegt sich ein Stück gegen seinen Gradienten. Danach sollte der Loss kleiner sein.'
			],
			slopeOf: {
				logistic: 'σ′ = h(1 − h)',
				relu: 'ReLU′, die 1 ist, wo z > 0, und sonst 0'
			},
			vanish:
				'Beachte: σ′ = h(1 − h) ist höchstens 0,25 und fast 0, wenn h nahe 0 oder 1 liegt. Jede Sigmoid-Schicht schwächt das Signal auf dem Rückweg ab.',
			vanishChain:
				'σ′ ist höchstens 0,25. Vergleich diese δs mit denen der Schicht darüber: Jede Sigmoid-Schicht auf dem Rückweg multipliziert noch einmal mit σ′.',
			vanishRelu:
				'ReLU′ ist 1 für jedes Neuron mit z > 0, δ geht also ungeschwächt zurück; nur die Gewichte skalieren es. Ein Neuron mit z < 0 gäbe gar nichts zurück.',
			lossFrom: 'Loss: {a} → {b}',
			sizeTitle: 'Gradientengröße je Schicht',
			sizeNote: 'Mittleres |∂L/∂w| über die Gewichte jeder Schicht (ohne Biases).',
			colLayer: 'Gewichte',
			colYours: 'Deine Schätzungen',
			colBackprop: 'Backprop',
			colShare: 'Anteil an der Ausgabeschicht',
			otherAct:
				'Mit {other}-Neuronen in der Mitte bekäme die erste Schicht {a} der Gradientengröße der Ausgabeschicht und die mittlere {b}.'
		}
	};

	const lang = $derived(currentLang());
	const L = $derived(text[lang]);
	const fill = (s: string, vars: Record<string, string | number>) =>
		s.replace(/\{(\w+)\}/g, (_, k) => String(vars[k]));

	/** Numbers without trailing zeros, at most `d` decimals. */
	const n = (v: number, d = 4) => {
		let r = Number(v.toFixed(d));
		if (Object.is(r, -0)) r = 0;
		return r
			.toLocaleString(lang === 'de' ? 'de-DE' : 'en-US', { maximumFractionDigits: d })
			.replace('-', '−');
	};
	const p = (v: number) => (v < 0 ? `(${n(v)})` : n(v));
	const f4 = (v: number) => fmt(lang, v, 4);
	const pct = (v: number) => `${fmt(lang, v * 100, v < 0.1 ? 1 : 0)} %`;
	const diagramFmt = (v: number) => fmt(lang, v, 2);

	const chainOf = (ex: Example, activation: HiddenAct): Chain =>
		ex === 'single'
			? { sizes: [2, 2, 1], activation: 'logistic', x: X, t: T, v0: V_SINGLE }
			: { sizes: [2, 2, 2, 1], activation, x: X, t: T, v0: V_CHAIN };

	/** The chain example's loss axis is shared by all weights and both activations. */
	const CHAIN_LOSS = lossRange([chainOf('chain', 'logistic'), chainOf('chain', 'relu')], RANGE);

	// --- state ---
	let example = $state<Example>('single');
	let activation = $state<HiddenAct>('logistic');
	let mode = $state<'manual' | 'model'>('manual');
	let sel = $state(6);
	let delta = $state(0.1);
	let estimates = $state<(number | null)[]>(Array(9).fill(null));
	let saves = $state(0);
	let eta = $state(0.5);
	const stepper = new Stepper({ interval: 900 });

	const chain = $derived(chainOf(example, activation));
	const naming = $derived(NAMING[example]);
	const sizes = $derived(chain.sizes);
	const nLayers = $derived(sizes.length - 1);
	const lastCol = $derived(sizes.length - 1);
	const V0 = $derived(chain.v0);
	const K = $derived(V0.length);
	const refs = $derived(paramRefs(sizes));
	const steps = $derived(chainSteps(nLayers));
	const LAST = $derived(steps.length - 1);
	const run = (v: number[]) => runChain(chain, v);
	const base = $derived(run(V0));
	const G = $derived(gradVector(base));

	$effect(() => {
		const count = steps.length;
		untrack(() => stepper.load(count, { play: false }));
	});
	$effect(() => () => stepper.pause());
	const step = $derived(Math.min(stepper.index, LAST));
	const stepNow = $derived(steps[step]);

	/** Default selection: the first output weight. */
	const firstOutput = (s: readonly number[]) =>
		paramRefs(s).findIndex((r) => r.layer === s.length - 2);
	function resetFit(s: readonly number[]) {
		stepper.pause();
		const k = paramRefs(s).length;
		estimates = Array(k).fill(null);
		saves = 0;
		sel = firstOutput(s);
		delta = 0.1;
		stepper.load(chainSteps(s.length - 1).length, { play: false });
	}
	function setExample(next: Example) {
		if (next === example) return;
		example = next;
		resetFit(chainOf(next, activation).sizes);
	}
	function setActivation(next: HiddenAct) {
		if (next === activation) return;
		activation = next;
		resetFit(sizes);
	}

	// --- names ---
	const sub = (i: number) => SUB[i + 1];
	function paramName(k: number): string {
		const r = refs[k];
		const many = sizes[r.layer + 1] > 1;
		if (r.kind === 'W') return naming.w[r.layer] + sub(r.from) + (many ? sub(r.to) : '');
		return many ? naming.b[r.layer] + sub(r.to) : naming.b[r.layer];
	}
	const names = $derived(Array.from({ length: K }, (_, k) => paramName(k)));
	function whereOf(k: number): string {
		const r = refs[k];
		const top = r.layer + 1 === lastCol;
		if (r.kind === 'b')
			return top ? L.biasOut : fill(L.biasOf, { u: naming.units[r.layer + 1][r.to] });
		return `${naming.units[r.layer][r.from]} → ${top ? L.output : naming.units[r.layer + 1][r.to]}`;
	}
	const unit = (l: number, i: number) => naming.units[l][i];
	const fName = $derived(chain.activation === 'relu' ? 'ReLU' : 'σ');

	// --- You mode ---
	const nudged = $derived(V0.map((v, k) => (k === sel ? v + delta : v)));
	const nudgedRun = $derived(run(nudged));
	const estimate = $derived(delta === 0 ? null : (nudgedRun.loss - base.loss) / delta);
	const isClose = (est: number | null, k: number) =>
		est !== null && Math.abs(est - G[k]) <= TOLERANCE * Math.abs(G[k]);
	const closeCount = $derived(estimates.filter((e, k) => isClose(e, k)).length);

	function save() {
		if (estimate === null) return;
		estimates[sel] = estimate;
		saves++;
	}
	function clear() {
		estimates = Array(K).fill(null);
		saves = 0;
		delta = 0.1;
	}
	function choose(k: number) {
		sel = k;
		delta = 0.1;
	}

	// --- Algorithm mode ---
	const newV = $derived(V0.map((v, k) => v - eta * G[k]));
	const updated = $derived(run(newV));
	/** From which step on the gradient of parameter k is known. */
	const knownFrom = (k: number) => gradStep(steps, refs[k].layer);
	const revealed = (k: number) => mode === 'model' && step >= knownFrom(k);
	const justNow = (k: number) => mode === 'model' && step === knownFrom(k);
	const layerRevealed = (l: number) => mode === 'model' && step >= gradStep(steps, l);

	const tangentKnown = $derived(revealed(sel));

	// --- diagram ---
	const showNet = $derived(chainNet(chain, mode === 'manual' ? nudged : step === LAST ? newV : V0));
	const passShown = $derived(mode === 'manual' ? nudgedRun : step === LAST ? updated : base);
	/** Column c (c ≥ 1) gets its numbers in forward step c. */
	const diagramValues = $derived<(number | undefined)[][]>(
		sizes.map((s, c) =>
			c === 0 ? X : mode === 'manual' || step >= c ? passShown.a[c] : Array(s).fill(undefined)
		)
	);
	const emphasis = $derived.by(() => {
		if (mode === 'model' && stepNow.kind === 'start') return undefined;
		if (mode === 'manual') return undefined;
		const cols =
			(...cs: number[]) =>
			(c: { layer: number }) =>
				cs.includes(c.layer);
		const layer = (l: number) => (c: { layer: number }) => c.layer === l;
		const s = stepNow;
		switch (s.kind) {
			case 'forward':
			case 'grad':
				return { edges: layer(s.layer), nodes: cols(s.layer, s.layer + 1) };
			case 'deltaOut':
				return { edges: () => false, nodes: cols(lastCol) };
			case 'delta':
				return { edges: layer(s.layer + 1), nodes: cols(s.layer + 1, s.layer + 2) };
			default:
				return { edges: () => true, nodes: () => true };
		}
	});

	// Diagram selection <-> parameter index
	const selection = $derived.by((): NetworkSelection => {
		const r = refs[sel];
		return r.kind === 'W'
			? { kind: 'edge', layer: r.layer, from: r.from, to: r.to }
			: { kind: 'node', layer: r.layer + 1, index: r.to };
	});
	function onselect(s: NetworkSelection) {
		const k = refs.findIndex((r) =>
			s.kind === 'edge'
				? r.kind === 'W' && r.layer === s.layer && r.from === s.from && r.to === s.to
				: r.kind === 'b' && r.layer + 1 === s.layer && r.to === s.index
		);
		if (k >= 0) choose(k);
	}
	const columnTitles = $derived(
		sizes.map((_, c) =>
			c === 0
				? L.colInput
				: c === lastCol
					? L.colOut
					: lastCol === 2
						? L.colHidden
						: fill(L.colHiddenN, { i: c })
		)
	);
	const diagramLabels = $derived(
		naming.units.map((col, c) => (c === 0 ? col.map((u, i) => `${u} = ${n(X[i])}`) : col))
	);

	// --- chart: loss against the nudge of the selected weight ---
	const curve = $derived(
		Array.from({ length: 51 }, (_, i) => {
			const d = -RANGE + (i * 2 * RANGE) / 50;
			return { x: d, y: run(V0.map((v, k) => (k === sel ? v + d : v))).loss };
		})
	);
	const yDomain = $derived.by(() => {
		const ys = curve.map((c) => c.y);
		const [lo, hi] = example === 'chain' ? CHAIN_LOSS : [Math.min(...ys), Math.max(...ys)];
		const pad = (hi - lo) * 0.1 || 0.05;
		return [lo - pad, hi + pad];
	});
	/** The line y = L₀ + m·x over the window, cut where it leaves the y domain. */
	function lineThrough(m: number): { x: number; y: number }[] {
		const [lo, hi] = yDomain;
		let a = -RANGE;
		let b = RANGE;
		if (m !== 0) {
			const xa = (lo - base.loss) / m;
			const xb = (hi - base.loss) / m;
			a = Math.max(a, Math.min(xa, xb));
			b = Math.min(b, Math.max(xa, xb));
		}
		return a < b ? [a, b].map((x) => ({ x, y: base.loss + m * x })) : [];
	}
	const chartItems = $derived([
		{ label: L.legCurve, color: 'var(--series-1)' },
		...(mode === 'manual' && estimate !== null
			? [{ label: L.legSecant, color: 'var(--series-3)', dashed: true }]
			: []),
		...(tangentKnown ? [{ label: L.legTangent, color: 'var(--series-2)', dashed: true }] : [])
	]);

	// --- gradient size by layer (chain) ---
	const sizeTrue = $derived(layerGradientSize(base));
	const sizeOther = $derived(
		layerGradientSize(
			runChain(chainOf('chain', activation === 'relu' ? 'logistic' : 'relu'), V_CHAIN)
		)
	);
	const sizeYours = $derived(
		Array.from({ length: nLayers }, (_, l) => {
			const est = refs
				.map((r, k) => (r.layer === l && r.kind === 'W' ? estimates[k] : null))
				.filter((e): e is number => e !== null);
			return est.length ? est.reduce((s, e) => s + Math.abs(e), 0) / est.length : null;
		})
	);
	const layerLabel = (l: number) =>
		`${naming.w[l]}: ${l === 0 ? 'x' : naming.units[l][0][0]} → ${naming.units[l + 1][0][0]}`;

	// --- the walkthrough text ---
	const slopeLine = (c: number, i: number) => {
		const h = base.a[c][i];
		const z = base.z[c - 1][i];
		const zn = naming.zs[c][i];
		if (chain.activation === 'relu')
			return `ReLU′(${zn}) = ${z > 0 ? 1 : 0}   (${zn} = ${n(z)} ${z > 0 ? '>' : '≤'} 0)`;
		return `σ′(${zn}) = ${naming.units[c][i]}(1 − ${naming.units[c][i]}) = ${n(h)} × ${n(1 - h)} = ${n(h * (1 - h))}`;
	};
	const slopeValue = (c: number, i: number) =>
		chain.activation === 'relu'
			? base.z[c - 1][i] > 0
				? 1
				: 0
			: base.a[c][i] * (1 - base.a[c][i]);
	const wIndex = (l: number, i: number, j: number) =>
		refs.findIndex((r) => r.kind === 'W' && r.layer === l && r.from === i && r.to === j);
	const bIndex = (l: number, j: number) =>
		refs.findIndex((r) => r.kind === 'b' && r.layer === l && r.to === j);

	const lines = $derived.by((): string[] => {
		const s = stepNow;
		const w = V0;
		switch (s.kind) {
			case 'forward': {
				const l = s.layer;
				const c = l + 1;
				const top = c === lastCol;
				const zLines = naming.zs[c].map((zn, j) => {
					const terms: string[] = [];
					const nums: string[] = [];
					for (let i = 0; i < sizes[l]; i++) {
						const k = wIndex(l, i, j);
						const a = base.a[l][i];
						if (l === 0) {
							terms.push(`${unit(l, i)}·${names[k]}`);
							nums.push(`${n(a)} × ${p(w[k])}`);
						} else {
							terms.push(`${names[k]}·${unit(l, i)}`);
							nums.push(`${p(w[k])} × ${n(a)}`);
						}
					}
					const kb = bIndex(l, j);
					return `${zn} = ${terms.join(' + ')} + ${names[kb]} = ${nums.join(' + ')} + ${p(w[kb])} = ${n(base.z[l][j])}`;
				});
				const f = top ? 'σ' : fName;
				const aLines = naming.zs[c].map(
					(zn, j) => `${unit(c, j)} = ${f}(${zn}) = ${f}(${n(base.z[l][j])}) = ${n(base.a[c][j])}`
				);
				if (!top) return [...zLines, ...aLines];
				const y = base.a[c][0];
				return [
					...zLines,
					...aLines,
					`L = −[t·ln ŷ + (1 − t)·ln(1 − ŷ)] = −[${n(T)} × ln ${n(y)} + ${n(1 - T)} × ln ${n(1 - y)}] = ${n(base.loss)}`
				];
			}
			case 'deltaOut':
				return [
					`δₒ = ŷ − t = ${n(base.a[lastCol][0])} − ${n(T)} = ${n(base.delta[nLayers - 1][0])}`
				];
			case 'grad': {
				const l = s.layer;
				const ds = naming.deltas[l + 1];
				const out: string[] = [];
				for (let i = 0; i < sizes[l]; i++)
					for (let j = 0; j < sizes[l + 1]; j++) {
						const k = wIndex(l, i, j);
						out.push(
							`∂L/∂${names[k]} = ${unit(l, i)}·${ds[j]} = ${n(base.a[l][i])} × ${p(base.delta[l][j])} = ${n(G[k])}`
						);
					}
				for (let j = 0; j < sizes[l + 1]; j++) {
					const k = bIndex(l, j);
					out.push(`∂L/∂${names[k]} = ${ds[j]} = ${n(G[k])}`);
				}
				return out;
			}
			case 'delta': {
				const c = s.layer + 1;
				const above = s.layer + 1;
				const fp = chain.activation === 'relu' ? 'ReLU′' : 'σ′';
				const dLines = naming.deltas[c].map((dn, i) => {
					const zn = naming.zs[c][i];
					const sp = slopeValue(c, i);
					const terms: string[] = [];
					const nums: string[] = [];
					for (let k = 0; k < sizes[c + 1]; k++) {
						const wi = wIndex(above, i, k);
						terms.push(`${names[wi]}·${naming.deltas[c + 1][k]}`);
						nums.push(`${p(w[wi])} × ${p(base.delta[above][k])}`);
					}
					const d = n(base.delta[s.layer][i]);
					return terms.length === 1
						? `${dn} = ${terms[0]}·${fp}(${zn}) = ${nums[0]} × ${n(sp)} = ${d}`
						: `${dn} = (${terms.join(' + ')})·${fp}(${zn}) = (${nums.join(' + ')}) × ${n(sp)} = ${d}`;
				});
				return [...naming.zs[c].map((_, i) => slopeLine(c, i)), ...dLines];
			}
			case 'update':
				return [
					...names.map(
						(nm, k) =>
							`${nm} ← ${nm} − η·∂L/∂${nm} = ${n(w[k])} − ${n(eta)} × ${p(G[k])} = ${n(newV[k])}`
					),
					fill(L.lossFrom, { a: n(base.loss), b: n(updated.loss) })
				];
			default:
				return [`x = (${n(X[0])}, ${n(X[1])}),  t = ${n(T)}`];
		}
	});
	const stepTitle = $derived(example === 'chain' ? L.stepTitlesChain[step] : L.stepTitles[step]);
	const stepIntro = $derived(
		example === 'chain'
			? fill(L.stepIntroChain[step], { f: fName, slope: L.slopeOf[chain.activation as HiddenAct] })
			: L.stepIntro[step]
	);
	const vanishNote = $derived(
		mode === 'model' && stepNow.kind === 'delta'
			? example === 'single'
				? L.vanish
				: chain.activation === 'relu'
					? L.vanishRelu
					: L.vanishChain
			: null
	);

	const modeOptions = $derived([
		{ value: 'manual' as const, label: t(lang, 'fit.manual') },
		{ value: 'model' as const, label: t(lang, 'fit.model') }
	]);
	const exampleOptions = $derived([
		{ value: 'single' as const, label: L.exSingle },
		{ value: 'chain' as const, label: L.exChain }
	]);
	const actOptions = $derived(
		(['logistic', 'relu'] as const).map((value) => ({ value, label: L.actNames[value] }))
	);

	let boxWidth = $state(0);
	const chartHeight = $derived(Math.round(Math.min(Math.max(boxWidth * 0.55, 200), 260)));
</script>

<div class="panel sim">
	<div class="topbar">
		<div class="field">
			<span class="label">{t(lang, 'fit.example')}</span>
			<SegmentedControl
				label={t(lang, 'fit.example')}
				options={exampleOptions}
				bind:value={() => example, setExample}
			/>
		</div>
		<p class="note scenario">{example === 'chain' ? L.scenarioChain : L.scenario}</p>
	</div>
	<div class="topbar">
		<div class="field">
			<span class="label">{t(lang, 'fit.mode')}</span>
			<SegmentedControl label={t(lang, 'fit.mode')} options={modeOptions} bind:value={mode} />
		</div>
		{#if example === 'chain'}
			<div class="field">
				<span class="label">{L.hiddenAct}</span>
				<SegmentedControl
					label={L.hiddenAct}
					options={actOptions}
					bind:value={() => activation, setActivation}
				/>
			</div>
		{/if}
	</div>

	<div class="main">
		<div class="netbox">
			<NetworkDiagram
				layers={showNet.layers}
				label={example === 'chain' ? L.netLabelChain : L.netLabel}
				labels={diagramLabels}
				{columnTitles}
				values={diagramValues}
				{emphasis}
				showBias
				height={270}
				selected={mode === 'manual' || step === 0 ? selection : null}
				onselect={mode === 'manual' ? onselect : undefined}
				maxWeight={1}
				format={diagramFmt}
				describeEdge={(wt, c) =>
					fill(L.edgeDesc, {
						w: diagramFmt(wt),
						a: unit(c.layer, c.from),
						b: unit(c.layer + 1, c.to)
					})}
				describeNode={(c) => fill(L.nodeDesc, { n: unit(c.layer, c.index) })}
			/>

			{#if mode === 'manual'}
				<p class="note">{L.pickHint}</p>
				<div class="nudge">
					<h3>{L.selected}: {names[sel]} <span class="where">({whereOf(sel)})</span></h3>
					<Slider
						label={L.nudge}
						bind:value={delta}
						min={-0.5}
						max={0.5}
						step={0.01}
						format={(v) => (v > 0 ? '+' : '') + fmt(lang, v, 2)}
					/>
					<dl class="readout-list tabular">
						<div>
							<dt>{L.lossBefore}</dt>
							<dd>{f4(base.loss)}</dd>
						</div>
						<div>
							<dt>{L.lossAfter}</dt>
							<dd>{f4(nudgedRun.loss)}</dd>
						</div>
						<div>
							<dt>{L.slope}</dt>
							<dd>{estimate === null ? '–' : f4(estimate)}</dd>
						</div>
					</dl>
					{#if estimate === null}<p class="note">{L.nudgeZero}</p>{/if}
					<div class="buttons">
						<Button variant="primary" onclick={save} disabled={estimate === null}>{L.save}</Button>
						<Button onclick={clear}>{L.clear}</Button>
					</div>
					{#if estimates[sel] !== null}
						<p class="note tabular" role="status">
							{fill(L.saved, { v: f4(estimates[sel] as number) })}
						</p>
					{/if}
				</div>
			{:else}
				<div class="controls">
					<Slider
						label={L.eta}
						bind:value={eta}
						min={0.1}
						max={2}
						step={0.05}
						format={(v) => fmt(lang, v, 2)}
					/>
					<div class="buttons">
						<Button variant="primary" onclick={() => stepper.load(LAST + 1)}
							>{step > 0 ? L.again : L.play}</Button
						>
						<Button onclick={() => stepper.load(LAST + 1, { play: false })}>{L.restart}</Button>
					</div>
				</div>
				<PlayControls {stepper} />
			{/if}
		</div>

		<div class="side">
			<div class="score">
				<Scoreboard
					metric={L.scoreMetric}
					yours={closeCount}
					best={K}
					bestLabel={L.bestLabel}
					yoursLabel={L.yoursLabel}
					format={(v) => `${fmt(lang, v, 0)} / ${K}`}
					higherIsBetter
					showGap={false}
					matchedText=""
				/>
				<p class="note">
					{fill(L.passes, { n: saves, count: L.count[K] ?? K, k: K, k1: K + 1 })}
				</p>
			</div>
			{#if example === 'chain'}
				<div class="sizes">
					<table class="tabular">
						<caption>{L.sizeTitle}</caption>
						<thead>
							<tr>
								<th scope="col">{L.colLayer}</th>
								<th scope="col">{L.colYours}</th>
								<th scope="col">{L.colBackprop}</th>
								<th scope="col">{L.colShare}</th>
							</tr>
						</thead>
						<tbody>
							{#each sizeTrue as size, l (l)}
								<tr class:now={mode === 'model' && step === gradStep(steps, l)}>
									<th scope="row">{layerLabel(l)}</th>
									<td>{sizeYours[l] === null ? '–' : f4(sizeYours[l] as number)}</td>
									<td>
										{#if layerRevealed(l)}{f4(size)}{:else}<span class="muted">{L.hidden}</span
											>{/if}
									</td>
									<td>
										{#if layerRevealed(l)}{pct(size / sizeTrue[nLayers - 1])}{:else}<span
												class="muted">{L.hidden}</span
											>{/if}
									</td>
								</tr>
							{/each}
						</tbody>
					</table>
					<p class="note">{L.sizeNote}</p>
					{#if layerRevealed(0)}
						<p class="note">
							{fill(L.otherAct, {
								other: L.actNames[activation === 'relu' ? 'logistic' : 'relu'],
								a: pct(sizeOther[0] / sizeOther[2]),
								b: pct(sizeOther[1] / sizeOther[2])
							})}
						</p>
					{/if}
				</div>
			{/if}
		</div>
	</div>

	{#if mode === 'model'}
		<div class="calc" aria-live="polite">
			<h3>
				{fill(L.stepOf, { i: step, n: LAST })}: {stepTitle}
			</h3>
			<p class="note">{stepIntro}</p>
			<div class="lines">
				{#each lines as ln, i (i)}
					<p class="line tabular">{ln}</p>
				{/each}
			</div>
			{#if vanishNote}<p class="note">{vanishNote}</p>{/if}
		</div>
	{/if}

	<div class="tablewrap">
		<table class="tabular">
			<caption>{L.table}</caption>
			<thead>
				<tr>
					<th scope="col">{L.colParam}</th>
					<th scope="col">{L.colNow}</th>
					<th scope="col">{L.colEst}</th>
					<th scope="col">{L.colTrue}</th>
					{#if mode === 'model' && step === LAST}<th scope="col">{L.colNew}</th>{/if}
				</tr>
			</thead>
			<tbody>
				{#each names as nm, k (k)}
					<tr class:current={k === sel} class:now={justNow(k)}>
						<th scope="row">
							<button type="button" class="pick" aria-pressed={k === sel} onclick={() => choose(k)}>
								<span class="nm">{nm}</span>
								<span class="where">{whereOf(k)}</span>
							</button>
						</th>
						<td>{n(V0[k])}</td>
						<td>{estimates[k] === null ? '–' : f4(estimates[k] as number)}</td>
						<td class:ok={revealed(k) && isClose(estimates[k], k)}>
							{#if revealed(k)}
								{f4(G[k])}
								{#if estimates[k] !== null}
									{#if isClose(estimates[k], k)}
										<span class="mark" role="img" aria-label={L.close}>✓</span>
									{:else}
										<span class="mark" role="img" aria-label={L.far}>✗</span>
									{/if}
								{/if}
							{:else}
								<span class="muted">{L.hidden}</span>
							{/if}
						</td>
						{#if mode === 'model' && step === LAST}<td>{n(newV[k])}</td>{/if}
					</tr>
				{/each}
			</tbody>
		</table>
	</div>
	<p class="note">{L.tableNote}</p>

	<div class="plot" bind:clientWidth={boxWidth}>
		<h3>{fill(L.chartTitle, { name: names[sel] })}</h3>
		<Chart
			label={L.chartLabel}
			height={chartHeight}
			margin={{ top: 10, right: 14, bottom: 40, left: 52 }}
		>
			{#snippet children({ innerWidth, innerHeight })}
				{@const x = scaleLinear().domain([-RANGE, RANGE]).range([0, innerWidth])}
				{@const y = scaleLinear().domain(yDomain).range([innerHeight, 0])}
				<AxisY
					scale={y}
					{innerWidth}
					label={L.yAxis}
					grid
					ticks={5}
					format={(v) => fmt(lang, v, 2)}
				/>
				<AxisX scale={x} {innerHeight} label={L.xAxis} ticks={5} format={(v) => fmt(lang, v, 1)} />
				<Line points={curve} xScale={x} yScale={y} color="var(--series-1)" width={2.5} />
				{#if mode === 'manual' && estimate !== null}
					<Line
						points={lineThrough(estimate)}
						xScale={x}
						yScale={y}
						color="var(--series-3)"
						width={2}
						dashed
					/>
					<circle class="dot3" cx={x(delta)} cy={y(nudgedRun.loss)} r="5.5" />
				{/if}
				{#if tangentKnown}
					<Line
						points={lineThrough(G[sel])}
						xScale={x}
						yScale={y}
						color="var(--series-2)"
						width={2}
						dashed
					/>
				{/if}
				<circle class="dot0" cx={x(0)} cy={y(base.loss)} r="4.5" />
			{/snippet}
		</Chart>
		<Legend items={chartItems} />
		{#if example === 'chain'}<p class="note">{L.chartNoteChain}</p>{/if}
	</div>
</div>

<PythonPanel
	code={example === 'chain'
		? pythonChain({ x: X, t: T, v: V0, activation, learningRate: eta })
		: python({ x: X, t: T, v: V0, learningRate: eta })}
/>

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
	.scenario {
		flex: 1 1 240px;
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
	.main {
		display: grid;
		grid-template-columns: minmax(0, 1.2fr) minmax(0, 1fr);
		gap: 1rem 1.5rem;
		align-items: start;
	}
	.netbox,
	.side {
		min-width: 0;
		display: grid;
		gap: 0.6rem;
	}
	.nudge,
	.controls {
		background: var(--surface-2);
		border-radius: 8px;
		padding: 0.7rem 0.9rem;
		display: grid;
		gap: 0.5rem;
	}
	.where {
		font-weight: 400;
		color: var(--ink-2);
	}
	.readout-list {
		display: grid;
		gap: 0.2rem;
		margin: 0;
	}
	.readout-list div {
		display: flex;
		justify-content: space-between;
		gap: 1rem;
		font-size: 0.9rem;
	}
	.readout-list dt {
		color: var(--ink-2);
	}
	.readout-list dd {
		margin: 0;
		font-weight: 700;
	}
	.buttons {
		display: flex;
		flex-wrap: wrap;
		gap: 0.4rem;
	}
	.tablewrap {
		overflow-x: auto;
	}
	table {
		width: 100%;
		border-collapse: collapse;
		font-size: 0.85rem;
	}
	caption {
		text-align: left;
		font-weight: 700;
		font-size: 0.95rem;
		padding-bottom: 0.3rem;
	}
	th,
	td {
		padding: 0.25rem 0.4rem;
		text-align: right;
		border-bottom: 1px solid var(--border);
		white-space: nowrap;
	}
	thead th {
		color: var(--ink-2);
		font-weight: 600;
		white-space: normal;
		vertical-align: bottom;
	}
	tbody th {
		text-align: left;
		font-weight: 400;
	}
	tr.current {
		background: var(--surface-2);
	}
	tr.now td {
		font-weight: 700;
	}
	.pick {
		all: unset;
		cursor: pointer;
		display: flex;
		gap: 0.5rem;
		padding: 0.1rem 0.2rem;
		border-radius: 4px;
		color: var(--ink);
	}
	.pick:focus-visible {
		outline: 2px solid var(--ink);
		outline-offset: 1px;
	}
	.pick[aria-pressed='true'] .nm {
		font-weight: 700;
		text-decoration: underline;
	}
	.muted {
		color: var(--ink-2);
	}
	.mark {
		margin-left: 0.25rem;
		font-weight: 700;
	}
	.score {
		background: var(--surface-2);
		border-radius: 8px;
		padding: 0.8rem 1rem;
		display: grid;
		gap: 0.5rem;
	}
	.sizes {
		display: grid;
		gap: 0.4rem;
	}
	.calc {
		background: var(--surface-2);
		border-radius: 8px;
		padding: 0.8rem 1rem;
		display: grid;
		gap: 0.5rem;
	}
	.lines {
		display: grid;
		gap: 0.2rem;
		overflow-x: auto;
	}
	.line {
		margin: 0;
		font-size: 0.9rem;
	}
	.plot {
		min-width: 0;
		display: grid;
		gap: 0.25rem;
	}
	.dot3 {
		fill: var(--series-3);
		stroke: var(--surface);
		stroke-width: 1.5;
	}
	.dot0 {
		fill: var(--series-1);
		stroke: var(--surface);
		stroke-width: 1.5;
	}
	@media (max-width: 720px) {
		.main {
			grid-template-columns: minmax(0, 1fr);
		}
	}
</style>

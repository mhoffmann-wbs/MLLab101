<script lang="ts">
	import { untrack } from 'svelte';
	import { scaleLinear } from 'd3';
	import { currentLang, fmt, t } from '#lib/i18n/index.ts';
	import { backprop, type Mlp } from '#lib/ml/nn.ts';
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
	import { python } from './python.ts';

	/** One training example and the fixed start weights (w₁₁, w₁₂, w₂₁, w₂₂, b₁, b₂, v₁, v₂, c). */
	const X = [1, 0.5];
	const T = 1;
	const V0 = [0.5, -0.3, 0.8, 0.2, 0.1, -0.2, 0.6, -0.4, 0.1];
	const TOLERANCE = 0.1;
	const NAMES = ['w₁₁', 'w₁₂', 'w₂₁', 'w₂₂', 'b₁', 'b₂', 'v₁', 'v₂', 'c'];
	/** Last step of the walkthrough. */
	const LAST = 7;

	const text = {
		en: {
			where: [
				'x₁ → h₁',
				'x₁ → h₂',
				'x₂ → h₁',
				'x₂ → h₂',
				'bias of h₁',
				'bias of h₂',
				'h₁ → output',
				'h₂ → output',
				'bias of the output'
			],
			scenario:
				'One training example: input x = (1, 0.5), target t = 1. Sigmoid hidden units, sigmoid output, log loss.',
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
				'Forward passes you used for your nudges: {n}. All nine gradients by nudging need 9 + 1 = 10 forward passes; backpropagation needs one forward and one backward pass, whatever the number of weights.',
			netLabel:
				'The 2-2-1 network with its weights and the numbers of the current pass. Solid blue edges are positive weights, dashed grey ones negative.',
			colInput: 'input',
			colHidden: 'hidden',
			colOut: 'output',
			edgeDesc: 'Weight {w}, from {a} to {b}',
			nodeDesc: 'Unit {n}',
			chartTitle: 'Loss while you nudge {name}',
			chartLabel:
				'Line chart of the loss as the selected weight is moved by Δw between −0.5 and 0.5, with your secant and, once known, the true tangent.',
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
			vanish:
				'Notice σ′ = h(1 − h) is at most 0.25, and close to 0 when h is near 0 or 1. Each sigmoid layer shrinks the signal going back.',
			lossFrom: 'loss: {a} → {b}'
		},
		de: {
			where: [
				'x₁ → h₁',
				'x₁ → h₂',
				'x₂ → h₁',
				'x₂ → h₂',
				'Bias von h₁',
				'Bias von h₂',
				'h₁ → Ausgabe',
				'h₂ → Ausgabe',
				'Bias der Ausgabe'
			],
			scenario:
				'Ein Trainingsbeispiel: Eingabe x = (1, 0,5), Ziel t = 1. Sigmoid-Neuronen in der Mitte, Sigmoid am Ausgang, Log-Loss.',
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
				'Vorwärtsdurchläufe, die du für deine Anstöße gebraucht hast: {n}. Alle neun Gradienten durch Anstoßen brauchen 9 + 1 = 10 Vorwärtsdurchläufe; Backpropagation braucht einen Vorwärts- und einen Rückwärtsdurchlauf, egal wie viele Gewichte es gibt.',
			netLabel:
				'Das 2-2-1-Netz mit seinen Gewichten und den Zahlen des aktuellen Durchlaufs. Durchgezogene blaue Kanten sind positive Gewichte, gestrichelte graue negative.',
			colInput: 'Eingabe',
			colHidden: 'versteckt',
			colOut: 'Ausgabe',
			edgeDesc: 'Gewicht {w}, von {a} nach {b}',
			nodeDesc: 'Neuron {n}',
			chartTitle: 'Loss, wenn du {name} anstößt',
			chartLabel:
				'Liniendiagramm des Loss, wenn das gewählte Gewicht um Δw zwischen −0,5 und 0,5 verschoben wird, mit deiner Sekante und, sobald bekannt, der wahren Tangente.',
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
			vanish:
				'Beachte: σ′ = h(1 − h) ist höchstens 0,25 und fast 0, wenn h nahe 0 oder 1 liegt. Jede Sigmoid-Schicht schwächt das Signal auf dem Rückweg ab.',
			lossFrom: 'Loss: {a} → {b}'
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
	const diagramFmt = (v: number) => fmt(lang, v, 2);

	// --- the network as a flat vector of the nine parameters ---
	const mk = (v: number[]): Mlp => ({
		activation: 'logistic',
		output: 'logistic',
		layers: [
			{
				W: [
					[v[0], v[1]],
					[v[2], v[3]]
				],
				b: [v[4], v[5]]
			},
			{ W: [[v[6]], [v[7]]], b: [v[8]] }
		]
	});
	const run = (v: number[]) => backprop(mk(v), X, [T]);
	const gradVec = (b: ReturnType<typeof backprop>) => [
		b.grads[0].W[0][0],
		b.grads[0].W[0][1],
		b.grads[0].W[1][0],
		b.grads[0].W[1][1],
		b.grads[0].b[0],
		b.grads[0].b[1],
		b.grads[1].W[0][0],
		b.grads[1].W[1][0],
		b.grads[1].b[0]
	];
	const base = run(V0);
	const G = gradVec(base);
	const [z1, z2] = base.z[0];
	const [h1, h2] = base.a[1];
	const zo = base.z[1][0];
	const yhat = base.a[2][0];
	const dO = base.delta[1][0];
	const [d1, d2] = base.delta[0];

	// --- state ---
	let mode = $state<'manual' | 'model'>('manual');
	let sel = $state(6);
	let delta = $state(0.1);
	let estimates = $state<(number | null)[]>(Array(9).fill(null));
	let saves = $state(0);
	let eta = $state(0.5);
	const stepper = new Stepper({ interval: 900 });
	$effect(() => {
		untrack(() => stepper.load(LAST + 1, { play: false }));
	});
	$effect(() => () => stepper.pause());
	const step = $derived(stepper.index);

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
		estimates = Array(9).fill(null);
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
	const knownFrom = (k: number) => (k >= 6 ? 4 : 6);
	const revealed = (k: number) => mode === 'model' && step >= knownFrom(k);
	const justNow = (k: number) => mode === 'model' && step === knownFrom(k);

	const tangentKnown = $derived(revealed(sel));

	// --- diagram ---
	const showNet = $derived(mode === 'manual' ? mk(nudged) : step === LAST ? mk(newV) : mk(V0));
	const hiddenShown = $derived(mode === 'manual' || step >= 1);
	const outShown = $derived(mode === 'manual' || step >= 2);
	const passShown = $derived(mode === 'manual' ? nudgedRun : step === LAST ? updated : base);
	const diagramValues = $derived<(number | undefined)[][]>([
		X,
		hiddenShown ? passShown.a[1] : [undefined, undefined],
		outShown ? passShown.a[2] : [undefined]
	]);
	const emphasis = $derived.by(() => {
		if (mode === 'manual') return undefined;
		const all = () => true;
		const none = () => false;
		switch (step) {
			case 1:
				return {
					edges: (c: { layer: number }) => c.layer === 0,
					nodes: (c: { layer: number }) => c.layer < 2
				};
			case 2:
				return {
					edges: (c: { layer: number }) => c.layer === 1,
					nodes: (c: { layer: number }) => c.layer > 0
				};
			case 3:
				return { edges: none, nodes: (c: { layer: number }) => c.layer === 2 };
			case 4:
				return {
					edges: (c: { layer: number }) => c.layer === 1,
					nodes: (c: { layer: number }) => c.layer > 0
				};
			case 5:
				return {
					edges: (c: { layer: number }) => c.layer === 1,
					nodes: (c: { layer: number }) => c.layer > 0
				};
			case 6:
				return {
					edges: (c: { layer: number }) => c.layer === 0,
					nodes: (c: { layer: number }) => c.layer < 2
				};
			default:
				return step === 0 ? undefined : { edges: all, nodes: all };
		}
	});

	// Diagram selection <-> parameter index
	const selection = $derived<NetworkSelection>(
		sel < 4
			? { kind: 'edge', layer: 0, from: Math.floor(sel / 2), to: sel % 2 }
			: sel < 6
				? { kind: 'node', layer: 1, index: sel - 4 }
				: sel < 8
					? { kind: 'edge', layer: 1, from: sel - 6, to: 0 }
					: { kind: 'node', layer: 2, index: 0 }
	);
	function onselect(s: NetworkSelection) {
		if (s.kind === 'edge') choose(s.layer === 0 ? s.from * 2 + s.to : 6 + s.from);
		else if (s.layer === 1) choose(4 + s.index);
		else if (s.layer === 2) choose(8);
	}
	const unit = (l: number, i: number) => (l === 0 ? `x${'₁₂'[i]}` : l === 1 ? `h${'₁₂'[i]}` : 'ŷ');

	// --- chart: loss against the nudge of the selected weight ---
	const RANGE = 0.5;
	const curve = $derived(
		Array.from({ length: 51 }, (_, i) => {
			const d = -RANGE + (i * 2 * RANGE) / 50;
			return { x: d, y: run(V0.map((v, k) => (k === sel ? v + d : v))).loss };
		})
	);
	const yDomain = $derived.by(() => {
		const ys = curve.map((c) => c.y);
		const lo = Math.min(...ys);
		const hi = Math.max(...ys);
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

	// --- the walkthrough text ---
	const lines = $derived.by((): string[] => {
		const w = V0;
		const [x1, x2] = X;
		const G_ = G;
		switch (step) {
			case 1:
				return [
					`z₁ = x₁·w₁₁ + x₂·w₂₁ + b₁ = ${n(x1)} × ${p(w[0])} + ${n(x2)} × ${p(w[2])} + ${p(w[4])} = ${n(z1)}`,
					`z₂ = x₁·w₁₂ + x₂·w₂₂ + b₂ = ${n(x1)} × ${p(w[1])} + ${n(x2)} × ${p(w[3])} + ${p(w[5])} = ${n(z2)}`,
					`h₁ = σ(z₁) = σ(${n(z1)}) = ${n(h1)}`,
					`h₂ = σ(z₂) = σ(${n(z2)}) = ${n(h2)}`
				];
			case 2:
				return [
					`zₒ = v₁·h₁ + v₂·h₂ + c = ${p(w[6])} × ${n(h1)} + ${p(w[7])} × ${n(h2)} + ${p(w[8])} = ${n(zo)}`,
					`ŷ = σ(zₒ) = σ(${n(zo)}) = ${n(yhat)}`,
					`L = −[t·ln ŷ + (1 − t)·ln(1 − ŷ)] = −[${n(T)} × ln ${n(yhat)} + ${n(1 - T)} × ln ${n(1 - yhat)}] = ${n(base.loss)}`
				];
			case 3:
				return [`δₒ = ŷ − t = ${n(yhat)} − ${n(T)} = ${n(dO)}`];
			case 4:
				return [
					`∂L/∂v₁ = h₁·δₒ = ${n(h1)} × ${p(dO)} = ${n(G_[6])}`,
					`∂L/∂v₂ = h₂·δₒ = ${n(h2)} × ${p(dO)} = ${n(G_[7])}`,
					`∂L/∂c = δₒ = ${n(G_[8])}`
				];
			case 5:
				return [
					`σ′(z₁) = h₁(1 − h₁) = ${n(h1)} × ${n(1 - h1)} = ${n(h1 * (1 - h1))}`,
					`σ′(z₂) = h₂(1 − h₂) = ${n(h2)} × ${n(1 - h2)} = ${n(h2 * (1 - h2))}`,
					`δ₁ = v₁·δₒ·σ′(z₁) = ${p(w[6])} × ${p(dO)} × ${n(h1 * (1 - h1))} = ${n(d1)}`,
					`δ₂ = v₂·δₒ·σ′(z₂) = ${p(w[7])} × ${p(dO)} × ${n(h2 * (1 - h2))} = ${n(d2)}`
				];
			case 6:
				return [
					`∂L/∂w₁₁ = x₁·δ₁ = ${n(x1)} × ${p(d1)} = ${n(G_[0])}`,
					`∂L/∂w₁₂ = x₁·δ₂ = ${n(x1)} × ${p(d2)} = ${n(G_[1])}`,
					`∂L/∂w₂₁ = x₂·δ₁ = ${n(x2)} × ${p(d1)} = ${n(G_[2])}`,
					`∂L/∂w₂₂ = x₂·δ₂ = ${n(x2)} × ${p(d2)} = ${n(G_[3])}`,
					`∂L/∂b₁ = δ₁ = ${n(G_[4])}`,
					`∂L/∂b₂ = δ₂ = ${n(G_[5])}`
				];
			case 7:
				return [
					...NAMES.map(
						(nm, k) =>
							`${nm} ← ${nm} − η·∂L/∂${nm} = ${n(w[k])} − ${n(eta)} × ${p(G_[k])} = ${n(newV[k])}`
					),
					fill(L.lossFrom, { a: n(base.loss), b: n(updated.loss) })
				];
			default:
				return [`x = (${n(X[0])}, ${n(X[1])}),  t = ${n(T)}`];
		}
	});

	const modeOptions = $derived([
		{ value: 'manual' as const, label: t(lang, 'fit.manual') },
		{ value: 'model' as const, label: t(lang, 'fit.model') }
	]);

	let boxWidth = $state(0);
	const chartHeight = $derived(Math.round(Math.min(Math.max(boxWidth * 0.55, 200), 260)));
</script>

<div class="panel sim">
	<div class="topbar">
		<div class="field">
			<span class="label">{t(lang, 'fit.mode')}</span>
			<SegmentedControl label={t(lang, 'fit.mode')} options={modeOptions} bind:value={mode} />
		</div>
		<p class="note scenario">{L.scenario}</p>
	</div>

	<div class="main">
		<div class="netbox">
			<NetworkDiagram
				layers={showNet.layers}
				label={L.netLabel}
				labels={[[`x₁ = ${n(X[0])}`, `x₂ = ${n(X[1])}`], ['h₁', 'h₂'], ['ŷ']]}
				columnTitles={[L.colInput, L.colHidden, L.colOut]}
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
					<h3>{L.selected}: {NAMES[sel]} <span class="where">({L.where[sel]})</span></h3>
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
					best={9}
					bestLabel={L.bestLabel}
					yoursLabel={L.yoursLabel}
					format={(v) => `${fmt(lang, v, 0)} / 9`}
					higherIsBetter
					showGap={false}
					matchedText=""
				/>
				<p class="note">{fill(L.passes, { n: saves })}</p>
			</div>
		</div>
	</div>

	{#if mode === 'model'}
		<div class="calc" aria-live="polite">
			<h3>
				{fill(L.stepOf, { i: step, n: LAST })}: {L.stepTitles[step]}
			</h3>
			<p class="note">{L.stepIntro[step]}</p>
			<div class="lines">
				{#each lines as ln, i (i)}
					<p class="line tabular">{ln}</p>
				{/each}
			</div>
			{#if step === 5}<p class="note">{L.vanish}</p>{/if}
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
				{#each NAMES as nm, k (nm)}
					<tr class:current={k === sel} class:now={justNow(k)}>
						<th scope="row">
							<button type="button" class="pick" aria-pressed={k === sel} onclick={() => choose(k)}>
								<span class="nm">{nm}</span>
								<span class="where">{L.where[k]}</span>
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
		<h3>{fill(L.chartTitle, { name: NAMES[sel] })}</h3>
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
	</div>
</div>

<PythonPanel code={python({ x: X, t: T, v: V0, learningRate: eta })} />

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

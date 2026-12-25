<script lang="ts">
	import { untrack } from 'svelte';
	import { scaleLinear } from 'd3';
	import { currentLang, fmt, t } from '#lib/i18n/index.ts';
	import { stairwell, STAIRWELL_BOUNDS } from '#lib/data/neural.ts';
	import {
		forward,
		mlpAccuracy,
		mlpLoss,
		predictOutput,
		targetRows,
		trainPath,
		type Activation,
		type Mlp
	} from '#lib/ml/nn.ts';
	import Chart from '#lib/viz/Chart.svelte';
	import AxisX from '#lib/viz/AxisX.svelte';
	import AxisY from '#lib/viz/AxisY.svelte';
	import Line from '#lib/viz/Line.svelte';
	import RuleY from '#lib/viz/RuleY.svelte';
	import Legend from '#lib/viz/Legend.svelte';
	import DecisionRegion from '#lib/viz/DecisionRegion.svelte';
	import NetworkDiagram, { type NetworkSelection } from '#lib/viz/NetworkDiagram.svelte';
	import Slider from '#lib/ui/Slider.svelte';
	import Button from '#lib/ui/Button.svelte';
	import SegmentedControl from '#lib/ui/SegmentedControl.svelte';
	import Scoreboard from '#lib/ui/Scoreboard.svelte';
	import PlayControls from '#lib/ui/PlayControls.svelte';
	import { Stepper } from '#lib/ui/stepper.svelte.ts';
	import PythonPanel from '#lib/python/PythonPanel.svelte';
	import { python } from './python.ts';
	import { clipLine } from './circle.ts';
	import CircleSquare from './CircleSquare.svelte';

	const EPOCHS = 400;
	/** Playback shows every STRIDE-th epoch (and the last one). */
	const STRIDE = 4;
	const [DOM_X, DOM_Y] = STAIRWELL_BOUNDS;
	const X = stairwell.map((p) => [p.x1, p.x2]);
	const labels = stairwell.map((p) => p.label);
	const Y = targetRows('logistic', labels);

	/** A start that is not a solution: two of four points right, loss well above zero. */
	const START = () => ({
		W: [
			[1, -1],
			[-1, 1]
		],
		b1: [0.5, 0.5],
		w2: [1, 1],
		b2: -1
	});

	const text = {
		en: {
			exXor: 'Stairwell light (XOR)',
			exCircle: 'Sprinkler (circle)',
			scenarioXor:
				'Two switches for one light: it is on when exactly one switch is up. Four points, and no straight line separates on from off.',
			scenarioCircle:
				'A sprinkler in the middle of a 10 × 10 m lawn waters a circle of radius 3.5 m. 100 soil sensors say wet or dry. How many hidden units does a network need to draw the circle?',
			hiddenAct: 'Activation of the hidden layer',
			act: { step: 'Step', logistic: 'Sigmoid', tanh: 'tanh', relu: 'ReLU', identity: 'None' },
			h1: 'Hidden unit h₁',
			h2: 'Hidden unit h₂',
			out: 'Output neuron',
			fromX1: 'weight from x₁',
			fromX2: 'weight from x₂',
			fromH1: 'weight from h₁',
			fromH2: 'weight from h₂',
			bias: 'bias',
			pick: 'Or click an edge or a unit in the network and set it here:',
			picked: 'Selected',
			pickNone: 'Nothing selected yet.',
			unitNames: { h1: 'bias of h₁', h2: 'bias of h₂', out: 'bias of the output' },
			edgeName: '{a} → {b}',
			reset: 'Start again',
			zeros: 'Set all weights to 0',
			optimizer: 'Optimiser',
			opt: { adam: 'Adam', sgd: 'Gradient descent' },
			lr: 'Learning rate',
			run: 'Let the algorithm fit',
			rerun: 'Run again from your weights',
			startNote: 'The algorithm starts from the weights you set in the You mode.',
			epoch: 'Epoch {e} of {n}',
			algoFinal: 'Algorithm after {n} epochs',
			inputSpace: 'Input space: the switches',
			hiddenSpace: 'Hidden space: what the output neuron sees',
			xAxis: 'x₁ bottom switch',
			yAxis: 'x₂ top switch',
			inputChart:
				'Input space of the two switches with the four points, the shaded decision region of the whole network and the lines h₁ and h₂ where each hidden unit changes sides.',
			hiddenChart:
				'Hidden space: the four points after the hidden layer, plotted by h₁ and h₂, with the output neuron’s decision line.',
			legOff: 'light off (circle)',
			legOn: 'light on (square)',
			legBound: 'P(on) = 50 %',
			legH1: 'h₁ changes sides',
			legH2: 'h₂ changes sides',
			shading: 'Shading: blue means off, orange means on, white means 50 : 50.',
			wrongNote: 'A ring marks a point on the wrong side.',
			network: 'The network',
			netLabel:
				'The 2-2-1 network with its current weights. Solid blue edges are positive weights, dashed grey ones negative; thicker means larger.',
			colInput: 'input',
			colHidden: 'hidden',
			colOut: 'output',
			outLabel: 'P(on)',
			inputPick: 'Input fed through the network',
			logLoss: 'Log loss',
			correct: 'Correct',
			edgeDesc: 'Weight {w}, from {a} to {b}',
			nodeDesc: 'Unit {n}',
			lossChart:
				'Line chart of the log loss after each epoch, with the current epoch marked and a reference line at ln 2.',
			lossTitle: 'Log loss per epoch',
			epochAxis: 'epoch',
			noteStep:
				'The step function is flat wherever it is defined, so its slope is 0 and no gradient reaches the hidden weights: they stay exactly where you put them. Only the output neuron can still learn.',
			noteIdentity:
				'Without a bend, the hidden layer only mixes the inputs linearly, so the whole network is one straight line in disguise. The best it can reach on XOR is log loss ln 2 ≈ 0.693, a constant 50 %.',
			noteSymmetry:
				'Both hidden units are identical. They get identical gradients, so they stay identical: the network behaves as if it had one hidden unit. Change a weight to break the symmetry.',
			ln2: 'ln 2'
		},
		de: {
			exXor: 'Treppenhauslicht (XOR)',
			exCircle: 'Rasensprenger (Kreis)',
			scenarioXor:
				'Zwei Schalter für ein Licht: Es brennt, wenn genau ein Schalter oben ist. Vier Punkte, und keine Gerade trennt an von aus.',
			scenarioCircle:
				'Ein Rasensprenger in der Mitte eines Rasens von 10 × 10 m bewässert einen Kreis mit 3,5 m Radius. 100 Bodensensoren melden nass oder trocken. Wie viele versteckte Neuronen braucht ein Netz, um den Kreis zu zeichnen?',
			hiddenAct: 'Aktivierung der versteckten Schicht',
			act: { step: 'Stufe', logistic: 'Sigmoid', tanh: 'tanh', relu: 'ReLU', identity: 'Keine' },
			h1: 'Verstecktes Neuron h₁',
			h2: 'Verstecktes Neuron h₂',
			out: 'Ausgabeneuron',
			fromX1: 'Gewicht von x₁',
			fromX2: 'Gewicht von x₂',
			fromH1: 'Gewicht von h₁',
			fromH2: 'Gewicht von h₂',
			bias: 'Bias',
			pick: 'Oder klick im Netz auf eine Kante oder ein Neuron und stell es hier ein:',
			picked: 'Ausgewählt',
			pickNone: 'Noch nichts ausgewählt.',
			unitNames: { h1: 'Bias von h₁', h2: 'Bias von h₂', out: 'Bias der Ausgabe' },
			edgeName: '{a} → {b}',
			reset: 'Neu starten',
			zeros: 'Alle Gewichte auf 0',
			optimizer: 'Optimierer',
			opt: { adam: 'Adam', sgd: 'Gradientenabstieg' },
			lr: 'Lernrate',
			run: 'Algorithmus anpassen lassen',
			rerun: 'Nochmal von deinen Gewichten starten',
			startNote: 'Der Algorithmus startet mit den Gewichten, die du im Modus Du eingestellt hast.',
			epoch: 'Epoche {e} von {n}',
			algoFinal: 'Algorithmus nach {n} Epochen',
			inputSpace: 'Eingaberaum: die Schalter',
			hiddenSpace: 'Versteckter Raum: was das Ausgabeneuron sieht',
			xAxis: 'x₁ unterer Schalter',
			yAxis: 'x₂ oberer Schalter',
			inputChart:
				'Eingaberaum der beiden Schalter mit den vier Punkten, der eingefärbten Entscheidungsregion des ganzen Netzes und den Linien h₁ und h₂, an denen jedes versteckte Neuron die Seite wechselt.',
			hiddenChart:
				'Versteckter Raum: die vier Punkte nach der versteckten Schicht, aufgetragen nach h₁ und h₂, mit der Entscheidungslinie des Ausgabeneurons.',
			legOff: 'Licht aus (Kreis)',
			legOn: 'Licht an (Quadrat)',
			legBound: 'P(an) = 50 %',
			legH1: 'h₁ wechselt die Seite',
			legH2: 'h₂ wechselt die Seite',
			shading: 'Färbung: Blau steht für aus, Orange für an, Weiß für 50 : 50.',
			wrongNote: 'Ein Ring markiert einen Punkt auf der falschen Seite.',
			network: 'Das Netz',
			netLabel:
				'Das 2-2-1-Netz mit den aktuellen Gewichten. Durchgezogene blaue Kanten sind positive Gewichte, gestrichelte graue negative; dicker heißt größer.',
			colInput: 'Eingabe',
			colHidden: 'versteckt',
			colOut: 'Ausgabe',
			outLabel: 'P(an)',
			inputPick: 'Eingabe, die durchs Netz läuft',
			logLoss: 'Log-Loss',
			correct: 'Richtig',
			edgeDesc: 'Gewicht {w}, von {a} nach {b}',
			nodeDesc: 'Neuron {n}',
			lossChart:
				'Liniendiagramm des Log-Loss nach jeder Epoche, mit markierter aktueller Epoche und einer Referenzlinie bei ln 2.',
			lossTitle: 'Log-Loss pro Epoche',
			epochAxis: 'Epoche',
			noteStep:
				'Die Stufenfunktion ist überall, wo sie definiert ist, flach, ihre Steigung ist also 0 und kein Gradient erreicht die versteckten Gewichte: Sie bleiben genau dort, wo du sie hingestellt hast. Nur das Ausgabeneuron kann noch lernen.',
			noteIdentity:
				'Ohne Knick mischt die versteckte Schicht die Eingaben nur linear, das ganze Netz ist also eine verkleidete Gerade. Mehr als Log-Loss ln 2 ≈ 0,693 ist bei XOR nicht drin, nämlich konstant 50 %.',
			noteSymmetry:
				'Beide versteckten Neuronen sind identisch. Sie bekommen identische Gradienten und bleiben deshalb identisch: Das Netz verhält sich, als hätte es nur ein verstecktes Neuron. Ändere ein Gewicht, um die Symmetrie zu brechen.',
			ln2: 'ln 2'
		}
	};

	const lang = $derived(currentLang());
	const L = $derived(text[lang]);
	const fill = (s: string, vars: Record<string, string | number>) =>
		s.replace(/\{(\w+)\}/g, (_, k) => String(vars[k]));

	let example = $state<'xor' | 'circle'>('xor');
	let circleCode = $state('');
	let mode = $state<'manual' | 'model'>('manual');
	let activation = $state<Activation>('tanh');
	let w = $state(START());
	let optimizer = $state<'adam' | 'sgd'>('adam');
	let lr = $state({ adam: 0.1, sgd: 0.5 });
	let inputIdx = $state<'0' | '1' | '2' | '3'>('1');
	let selection = $state<NetworkSelection | null>(null);
	const stepper = new Stepper({ interval: 50 });

	const mk = (a: Activation, v: typeof w): Mlp => ({
		activation: a,
		output: 'logistic',
		layers: [
			{ W: v.W.map((r) => [...r]), b: [...v.b1] },
			{ W: v.w2.map((x) => [x]), b: [v.b2] }
		]
	});
	const yours = $derived(mk(activation, w));
	const loss = (net: Mlp) => mlpLoss(net, X, Y, 0);

	// The algorithm's whole run is cheap (4 points, 9 weights), so it is always ready to compare with.
	const fullPath = $derived(
		trainPath(yours, X, Y, {
			optimizer: { kind: optimizer, learningRate: lr[optimizer] },
			epochs: EPOCHS
		})
	);
	const epochsShown = $derived(
		Array.from({ length: EPOCHS + 1 }, (_, i) => i).filter((i) => i % STRIDE === 0 || i === EPOCHS)
	);
	const finalStep = $derived(fullPath[EPOCHS]);
	const stepNow = $derived(fullPath[epochsShown[Math.min(stepper.index, epochsShown.length - 1)]]);
	const epochNow = $derived(epochsShown[Math.min(stepper.index, epochsShown.length - 1)]);

	$effect(() => {
		const n = epochsShown.length;
		void fullPath;
		untrack(() => stepper.load(n, { play: false }));
	});
	$effect(() => () => stepper.pause());

	const showingAlgo = $derived(mode === 'model');
	const shown = $derived(showingAlgo ? stepNow.net : yours);
	const shownLoss = $derived(showingAlgo ? stepNow.loss : loss(yours));
	const shownCorrect = $derived(Math.round(mlpAccuracy(shown, X, labels) * 4));
	const bestCorrect = $derived(Math.round(mlpAccuracy(finalStep.net, X, labels) * 4));

	const pOn = (net: Mlp, x1: number, x2: number) => predictOutput(net, [x1, x2])[0];
	const hOf = (net: Mlp, i: number) => forward(net, X[i]).a[1];
	const pass = $derived(forward(shown, X[Number(inputIdx)]));
	const wrong = $derived(
		stairwell.map((p, i) => (pOn(shown, p.x1, p.x2) > 0.5 ? 1 : 0) !== labels[i])
	);

	const symmetric = $derived.by(() => {
		const [l1, l2] = shown.layers;
		return l1.W.every((r) => r[0] === r[1]) && l1.b[0] === l1.b[1] && l2.W[0][0] === l2.W[1][0];
	});

	// --- the selected parameter (click in the diagram) ---
	interface Ref {
		name: string;
		get: () => number;
		set: (v: number) => void;
	}
	const unit = (l: number, i: number) => (l === 0 ? `x${'₁₂'[i]}` : l === 1 ? `h${'₁₂'[i]}` : 'ŷ');
	function refOf(s: NetworkSelection | null): Ref | null {
		if (!s) return null;
		if (s.kind === 'edge') {
			const name = fill(L.edgeName, { a: unit(s.layer, s.from), b: unit(s.layer + 1, s.to) });
			return s.layer === 0
				? { name, get: () => w.W[s.from][s.to], set: (v) => (w.W[s.from][s.to] = v) }
				: { name, get: () => w.w2[s.from], set: (v) => (w.w2[s.from] = v) };
		}
		if (s.layer === 1)
			return {
				name: L.unitNames[s.index === 0 ? 'h1' : 'h2'],
				get: () => w.b1[s.index],
				set: (v) => (w.b1[s.index] = v)
			};
		if (s.layer === 2) return { name: L.unitNames.out, get: () => w.b2, set: (v) => (w.b2 = v) };
		return null;
	}
	const selRef = $derived(refOf(selection));

	function reset() {
		stepper.pause();
		w = START();
		activation = 'tanh';
		optimizer = 'adam';
		lr = { adam: 0.1, sgd: 0.5 };
		selection = null;
	}
	function zeros() {
		w = {
			W: [
				[0, 0],
				[0, 0]
			],
			b1: [0, 0],
			w2: [0, 0],
			b2: 0
		};
	}
	function run() {
		stepper.load(epochsShown.length);
	}
	function setExample(next: 'xor' | 'circle') {
		if (next === example) return;
		stepper.pause();
		stepper.load(epochsShown.length, { play: false });
		example = next;
	}
	const exampleOptions = $derived([
		{ value: 'xor' as const, label: L.exXor },
		{ value: 'circle' as const, label: L.exCircle }
	]);

	// --- charts ---
	let boxWidth = $state(0);
	const chartHeight = $derived(Math.round(Math.min(Math.max(boxWidth * 0.95, 250), 340)));
	const chartMargin = { top: 12, right: 14, bottom: 42, left: 44 };

	const hiddenLines = $derived(
		[0, 1].map((j) => {
			const l = shown.layers[0];
			return clipLine(l.W[0][j], l.W[1][j], l.b[j], DOM_X, DOM_Y);
		})
	);
	const hiddenDomain = $derived.by(() => {
		const hs = [0, 1, 2, 3].flatMap((i) => hOf(shown, i));
		const lo = Math.floor((Math.min(0, ...hs) - 0.25) * 2) / 2;
		const hi = Math.ceil((Math.max(1, ...hs) + 0.25) * 2) / 2;
		return [lo, hi];
	});
	const outProb = (h1: number, h2: number) => {
		const l = shown.layers[1];
		const z = l.b[0] + h1 * l.W[0][0] + h2 * l.W[1][0];
		return 1 / (1 + Math.exp(-z));
	};

	const lossTop = $derived(Math.max(0.8, ...fullPath.map((s) => s.loss)) * 1.05);

	const modeOptions = $derived([
		{ value: 'manual' as const, label: t(lang, 'fit.manual') },
		{ value: 'model' as const, label: t(lang, 'fit.model') }
	]);
	const actOptions = $derived(
		(['step', 'logistic', 'tanh', 'relu', 'identity'] as Activation[]).map((value) => ({
			value,
			label: L.act[value]
		}))
	);
	const optOptions = $derived([
		{ value: 'adam' as const, label: L.opt.adam },
		{ value: 'sgd' as const, label: L.opt.sgd }
	]);
	const inputOptions = [
		{ value: '0' as const, label: '(0, 0)' },
		{ value: '1' as const, label: '(0, 1)' },
		{ value: '2' as const, label: '(1, 0)' },
		{ value: '3' as const, label: '(1, 1)' }
	];
	const legendItems = $derived([
		{ label: L.legOff, color: 'var(--series-1)', kind: 'dot' as const },
		{ label: L.legOn, color: 'var(--series-2)', kind: 'dot' as const },
		{ label: L.legH1, color: 'var(--series-7)' },
		{ label: L.legH2, color: 'var(--series-5)', dashed: true },
		{ label: L.legBound, color: 'var(--ink)' }
	]);
	const fmtLoss = (v: number) => fmt(lang, v, 3);
	const f1 = (v: number) => fmt(lang, v, 1);
	const diagramFmt = (v: number) => fmt(lang, v, 2);

	const groups = $derived([
		{
			title: L.h1,
			rows: [
				{ label: L.fromX1, get: () => w.W[0][0], set: (v: number) => (w.W[0][0] = v) },
				{ label: L.fromX2, get: () => w.W[1][0], set: (v: number) => (w.W[1][0] = v) },
				{ label: L.bias, get: () => w.b1[0], set: (v: number) => (w.b1[0] = v) }
			]
		},
		{
			title: L.h2,
			rows: [
				{ label: L.fromX1, get: () => w.W[0][1], set: (v: number) => (w.W[0][1] = v) },
				{ label: L.fromX2, get: () => w.W[1][1], set: (v: number) => (w.W[1][1] = v) },
				{ label: L.bias, get: () => w.b1[1], set: (v: number) => (w.b1[1] = v) }
			]
		},
		{
			title: L.out,
			rows: [
				{ label: L.fromH1, get: () => w.w2[0], set: (v: number) => (w.w2[0] = v) },
				{ label: L.fromH2, get: () => w.w2[1], set: (v: number) => (w.w2[1] = v) },
				{ label: L.bias, get: () => w.b2, set: (v: number) => (w.b2 = v) }
			]
		}
	]);
</script>

<div class="panel sim">
	<div class="example">
		<div class="field">
			<span class="label">{t(lang, 'fit.example')}</span>
			<SegmentedControl
				label={t(lang, 'fit.example')}
				options={exampleOptions}
				bind:value={() => example, setExample}
			/>
		</div>
		<p class="note scenario">{example === 'circle' ? L.scenarioCircle : L.scenarioXor}</p>
	</div>
	<div class="topbar">
		<div class="field">
			<span class="label">{t(lang, 'fit.mode')}</span>
			<SegmentedControl label={t(lang, 'fit.mode')} options={modeOptions} bind:value={mode} />
		</div>
		{#if example === 'xor'}
			<div class="field">
				<span class="label">{L.hiddenAct}</span>
				<SegmentedControl label={L.hiddenAct} options={actOptions} bind:value={activation} />
			</div>
		{/if}
	</div>

	{#if example === 'circle'}
		<CircleSquare {mode} bind:code={circleCode} />
	{:else}
		{#if mode === 'manual'}
			<div class="groups">
				{#each groups as g (g.title)}
					<div class="group" role="group" aria-label={g.title}>
						<h3>{g.title}</h3>
						{#each g.rows as r (r.label)}
							<Slider
								label={r.label}
								bind:value={r.get, r.set}
								min={-10}
								max={10}
								step={0.1}
								format={f1}
							/>
						{/each}
					</div>
				{/each}
			</div>
			<div class="buttons">
				<Button onclick={reset}>{L.reset}</Button>
				<Button onclick={zeros}>{L.zeros}</Button>
			</div>
		{:else}
			<div class="controls">
				<div class="field">
					<span class="label">{L.optimizer}</span>
					<SegmentedControl label={L.optimizer} options={optOptions} bind:value={optimizer} />
				</div>
				{#if optimizer === 'adam'}
					<Slider
						label={L.lr}
						bind:value={lr.adam}
						min={0.01}
						max={0.5}
						step={0.01}
						format={(v) => fmt(lang, v, 2)}
					/>
				{:else}
					<Slider
						label={L.lr}
						bind:value={lr.sgd}
						min={0.05}
						max={2}
						step={0.05}
						format={(v) => fmt(lang, v, 2)}
					/>
				{/if}
			</div>
			<div class="buttons">
				<Button variant="primary" onclick={run}
					>{stepper.index > 0 ? L.rerun : t(lang, 'fit.run')}</Button
				>
				<Button onclick={reset}>{L.reset}</Button>
			</div>
			<PlayControls {stepper} />
			<p class="note">
				{L.startNote}
				<span class="tabular">{fill(L.epoch, { e: epochNow, n: EPOCHS })}</span>
			</p>
		{/if}

		<div class="charts">
			<div class="plot" bind:clientWidth={boxWidth}>
				<h3>{L.inputSpace}</h3>
				<Chart label={L.inputChart} height={chartHeight} margin={chartMargin}>
					{#snippet children({ innerWidth, innerHeight })}
						{@const x = scaleLinear().domain(DOM_X).range([0, innerWidth])}
						{@const y = scaleLinear().domain(DOM_Y).range([innerHeight, 0])}
						<DecisionRegion
							probabilities={(px, py) => {
								const p = pOn(shown, px, py);
								return [1 - p, p];
							}}
							xScale={x}
							yScale={y}
							{innerWidth}
							{innerHeight}
							cells={60}
							maxOpacity={0.3}
						/>
						<AxisY scale={y} {innerWidth} label={L.yAxis} grid tickValues={[0, 1]} />
						<AxisX scale={x} {innerHeight} label={L.xAxis} tickValues={[0, 1]} />
						<Line
							points={hiddenLines[0]}
							xScale={x}
							yScale={y}
							color="var(--series-7)"
							width={2.5}
						/>
						<Line
							points={hiddenLines[1]}
							xScale={x}
							yScale={y}
							color="var(--series-5)"
							width={2.5}
							dashed
						/>
						{#each hiddenLines as seg, j (j)}
							{#if seg.length === 2}
								<text
									class="hl"
									x={x(seg[0].x + (seg[1].x - seg[0].x) * 0.82) + 6}
									y={y(seg[0].y + (seg[1].y - seg[0].y) * 0.82) - 6}>h{'₁₂'[j]}</text
								>
							{/if}
						{/each}
						{@render points(stairwell.map((p) => ({ x: x(p.x1), y: y(p.x2) })))}
					{/snippet}
				</Chart>
				<p class="note">{L.shading} {L.wrongNote}</p>
			</div>

			<div class="plot">
				<h3>{L.hiddenSpace}</h3>
				<Chart label={L.hiddenChart} height={chartHeight} margin={chartMargin}>
					{#snippet children({ innerWidth, innerHeight })}
						{@const x = scaleLinear().domain(hiddenDomain).range([0, innerWidth])}
						{@const y = scaleLinear().domain(hiddenDomain).range([innerHeight, 0])}
						<DecisionRegion
							probabilities={(a, b) => {
								const p = outProb(a, b);
								return [1 - p, p];
							}}
							xScale={x}
							yScale={y}
							{innerWidth}
							{innerHeight}
							cells={60}
							maxOpacity={0.3}
						/>
						<AxisY scale={y} {innerWidth} label="h₂" grid ticks={5} format={f1} />
						<AxisX scale={x} {innerHeight} label="h₁" ticks={5} format={f1} />
						{@render points(
							stairwell.map((_, i) => {
								const h = hOf(shown, i);
								return { x: x(h[0]), y: y(h[1]) };
							})
						)}
					{/snippet}
				</Chart>
				<Legend items={legendItems} />
			</div>
		</div>

		<div class="lower">
			<div class="netbox">
				<h3>{L.network}</h3>
				<div class="field">
					<span class="label">{L.inputPick}</span>
					<SegmentedControl label={L.inputPick} options={inputOptions} bind:value={inputIdx} />
				</div>
				<NetworkDiagram
					layers={shown.layers}
					label={L.netLabel}
					labels={[['x₁', 'x₂'], ['h₁', 'h₂'], [L.outLabel]]}
					columnTitles={[L.colInput, L.colHidden, L.colOut]}
					values={pass.a}
					showBias
					height={270}
					selected={selection}
					onselect={mode === 'manual' ? (s) => (selection = s) : undefined}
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
					<div class="pick">
						<p class="note">{L.pick}</p>
						{#if selRef}
							<Slider
								label={selRef.name}
								bind:value={selRef.get, selRef.set}
								min={-10}
								max={10}
								step={0.1}
								format={f1}
							/>
						{:else}
							<p class="note">{L.pickNone}</p>
						{/if}
					</div>
				{/if}
			</div>

			<div class="readout">
				<Scoreboard
					metric={L.logLoss}
					yoursLabel={showingAlgo ? t(lang, 'fit.current') : undefined}
					yoursColor={showingAlgo ? 'var(--series-2)' : undefined}
					yours={shownLoss}
					best={finalStep.loss}
					bestLabel={fill(L.algoFinal, { n: EPOCHS })}
					format={fmtLoss}
				/>
				<Scoreboard
					metric={L.correct}
					yoursLabel={showingAlgo ? t(lang, 'fit.current') : undefined}
					yoursColor={showingAlgo ? 'var(--series-2)' : undefined}
					yours={shownCorrect}
					bestLabel={fill(L.algoFinal, { n: EPOCHS })}
					best={bestCorrect}
					format={(v) => `${fmt(lang, v, 0)} / 4`}
					higherIsBetter
					matchedText=""
				/>
				{#if activation === 'identity'}<p class="note">{L.noteIdentity}</p>{/if}
				{#if activation === 'step' && mode === 'model'}<p class="note">{L.noteStep}</p>{/if}
				{#if symmetric && activation !== 'step'}<p class="note">{L.noteSymmetry}</p>{/if}
			</div>
		</div>

		{#if mode === 'model'}
			<div class="losschart">
				<h3>{L.lossTitle}</h3>
				<Chart
					label={L.lossChart}
					height={170}
					margin={{ top: 8, right: 12, bottom: 34, left: 52 }}
				>
					{#snippet children({ innerWidth, innerHeight })}
						{@const sx = scaleLinear().domain([0, EPOCHS]).range([0, innerWidth])}
						{@const sy = scaleLinear().domain([0, lossTop]).range([innerHeight, 0])}
						<AxisY scale={sy} {innerWidth} ticks={4} format={fmtLoss} />
						<AxisX scale={sx} {innerHeight} ticks={5} label={L.epochAxis} />
						<RuleY value={Math.LN2} yScale={sy} {innerWidth} label={L.ln2} labelAnchor="end" />
						<Line
							points={fullPath.map((s, i) => ({ x: i, y: s.loss }))}
							xScale={sx}
							yScale={sy}
							color="var(--series-2)"
						/>
						<circle class="now" cx={sx(epochNow)} cy={sy(stepNow.loss)} r="5" />
					{/snippet}
				</Chart>
			</div>
		{/if}
	{/if}
</div>

{#snippet points(pos: { x: number; y: number }[])}
	{#each stairwell as p, i (i)}
		{#if wrong[i]}
			<circle class="wrong" cx={pos[i].x} cy={pos[i].y} r="10" />
		{/if}
		{#if Number(inputIdx) === i}
			<circle class="picked" cx={pos[i].x} cy={pos[i].y} r="14" />
		{/if}
		{#if p.label === 1}
			<rect
				class="pt"
				x={pos[i].x - 5.5}
				y={pos[i].y - 5.5}
				width="11"
				height="11"
				fill="var(--series-2)"
			/>
		{:else}
			<circle class="pt" cx={pos[i].x} cy={pos[i].y} r="6" fill="var(--series-1)" />
		{/if}
	{/each}
{/snippet}

<PythonPanel
	code={example === 'circle'
		? circleCode
		: python({
				W1: w.W,
				b1: w.b1,
				W2: w.w2,
				b2: w.b2,
				activation,
				optimizer,
				learningRate: lr[optimizer],
				epochs: EPOCHS
			})}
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
	.controls :global(.slider) {
		min-width: 200px;
		flex: 1 1 200px;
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
	.groups {
		display: grid;
		grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
		gap: 0.75rem;
	}
	.group {
		background: var(--surface-2);
		border-radius: 8px;
		padding: 0.6rem 0.8rem 0.8rem;
		display: grid;
		gap: 0.4rem;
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
	.note {
		font-size: 0.85rem;
		color: var(--ink-2);
		margin: 0;
	}
	.lower {
		display: grid;
		grid-template-columns: minmax(0, 1.5fr) minmax(220px, 1fr);
		gap: 1rem 1.5rem;
		align-items: start;
	}
	.netbox {
		min-width: 0;
		display: grid;
		gap: 0.5rem;
	}
	.pick {
		display: grid;
		gap: 0.4rem;
	}
	.readout {
		background: var(--surface-2);
		border-radius: 8px;
		padding: 0.8rem 1rem;
		display: grid;
		gap: 0.5rem;
	}
	.losschart {
		display: grid;
		gap: 0.25rem;
	}
	.pt {
		stroke: var(--surface);
		stroke-width: 1.5;
	}
	.wrong {
		fill: none;
		stroke: var(--ink);
		stroke-width: 1.5;
	}
	.picked {
		fill: none;
		stroke: var(--ink-2);
		stroke-width: 1.5;
		stroke-dasharray: 2 3;
	}
	.hl {
		font-size: 12px;
		font-weight: 700;
		fill: var(--ink);
		paint-order: stroke;
		stroke: var(--surface);
		stroke-width: 3px;
	}
	.now {
		fill: var(--series-2);
		stroke: var(--surface);
		stroke-width: 1.5;
	}
	@media (max-width: 720px) {
		.charts,
		.lower {
			grid-template-columns: minmax(0, 1fr);
		}
	}
</style>

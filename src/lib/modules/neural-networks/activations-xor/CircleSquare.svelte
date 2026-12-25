<!--
	Second example of the activations module: a sprinkler waters a circle in a square lawn, and
	soil-moisture sensors say wet or dry. How many hidden units does a network need? One draws a
	half-plane, two a band, three the first closed region. You mode: each hidden unit is a line
	through two handles, the output neuron is on where all of them are on. Algorithm mode trains
	k units from a random start; a chart collects the accuracy for 1–6 units and six starts.
-->
<script lang="ts">
	import { untrack } from 'svelte';
	import { scaleLinear } from 'd3';
	import { currentLang, fmt, t } from '#lib/i18n/index.ts';
	import { SPRINKLER_BOUNDS, SPRINKLER_RADIUS, sprinklerTrain } from '#lib/data/neural.ts';
	import { mlpAccuracy, predictOutput, type Mlp } from '#lib/ml/nn.ts';
	import Chart from '#lib/viz/Chart.svelte';
	import AxisX from '#lib/viz/AxisX.svelte';
	import AxisY from '#lib/viz/AxisY.svelte';
	import Line from '#lib/viz/Line.svelte';
	import Legend from '#lib/viz/Legend.svelte';
	import DecisionRegion from '#lib/viz/DecisionRegion.svelte';
	import DraggablePoints, { type Point } from '#lib/viz/DraggablePoints.svelte';
	import NetworkDiagram from '#lib/viz/NetworkDiagram.svelte';
	import Slider from '#lib/ui/Slider.svelte';
	import Button from '#lib/ui/Button.svelte';
	import SegmentedControl from '#lib/ui/SegmentedControl.svelte';
	import Scoreboard from '#lib/ui/Scoreboard.svelte';
	import PlayControls from '#lib/ui/PlayControls.svelte';
	import { Stepper } from '#lib/ui/stepper.svelte.ts';
	import { pythonCircle } from './python.ts';
	import {
		EPOCHS,
		LEARNING_RATE,
		MAX_UNITS,
		START_SEEDS,
		X,
		Xtest,
		clipLine,
		defaultLines,
		handNet,
		hasRun,
		labels,
		labelsTest,
		startNet,
		trainRun,
		type AlgoActivation,
		type HandLine,
		type Run
	} from './circle.ts';

	let { mode, code = $bindable('') }: { mode: 'manual' | 'model'; code?: string } = $props();

	/** Playback shows every STRIDE-th epoch (and the last one). */
	const STRIDE = 5;
	const [DOM_X, DOM_Y] = SPRINKLER_BOUNDS;
	const N = X.length;
	const NT = Xtest.length;

	const text = {
		en: {
			units: 'Hidden units',
			act: { logistic: 'Sigmoid', tanh: 'tanh', relu: 'ReLU' },
			hiddenAct: 'Activation of the hidden layer',
			start: 'Random start',
			reset: 'Start again',
			epoch: 'Epoch {e} of {n}',
			algoFinal: 'Algorithm after {n} epochs',
			lawn: 'The lawn: sensors and the network’s region',
			xAxis: 'metres east of the sprinkler',
			yAxis: 'metres north',
			lawnChart:
				'Square lawn with the training sensors, wet ones as squares and dry ones as circles, the dashed circle the sprinkler waters, the shaded region where the network says wet and one line per hidden unit.',
			hint: 'Drag the round handles: each pair is one hidden unit’s line, and the little arrow points to the side the unit calls wet. The output says wet only where all units do. Arrow keys move a handle by 0.1 m, Shift by 1 m.',
			handle: 'Hidden unit {j}, {end} end: {x} m east, {y} m north',
			ends: ['first', 'second'],
			legDry: 'dry (circle)',
			legWet: 'wet (square)',
			legCircle: 'watered circle',
			legLine: 'a hidden unit’s line',
			legBound: 'P(wet) = 50 %',
			wrongNote: 'A ring marks a sensor on the wrong side.',
			accTitle: 'Accuracy by number of hidden units',
			accChart:
				'Dot chart of the accuracy after training for 1 to 6 hidden units and six random starts each, on the training sensors (filled) and on the new sensors (hollow). The current choice is ringed.',
			accTrain: 'training sensors (algorithm)',
			accTest: 'new sensors (algorithm)',
			accYours: 'your lines (training, new)',
			accNow: 'current choice',
			accPending: 'Training {d} of {n} networks …',
			network: 'The network',
			netLabel:
				'The network with two inputs, the hidden units and one output, with its current weights. Solid blue edges are positive weights, dashed grey ones negative; thicker means larger.',
			colInput: 'input',
			colHidden: 'hidden',
			colOut: 'output',
			outLabel: 'P(wet)',
			correct: 'Training sensors right',
			testAcc: 'New sensors right',
			yourUnits:
				'Your hidden units are steep sigmoids (slope 4 per metre) and your output neuron is an AND: each unit adds 8, the bias is −8 · (k − ½).',
			note1: 'One unit draws one line: the best it can do is call one side wet.',
			note2: 'Two units draw two lines: at best a band through the circle, open at both ends.',
			note3:
				'Three units are the fewest that close a region on all sides: a triangle with rounded corners.',
			noteMore: 'Each extra unit adds a side, and the region gets rounder.',
			stuck: 'This start got stuck: {p} % is what fewer units reach. Try another random start.',
			lossChart: 'Line chart of the log loss after each epoch, with the current epoch marked.',
			lossTitle: 'Log loss per epoch',
			epochAxis: 'epoch',
			unitsAxis: 'hidden units'
		},
		de: {
			units: 'Versteckte Neuronen',
			act: { logistic: 'Sigmoid', tanh: 'tanh', relu: 'ReLU' },
			hiddenAct: 'Aktivierung der versteckten Schicht',
			start: 'Zufallsstart',
			reset: 'Neu starten',
			epoch: 'Epoche {e} von {n}',
			algoFinal: 'Algorithmus nach {n} Epochen',
			lawn: 'Der Rasen: Sensoren und die Region des Netzes',
			xAxis: 'Meter östlich des Sprengers',
			yAxis: 'Meter nördlich',
			lawnChart:
				'Quadratischer Rasen mit den Trainingssensoren, nasse als Quadrate und trockene als Kreise, dem gestrichelten Kreis, den der Sprenger bewässert, der eingefärbten Region, in der das Netz nass sagt, und einer Linie pro verstecktem Neuron.',
			hint: 'Zieh die runden Griffe: Jedes Paar ist die Linie eines versteckten Neurons, und der kleine Pfeil zeigt auf die Seite, die das Neuron nass nennt. Die Ausgabe sagt nur dort nass, wo alle Neuronen es tun. Pfeiltasten verschieben einen Griff um 0,1 m, mit Umschalt um 1 m.',
			handle: 'Verstecktes Neuron {j}, {end} Ende: {x} m östlich, {y} m nördlich',
			ends: ['erstes', 'zweites'],
			legDry: 'trocken (Kreis)',
			legWet: 'nass (Quadrat)',
			legCircle: 'bewässerter Kreis',
			legLine: 'Linie eines versteckten Neurons',
			legBound: 'P(nass) = 50 %',
			wrongNote: 'Ein Ring markiert einen Sensor auf der falschen Seite.',
			accTitle: 'Genauigkeit nach Zahl der versteckten Neuronen',
			accChart:
				'Punktdiagramm der Genauigkeit nach dem Training für 1 bis 6 versteckte Neuronen und je sechs Zufallsstarts, auf den Trainingssensoren (gefüllt) und auf den neuen Sensoren (hohl). Die aktuelle Wahl ist umringt.',
			accTrain: 'Trainingssensoren (Algorithmus)',
			accTest: 'neue Sensoren (Algorithmus)',
			accYours: 'deine Linien (Training, neu)',
			accNow: 'aktuelle Wahl',
			accPending: 'Trainiere Netz {d} von {n} …',
			network: 'Das Netz',
			netLabel:
				'Das Netz mit zwei Eingaben, den versteckten Neuronen und einer Ausgabe, mit den aktuellen Gewichten. Durchgezogene blaue Kanten sind positive Gewichte, gestrichelte graue negative; dicker heißt größer.',
			colInput: 'Eingabe',
			colHidden: 'versteckt',
			colOut: 'Ausgabe',
			outLabel: 'P(nass)',
			correct: 'Trainingssensoren richtig',
			testAcc: 'Neue Sensoren richtig',
			yourUnits:
				'Deine versteckten Neuronen sind steile Sigmoiden (Steigung 4 pro Meter), und dein Ausgabeneuron ist ein UND: Jedes Neuron trägt 8 bei, der Bias ist −8 · (k − ½).',
			note1: 'Ein Neuron zieht eine Linie: Mehr als eine Seite nass zu nennen, ist nicht drin.',
			note2:
				'Zwei Neuronen ziehen zwei Linien: bestenfalls ein Band durch den Kreis, an beiden Enden offen.',
			note3:
				'Drei Neuronen sind die wenigsten, die eine Region ringsum schließen: ein Dreieck mit runden Ecken.',
			noteMore: 'Jedes weitere Neuron fügt eine Seite hinzu, und die Region wird runder.',
			stuck:
				'Dieser Start ist hängen geblieben: {p} % schaffen auch weniger Neuronen. Probier einen anderen Zufallsstart.',
			lossChart: 'Liniendiagramm des Log-Loss nach jeder Epoche, mit markierter aktueller Epoche.',
			lossTitle: 'Log-Loss pro Epoche',
			epochAxis: 'Epoche',
			unitsAxis: 'versteckte Neuronen'
		}
	};

	const lang = $derived(currentLang());
	const L = $derived(text[lang]);
	const fill = (s: string, vars: Record<string, string | number>) =>
		s.replace(/\{(\w+)\}/g, (_, k) => String(vars[k]));

	let k = $state(3);
	let lines = $state<HandLine[]>(defaultLines(3));
	let activation = $state<AlgoActivation>('tanh');
	let seed = $state(1);
	const stepper = new Stepper({ interval: 50 });

	function setK(next: number) {
		if (next === k) return;
		const fresh = defaultLines(next);
		lines = fresh.map((l, j) => (j < lines.length ? lines[j] : l));
		k = next;
	}
	function reset() {
		stepper.pause();
		lines = defaultLines(k);
	}

	const yours = $derived(handNet(lines));
	const yoursTrain = $derived(mlpAccuracy(yours, X, labels));
	const yoursTest = $derived(mlpAccuracy(yours, Xtest, labelsTest));

	const run = $derived(trainRun(k, activation, seed));
	const frames = $derived(
		Array.from({ length: EPOCHS + 1 }, (_, i) => i).filter((i) => i % STRIDE === 0 || i === EPOCHS)
	);
	const epochNow = $derived(frames[Math.min(stepper.index, frames.length - 1)]);
	const stepNow = $derived(run.path[epochNow]);

	$effect(() => {
		void run;
		untrack(() => stepper.load(frames.length, { play: false }));
	});
	$effect(() => () => stepper.pause());

	const showingAlgo = $derived(mode === 'model');
	const shown = $derived<Mlp>(showingAlgo ? stepNow.net : yours);
	const shownTrain = $derived(showingAlgo ? mlpAccuracy(shown, X, labels) : yoursTrain);
	const shownTest = $derived(showingAlgo ? mlpAccuracy(shown, Xtest, labelsTest) : yoursTest);
	const wrong = $derived(
		sprinklerTrain.map((p, i) => (predictOutput(shown, X[i])[0] > 0.5 ? 1 : 0) !== p.label)
	);

	// --- the accuracy chart: all units × starts, trained one per animation frame after mounting ---
	type Result = { k: number; seed: number; train: number; test: number };
	let results = $state<Result[]>([]);
	$effect(() => {
		const act = activation;
		let cancelled = false;
		let frame = 0;
		const todo = Array.from({ length: MAX_UNITS }, (_, i) => i + 1).flatMap((kk) =>
			START_SEEDS.map((s) => ({ kk, s }))
		);
		const done: Result[] = [];
		const collect = (kk: number, s: number, r: Run) =>
			done.push({ k: kk, seed: s, train: r.train, test: r.test });
		// Runs already in the cache show at once.
		const open = todo.filter(({ kk, s }) => {
			if (!hasRun(kk, act, s)) return true;
			collect(kk, s, trainRun(kk, act, s));
			return false;
		});
		results = [...done];
		const next = () => {
			if (cancelled) return;
			const job = open.shift();
			if (!job) return;
			collect(job.kk, job.s, trainRun(job.kk, act, job.s));
			results = [...done];
			frame = requestAnimationFrame(next);
		};
		frame = requestAnimationFrame(next);
		return () => {
			cancelled = true;
			cancelAnimationFrame(frame);
		};
	});
	const nRuns = MAX_UNITS * START_SEEDS.length;

	// --- handles ---
	const handles = $derived(lines.flatMap((l) => [l.a, l.b]));
	function setHandles(next: Point[]) {
		const r = (v: number) => Math.round(v * 10) / 10;
		const out: HandLine[] = [];
		for (let j = 0; j < lines.length; j++) {
			const a = { x: r(next[2 * j].x), y: r(next[2 * j].y) };
			const b = { x: r(next[2 * j + 1].x), y: r(next[2 * j + 1].y) };
			// two handles on one spot leave no line: keep the old one
			out.push(a.x === b.x && a.y === b.y ? lines[j] : { a, b });
		}
		lines = out;
	}

	const unitLines = $derived(
		Array.from({ length: k }, (_, j) => {
			const l = shown.layers[0];
			return clipLine(l.W[0][j], l.W[1][j], l.b[j], DOM_X, DOM_Y);
		})
	);

	// --- charts ---
	let boxWidth = $state(0);
	const chartHeight = $derived(Math.round(Math.min(Math.max(boxWidth * 0.95, 260), 380)));
	const chartMargin = { top: 12, right: 14, bottom: 42, left: 44 };

	const lossTop = $derived(Math.max(0.8, ...run.path.map((s) => s.loss)) * 1.05);

	const actOptions = $derived(
		(['logistic', 'tanh', 'relu'] as AlgoActivation[]).map((value) => ({
			value,
			label: L.act[value]
		}))
	);
	const seedOptions = START_SEEDS.map((s) => ({ value: s, label: String(s) }));

	const legendItems = $derived([
		{ label: L.legDry, color: 'var(--series-1)', kind: 'dot' as const },
		{ label: L.legWet, color: 'var(--series-2)', kind: 'dot' as const },
		{ label: L.legCircle, color: 'var(--ink-2)', dashed: true },
		{ label: L.legLine, color: showingAlgo ? 'var(--ink-2)' : 'var(--series-3)' },
		{ label: L.legBound, color: 'var(--ink)' }
	]);
	const accLegend = $derived([
		{ label: L.accTrain, color: 'var(--series-2)', kind: 'dot' as const },
		{ label: L.accTest, color: 'var(--series-2)', kind: 'ring' as const },
		...(showingAlgo ? [] : [{ label: L.accYours, color: 'var(--series-3)', kind: 'dot' as const }])
	]);
	const pct = (v: number) => `${fmt(lang, v * 100, 0)} %`;
	const diagramFmt = (v: number) => fmt(lang, v, 1);
	const unitNote = $derived(k === 1 ? L.note1 : k === 2 ? L.note2 : k === 3 ? L.note3 : L.noteMore);
	/** A run with three or more units that ends below 90 % got stuck in a band or a half-plane. */
	const stuckAt = $derived.by(() => {
		if (k < 3 || run.train >= 0.9) return null;
		return run.train;
	});

	/** A short arrow from the middle of a line towards the side its unit calls wet (in pixels). */
	function arrow(l: HandLine, x: (v: number) => number, y: (v: number) => number) {
		const mx = x((l.a.x + l.b.x) / 2);
		const my = y((l.a.y + l.b.y) / 2);
		const dx = x(l.b.x) - x(l.a.x);
		const dy = y(l.b.y) - y(l.a.y);
		const len = Math.hypot(dx, dy) || 1;
		// left of a → b in data units is right of it on screen, because y points down
		const nx = dy / len;
		const ny = -dx / len;
		const tip = { x: mx + 16 * nx, y: my + 16 * ny };
		const side = { x: -ny * 4, y: nx * 4 };
		return {
			shaft: `M${mx},${my}L${tip.x - 5 * nx},${tip.y - 5 * ny}`,
			head: `${tip.x},${tip.y} ${tip.x - 6 * nx + side.x},${tip.y - 6 * ny + side.y} ${tip.x - 6 * nx - side.x},${tip.y - 6 * ny - side.y}`
		};
	}

	$effect(() => {
		code = pythonCircle({
			lines: lines.map((l) => [
				[l.a.x, l.a.y],
				[l.b.x, l.b.y]
			]),
			activation,
			seed,
			start: startNet(k, activation, seed),
			epochs: EPOCHS,
			learningRate: LEARNING_RATE
		});
	});
</script>

<div class="topbar">
	<Slider
		label={L.units}
		bind:value={() => k, setK}
		min={1}
		max={MAX_UNITS}
		step={1}
		format={(v) => String(v)}
	/>
	{#if mode === 'manual'}
		<Button onclick={reset}>{L.reset}</Button>
	{:else}
		<div class="field">
			<span class="label">{L.hiddenAct}</span>
			<SegmentedControl label={L.hiddenAct} options={actOptions} bind:value={activation} />
		</div>
		<div class="field">
			<span class="label">{L.start}</span>
			<SegmentedControl label={L.start} options={seedOptions} bind:value={seed} />
		</div>
	{/if}
</div>

{#if mode === 'manual'}
	<p class="note">{L.hint}</p>
{:else}
	<div class="buttons">
		<Button variant="primary" onclick={() => stepper.load(frames.length)}
			>{t(lang, 'fit.run')}</Button
		>
	</div>
	<PlayControls {stepper} />
	<p class="note tabular">{fill(L.epoch, { e: epochNow, n: EPOCHS })}</p>
{/if}

<div class="charts">
	<div class="plot" bind:clientWidth={boxWidth}>
		<h3>{L.lawn}</h3>
		<Chart label={L.lawnChart} height={chartHeight} margin={chartMargin}>
			{#snippet children({ innerWidth, innerHeight })}
				{@const x = scaleLinear().domain(DOM_X).range([0, innerWidth])}
				{@const y = scaleLinear().domain(DOM_Y).range([innerHeight, 0])}
				<DecisionRegion
					probabilities={(px, py) => {
						const p = predictOutput(shown, [px, py])[0];
						return [1 - p, p];
					}}
					xScale={x}
					yScale={y}
					{innerWidth}
					{innerHeight}
					cells={60}
					maxOpacity={0.3}
				/>
				<AxisY scale={y} {innerWidth} label={L.yAxis} grid ticks={5} />
				<AxisX scale={x} {innerHeight} label={L.xAxis} ticks={5} />
				<ellipse
					class="circle"
					cx={x(0)}
					cy={y(0)}
					rx={x(SPRINKLER_RADIUS) - x(0)}
					ry={y(0) - y(SPRINKLER_RADIUS)}
				/>
				{#each unitLines as seg, j (j)}
					<Line
						points={seg}
						xScale={x}
						yScale={y}
						color={showingAlgo ? 'var(--ink-2)' : 'var(--series-3)'}
						width={showingAlgo ? 1.5 : 2}
					/>
				{/each}
				{#each sprinklerTrain as p, i (i)}
					{#if wrong[i]}
						<circle class="wrong" cx={x(p.x1)} cy={y(p.x2)} r="7.5" />
					{/if}
					{#if p.label === 1}
						<rect
							class="pt"
							x={x(p.x1) - 4}
							y={y(p.x2) - 4}
							width="8"
							height="8"
							fill="var(--series-2)"
						/>
					{:else}
						<circle class="pt" cx={x(p.x1)} cy={y(p.x2)} r="4.2" fill="var(--series-1)" />
					{/if}
				{/each}
				{#if !showingAlgo}
					{#each lines as l, j (j)}
						{@const ar = arrow(l, x, y)}
						<path class="arrow" d={ar.shaft} />
						<polygon class="arrowhead" points={ar.head} />
					{/each}
					<DraggablePoints
						bind:points={() => handles, setHandles}
						xScale={x}
						yScale={y}
						{innerWidth}
						{innerHeight}
						stepX={0.1}
						stepY={0.1}
						radius={7}
						color="var(--series-3)"
						describe={(p) => {
							const i = handles.indexOf(p);
							return fill(L.handle, {
								j: Math.floor(Math.max(i, 0) / 2) + 1,
								end: L.ends[Math.max(i, 0) % 2],
								x: fmt(lang, p.x, 1),
								y: fmt(lang, p.y, 1)
							});
						}}
					/>
				{/if}
			{/snippet}
		</Chart>
		<Legend items={legendItems} />
		<p class="note">{L.wrongNote}</p>
	</div>

	<div class="plot">
		<h3>{L.accTitle}</h3>
		<Chart label={L.accChart} height={chartHeight} margin={chartMargin}>
			{#snippet children({ innerWidth, innerHeight })}
				{@const x = scaleLinear()
					.domain([0.5, MAX_UNITS + 0.5])
					.range([0, innerWidth])}
				{@const y = scaleLinear().domain([0.4, 1]).range([innerHeight, 0])}
				<AxisY
					scale={y}
					{innerWidth}
					grid
					tickValues={[0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1]}
					format={pct}
				/>
				<AxisX
					scale={x}
					{innerHeight}
					label={L.unitsAxis}
					tickValues={Array.from({ length: MAX_UNITS }, (_, i) => i + 1)}
					format={(v) => String(v)}
				/>
				{#each results as r (`${r.k}-${r.seed}`)}
					{@const jitter = (r.seed - 3.5) * 0.035}
					<circle class="acc" cx={x(r.k - 0.17 + jitter)} cy={y(r.train)} r="3.5" />
					<circle class="acc-test" cx={x(r.k + 0.17 + jitter)} cy={y(r.test)} r="3.5" />
					{#if r.k === k && r.seed === seed && showingAlgo}
						<circle class="now" cx={x(r.k - 0.17 + jitter)} cy={y(r.train)} r="8" />
						<circle class="now" cx={x(r.k + 0.17 + jitter)} cy={y(r.test)} r="8" />
					{/if}
				{/each}
				{#if !showingAlgo}
					<circle class="yours" cx={x(k - 0.17)} cy={y(Math.max(0.4, yoursTrain))} r="5" />
					<circle class="yours-test" cx={x(k + 0.17)} cy={y(Math.max(0.4, yoursTest))} r="5" />
				{/if}
			{/snippet}
		</Chart>
		<Legend items={accLegend} />
		{#if results.length < nRuns}
			<p class="note tabular">{fill(L.accPending, { d: results.length + 1, n: nRuns })}</p>
		{/if}
	</div>
</div>

<div class="lower">
	<div class="netbox">
		<h3>{L.network}</h3>
		<NetworkDiagram
			layers={shown.layers}
			label={L.netLabel}
			labels={[['x₁', 'x₂'], Array.from({ length: k }, (_, j) => `h${'₁₂₃₄₅₆'[j]}`), [L.outLabel]]}
			columnTitles={[L.colInput, L.colHidden, L.colOut]}
			showBias
			height={Math.max(260, 55 * k + 90)}
			format={diagramFmt}
		/>
		{#if !showingAlgo}<p class="note">{L.yourUnits}</p>{/if}
	</div>

	<div class="readout">
		<Scoreboard
			metric={L.correct}
			yoursLabel={showingAlgo ? t(lang, 'fit.current') : undefined}
			yoursColor={showingAlgo ? 'var(--series-2)' : undefined}
			yours={Math.round(shownTrain * N)}
			best={Math.round(run.train * N)}
			bestLabel={fill(L.algoFinal, { n: EPOCHS })}
			format={(v) => `${fmt(lang, v, 0)} / ${N}`}
			higherIsBetter
			matchedText=""
		/>
		<Scoreboard
			metric={L.testAcc}
			yoursLabel={showingAlgo ? t(lang, 'fit.current') : undefined}
			yoursColor={showingAlgo ? 'var(--series-2)' : undefined}
			yours={Math.round(shownTest * NT)}
			best={Math.round(run.test * NT)}
			bestLabel={fill(L.algoFinal, { n: EPOCHS })}
			format={(v) => `${fmt(lang, v, 0)} / ${NT}`}
			higherIsBetter
			matchedText=""
		/>
		<p class="note">{unitNote}</p>
		{#if showingAlgo && stuckAt !== null}
			<p class="note">{fill(L.stuck, { p: fmt(lang, stuckAt * 100, 0) })}</p>
		{/if}
	</div>
</div>

{#if showingAlgo}
	<div class="losschart">
		<h3>{L.lossTitle}</h3>
		<Chart label={L.lossChart} height={170} margin={{ top: 8, right: 12, bottom: 34, left: 52 }}>
			{#snippet children({ innerWidth, innerHeight })}
				{@const sx = scaleLinear().domain([0, EPOCHS]).range([0, innerWidth])}
				{@const sy = scaleLinear().domain([0, lossTop]).range([innerHeight, 0])}
				<AxisY scale={sy} {innerWidth} ticks={4} format={(v) => fmt(lang, v, 2)} />
				<AxisX scale={sx} {innerHeight} ticks={5} label={L.epochAxis} />
				<Line
					points={run.path.map((s, i) => ({ x: i, y: s.loss }))}
					xScale={sx}
					yScale={sy}
					color="var(--series-2)"
				/>
				<circle class="lossnow" cx={sx(epochNow)} cy={sy(stepNow.loss)} r="5" />
			{/snippet}
		</Chart>
	</div>
{/if}

<style>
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
	.topbar :global(.slider) {
		min-width: 200px;
		flex: 0 1 260px;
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
	.note {
		font-size: 0.85rem;
		color: var(--ink-2);
		margin: 0;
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
	.circle {
		fill: none;
		stroke: var(--ink-2);
		stroke-width: 1.5;
		stroke-dasharray: 5 4;
	}
	.pt {
		stroke: var(--surface);
		stroke-width: 1;
	}
	.wrong {
		fill: none;
		stroke: var(--ink);
		stroke-width: 1.5;
	}
	.arrow {
		stroke: var(--series-3);
		stroke-width: 2;
	}
	.arrowhead {
		fill: var(--series-3);
	}
	.acc {
		fill: var(--series-2);
		stroke: var(--surface);
		stroke-width: 1;
	}
	.acc-test {
		fill: var(--surface);
		stroke: var(--series-2);
		stroke-width: 1.5;
	}
	.yours {
		fill: var(--series-3);
		stroke: var(--surface);
		stroke-width: 1.5;
	}
	.yours-test {
		fill: var(--surface);
		stroke: var(--series-3);
		stroke-width: 2;
	}
	.now {
		fill: none;
		stroke: var(--ink);
		stroke-width: 1.5;
	}
	.lossnow {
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

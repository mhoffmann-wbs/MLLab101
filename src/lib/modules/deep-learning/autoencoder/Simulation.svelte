<script lang="ts">
	import { scaleBand, scaleLinear } from 'd3';
	import { currentLang, fmt, t } from '#lib/i18n/index.ts';
	import { loadDigits } from '#lib/data/digits.ts';
	import type { DeepCurvePoint, DeepNet, DeepTrainer } from '#lib/ml/deep.ts';
	import Chart from '#lib/viz/Chart.svelte';
	import AxisX from '#lib/viz/AxisX.svelte';
	import AxisY from '#lib/viz/AxisY.svelte';
	import Line from '#lib/viz/Line.svelte';
	import RuleY from '#lib/viz/RuleY.svelte';
	import Legend from '#lib/viz/Legend.svelte';
	import DraggablePoints from '#lib/viz/DraggablePoints.svelte';
	import Button from '#lib/ui/Button.svelte';
	import SegmentedControl from '#lib/ui/SegmentedControl.svelte';
	import Scoreboard from '#lib/ui/Scoreboard.svelte';
	import PlayControls from '#lib/ui/PlayControls.svelte';
	import { Stepper } from '#lib/ui/stepper.svelte.ts';
	import PythonPanel from '#lib/python/PythonPanel.svelte';
	import DigitImage from './DigitImage.svelte';
	import LabelMap from '#lib/viz/LabelMap.svelte';
	import { python } from './python.ts';
	import {
		BEST_STEPS,
		EPOCHS,
		SNAP_EVERY,
		bestCodePath,
		createRun,
		decode,
		encode,
		errorAt,
		perClass,
		prepareData,
		reconstruct,
		reference,
		type AeData,
		type Code,
		type Reference
	} from './setup.ts';

	const text = {
		en: {
			loading: 'Loading the digits …',
			training: 'Training the autoencoder … epoch {e} of {n}',
			youTitle: 'You are the encoder',
			youText:
				'Each dot on the map is a test digit, placed where the trained encoder puts it and labelled with its true class. The decoder is fixed: it turns any point of the map back into an 14×14 picture. Drag the green marker, or move it with the arrow keys, until the decoder rebuilds the target digit as well as it can.',
			target: 'Target: test digit {i} of {n}, a {c}',
			prev: 'Previous digit',
			next: 'Next digit',
			imgTarget: 'Target',
			imgEnc: 'Encoder’s code',
			imgYours: 'Your code',
			imgBest: 'Best code, step {s}',
			imgLabel: '{name}: 14×14 picture, reconstruction error {v}',
			imgTargetLabel: 'Target: the test digit as it is, an 14×14 picture of a {c}',
			explore:
				'Drag the marker into an empty region between the clusters: the decoder still draws something there, usually a blur or a morph of the neighbouring digits.',
			metric: 'Reconstruction error of this digit (MSE, lower is better)',
			yoursLabel: 'Your code',
			encoderLabel: 'Encoder’s code',
			gdLabel: 'Gradient descent, step {s}',
			yourNote: 'Your code (z₁ = {a}, z₂ = {b}) has error {v}.',
			find: 'Find the best code',
			clear: 'Clear',
			findHint:
				'Gradient descent on the code itself: start at the encoder’s code and take {n} steps of size 2 downhill on the error, with the decoder fixed.',
			result:
				'After {n} steps the code is z = ({a}, {b}) with error {v}; the encoder’s code gave {e}.',
			better: 'The best code beats the encoder for this digit.',
			notBetter: 'For this digit the encoder’s code is already about as good as it gets.',
			why: 'Why can a search beat the encoder? The encoder is one function that must place every digit in a single pass, trained to be good on average. It is not the best code for each single digit; the difference is called the amortisation gap. The search tunes the two numbers for this one digit alone.',
			mapChart:
				'Map of the 120 test digits in the 2-D code space. Each digit is drawn as its class number. A draggable green marker is your code; the decoded picture and its error update as you move it.',
			mapChartAlgo:
				'Map of the 120 test digits in the 2-D code space at the epoch shown. Each digit is drawn as its class number; ten of them are circled.',
			zAxis1: 'code z₁',
			zAxis2: 'code z₂',
			markerLabel: 'Your code: z₁ = {a}, z₂ = {b}. Drag or use the arrow keys.',
			legTarget: 'encoder’s code of the target',
			legYours: 'your code',
			legPath: 'gradient descent path',
			algoTitle: 'The algorithm trains the autoencoder',
			algoText:
				'Press play to watch {n} epochs of training: the map sorts the digits into clusters, the error curves fall and the reconstructions sharpen. The dashed lines show what two straight-line components (PCA) and the mean digit reach.',
			epochLine: 'Epoch {e} of {n}: training error {a}, test error {b}.',
			lossChart:
				'Line chart of the training error and the test error of the autoencoder against the epoch, with horizontal lines for 2-D PCA and for predicting the mean digit.',
			epochAxis: 'Epoch',
			mseAxis: 'Error (MSE)',
			legTrain: 'training error',
			legTest: 'test error',
			refPca: 'PCA, 2 components',
			refMean: 'mean digit',
			board: 'Test reconstruction error (MSE, lower is better)',
			aeLabel: 'Autoencoder, epoch {e}',
			pcaLabel: 'PCA, 2 components',
			showcase: 'Ten test digits, and what the autoencoder makes of them from two numbers each',
			rowNote: 'Top row: the test digit. Bottom row: rebuilt from its two numbers.',
			digitLabel: 'Test digit, a {c}',
			rebuiltLabel: 'Rebuilt from its 2-number code, a {c}, error {v}',
			classTitle: 'Error per digit class (test digits)',
			classChart:
				'Grouped bar chart: the test reconstruction error of each digit class 0 to 9, for the autoencoder and for 2-D PCA.',
			classAxis: 'Digit class',
			legAe: 'autoencoder',
			legPca: 'PCA, 2 components'
		},
		de: {
			loading: 'Lade die Ziffern …',
			training: 'Trainiere den Autoencoder … Epoche {e} von {n}',
			youTitle: 'Du bist der Encoder',
			youText:
				'Jeder Punkt auf der Karte ist eine Testziffer, dort platziert, wo der trainierte Encoder sie hinsetzt, und mit ihrer wahren Klasse beschriftet. Der Decoder ist fest: Er macht aus jedem Punkt der Karte wieder ein 14×14-Bild. Zieh den grünen Marker oder bewege ihn mit den Pfeiltasten, bis der Decoder die Zielziffer so gut wie möglich wieder aufbaut.',
			target: 'Ziel: Testziffer {i} von {n}, eine {c}',
			prev: 'Vorherige Ziffer',
			next: 'Nächste Ziffer',
			imgTarget: 'Ziel',
			imgEnc: 'Code des Encoders',
			imgYours: 'Dein Code',
			imgBest: 'Bester Code, Schritt {s}',
			imgLabel: '{name}: 14×14-Bild, Rekonstruktionsfehler {v}',
			imgTargetLabel: 'Ziel: die Testziffer, wie sie ist, ein 14×14-Bild einer {c}',
			explore:
				'Zieh den Marker in einen leeren Bereich zwischen den Clustern: Der Decoder zeichnet dort trotzdem etwas, meist eine Unschärfe oder einen Übergang zwischen den benachbarten Ziffern.',
			metric: 'Rekonstruktionsfehler dieser Ziffer (MSE, niedriger ist besser)',
			yoursLabel: 'Dein Code',
			encoderLabel: 'Code des Encoders',
			gdLabel: 'Gradientenabstieg, Schritt {s}',
			yourNote: 'Dein Code (z₁ = {a}, z₂ = {b}) hat den Fehler {v}.',
			find: 'Besten Code suchen',
			clear: 'Löschen',
			findHint:
				'Gradientenabstieg auf dem Code selbst: Starte beim Code des Encoders und geh {n} Schritte der Größe 2 bergab auf dem Fehler, bei festem Decoder.',
			result:
				'Nach {n} Schritten ist der Code z = ({a}, {b}) mit dem Fehler {v}; der Code des Encoders ergab {e}.',
			better: 'Der beste Code schlägt für diese Ziffer den Encoder.',
			notBetter: 'Für diese Ziffer ist der Code des Encoders schon ungefähr so gut, wie es geht.',
			why: 'Warum kann eine Suche den Encoder schlagen? Der Encoder ist eine einzige Funktion, die jede Ziffer in einem Durchgang platzieren muss und auf den Durchschnitt trainiert wurde. Er liefert nicht für jede einzelne Ziffer den besten Code; den Unterschied nennt man Amortisationslücke. Die Suche stellt die beiden Zahlen nur für diese eine Ziffer ein.',
			mapChart:
				'Karte der 120 Testziffern im 2-D-Coderaum. Jede Ziffer ist als ihre Klassennummer gezeichnet. Ein verschiebbarer grüner Marker ist dein Code; das dekodierte Bild und sein Fehler ändern sich, wenn du ihn bewegst.',
			mapChartAlgo:
				'Karte der 120 Testziffern im 2-D-Coderaum in der gezeigten Epoche. Jede Ziffer ist als ihre Klassennummer gezeichnet; zehn davon sind eingekreist.',
			zAxis1: 'Code z₁',
			zAxis2: 'Code z₂',
			markerLabel: 'Dein Code: z₁ = {a}, z₂ = {b}. Ziehen oder Pfeiltasten benutzen.',
			legTarget: 'Code des Encoders für die Zielziffer',
			legYours: 'dein Code',
			legPath: 'Pfad des Gradientenabstiegs',
			algoTitle: 'Der Algorithmus trainiert den Autoencoder',
			algoText:
				'Drück Abspielen und sieh {n} Epochen Training: Die Karte sortiert die Ziffern in Cluster, die Fehlerkurven fallen und die Rekonstruktionen werden schärfer. Die gestrichelten Linien zeigen, was zwei gerade Komponenten (PCA) und die Durchschnittsziffer erreichen.',
			epochLine: 'Epoche {e} von {n}: Trainingsfehler {a}, Testfehler {b}.',
			lossChart:
				'Liniendiagramm des Trainings- und des Testfehlers des Autoencoders gegen die Epoche, mit waagerechten Linien für die 2-D-PCA und für die Vorhersage der Durchschnittsziffer.',
			epochAxis: 'Epoche',
			mseAxis: 'Fehler (MSE)',
			legTrain: 'Trainingsfehler',
			legTest: 'Testfehler',
			refPca: 'PCA, 2 Komponenten',
			refMean: 'Durchschnittsziffer',
			board: 'Rekonstruktionsfehler auf den Testziffern (MSE, niedriger ist besser)',
			aeLabel: 'Autoencoder, Epoche {e}',
			pcaLabel: 'PCA, 2 Komponenten',
			showcase: 'Zehn Testziffern und was der Autoencoder aus je zwei Zahlen daraus macht',
			rowNote: 'Obere Reihe: die Testziffer. Untere Reihe: aus ihren zwei Zahlen aufgebaut.',
			digitLabel: 'Testziffer, eine {c}',
			rebuiltLabel: 'Aus ihrem 2-Zahlen-Code aufgebaut, eine {c}, Fehler {v}',
			classTitle: 'Fehler pro Ziffernklasse (Testziffern)',
			classChart:
				'Gruppiertes Balkendiagramm: der Rekonstruktionsfehler auf den Testziffern jeder Klasse 0 bis 9, für den Autoencoder und für die 2-D-PCA.',
			classAxis: 'Ziffernklasse',
			legAe: 'Autoencoder',
			legPca: 'PCA, 2 Komponenten'
		}
	};

	const lang = $derived(currentLang());
	const L = $derived(text[lang]);
	const fill = (s: string, vars: Record<string, string | number>) =>
		s.replace(/\{(\w+)\}/g, (_, k) => String(vars[k]));
	const f2 = (v: number) => fmt(lang, v, 2);
	const f4 = (v: number) => fmt(lang, v, 4);
	const round3 = (v: number) => Math.round(v * 1000) / 1000;
	const nSnaps = EPOCHS / SNAP_EVERY + 1;

	// --- data and training (main thread, in short slices per frame) ---
	let data = $state.raw<AeData | null>(null);
	let ref = $state.raw<Reference | null>(null);
	let curve = $state.raw<DeepCurvePoint[]>([]);
	let net = $state.raw<DeepNet | null>(null);
	let doneEpochs = $state(0);
	const ready = $derived(net !== null);
	const pcaTest = $derived(ref?.pcaTest ?? 0);
	const meanTest = $derived(ref?.meanTest ?? 0);
	const pcaPerClass = $derived(ref?.pcaPerClass ?? []);

	$effect(() => {
		let frame = 0;
		let cancelled = false;
		let trainer: DeepTrainer;
		const pump = () => {
			const t0 = performance.now();
			while (trainer.epoch < EPOCHS && performance.now() - t0 < 8) trainer.step();
			doneEpochs = trainer.epoch;
			if (trainer.epoch < EPOCHS) frame = requestAnimationFrame(pump);
			else finish();
		};
		const finish = () => {
			curve = trainer.points.slice();
			net = trainer.net;
			const codes = encode(trainer.net, data!.test);
			handles = [
				{
					x: round3(codes.reduce((s, c) => s + c[0], 0) / codes.length),
					y: round3(codes.reduce((s, c) => s + c[1], 0) / codes.length)
				}
			];
			algoStepper.load(nSnaps, { play: false });
			algoStepper.seek(nSnaps - 1);
		};
		loadDigits().then((d) => {
			if (cancelled) return;
			data = prepareData(d);
			ref = reference(data);
			trainer = createRun(data);
			frame = requestAnimationFrame(pump);
		});
		return () => {
			cancelled = true;
			cancelAnimationFrame(frame);
		};
	});

	let mode = $state<'manual' | 'model'>('manual');
	const algo = $derived(mode === 'model');
	const modeOptions = $derived([
		{ value: 'manual' as const, label: t(lang, 'fit.manual') },
		{ value: 'model' as const, label: t(lang, 'fit.model') }
	]);

	// --- You: be the encoder ---
	let target = $state(0);
	let handles = $state([{ x: 0, y: 0 }]);
	const yourCode = $derived<Code>([round3(handles[0].x), round3(handles[0].y)]);
	const testCodes = $derived(net && data ? encode(net, data.test) : []);
	const x = $derived(data ? data.test[target] : []);
	const encCode = $derived<Code>(testCodes[target] ?? [0, 0]);
	const encImg = $derived(net ? decode(net, encCode) : []);
	const encErr = $derived(net ? errorAt(net, x, encCode) : 0);
	const yourImg = $derived(net ? decode(net, yourCode) : []);
	const yourErr = $derived(net ? errorAt(net, x, yourCode) : 0);

	const pathStepper = new Stepper({ interval: 25 });
	let path = $state.raw<Code[] | null>(null);
	const pathZ = $derived(path ? path[pathStepper.index] : null);
	const pathImg = $derived(net && pathZ ? decode(net, pathZ) : []);
	const pathErr = $derived(net && pathZ ? errorAt(net, x, pathZ) : 0);
	const pathEnd = $derived(path ? path[path.length - 1] : null);
	const pathEndErr = $derived(net && pathEnd ? errorAt(net, x, pathEnd) : 0);
	$effect(() => () => {
		pathStepper.pause();
		algoStepper.pause();
	});
	function findBest() {
		if (!net) return;
		path = bestCodePath(net, x, encCode);
		pathStepper.load(path.length);
	}
	function clearPath() {
		pathStepper.pause();
		path = null;
		pathStepper.load(0, { play: false });
	}
	function pick(i: number) {
		const n = data?.test.length ?? 1;
		target = ((i % n) + n) % n;
		clearPath();
	}

	const pad = (lo: number, hi: number): [number, number] => {
		const d = (hi - lo || 1) * 0.15;
		return [lo - d, hi + d];
	};
	const extent = (pts: readonly (readonly number[])[]) => ({
		x: pad(Math.min(...pts.map((p) => p[0])), Math.max(...pts.map((p) => p[0]))),
		y: pad(Math.min(...pts.map((p) => p[1])), Math.max(...pts.map((p) => p[1])))
	});
	const youDomain = $derived(extent(path ? [...testCodes, ...path] : testCodes));

	// --- Algorithm: replay of the training ---
	const algoStepper = new Stepper({ interval: 220 });
	let algoPlayed = false;
	$effect(() => {
		if (mode === 'model' && ready && !algoPlayed) {
			algoPlayed = true;
			algoStepper.load(nSnaps);
		}
	});
	const epoch = $derived(algoStepper.index * SNAP_EVERY);
	const point = $derived(curve[epoch]);
	const algoNet = $derived(point?.net ?? null);
	const algoCodes = $derived(algoNet && data ? encode(algoNet, data.test) : []);
	const algoDomain = $derived(ready ? extent([...testCodes, ...algoCodes]) : extent([[0, 0]]));
	const showcase = $derived(
		data
			? Array.from({ length: 10 }, (_, c) => data!.testLabels.indexOf(c)).filter((i) => i >= 0)
			: []
	);
	const algoRecon = $derived(algoNet && data ? reconstruct(algoNet, data.test) : []);
	const aeClass = $derived(data ? perClass(data, algoRecon) : []);

	const lossTop = 0.1;
	const lossAt = (k: 'train' | 'val') =>
		curve.slice(0, epoch + 1).map((p, e) => ({ x: e, y: Math.min(p[k], lossTop) }));
	const lossLegend = $derived([
		{ label: L.legTest, color: 'var(--series-2)' },
		{ label: L.legTrain, color: 'var(--series-2)', dashed: true }
	]);
	const classLegend = $derived([
		{ label: L.legPca, color: 'var(--series-1)', kind: 'swatch' as const },
		{ label: L.legAe, color: 'var(--series-2)', kind: 'swatch' as const }
	]);
	const youLegend = $derived([
		{ label: L.legTarget, color: 'var(--series-2)', kind: 'ring' as const },
		{ label: L.legYours, color: 'var(--series-3)', kind: 'dot' as const },
		{ label: L.legPath, color: 'var(--series-2)' }
	]);

	const pyParams = $derived({ target, code: yourCode });
</script>

{#snippet digit(values: readonly number[], name: string, err: number | null, wide = false)}
	<figure class="img" class:wide>
		<DigitImage {values} label={err === null ? name : fill(L.imgLabel, { name, v: f4(err) })} />
		<figcaption>
			<span>{name}</span>
			{#if err !== null}<span class="tabular err">{f4(err)}</span>{/if}
		</figcaption>
	</figure>
{/snippet}

<div class="panel sim">
	{#if !data}
		<p class="note" role="status">{L.loading}</p>
	{:else if !ready}
		<p class="note" role="status">{fill(L.training, { e: doneEpochs, n: EPOCHS })}</p>
		<progress
			max={EPOCHS}
			value={doneEpochs}
			aria-label={fill(L.training, { e: doneEpochs, n: EPOCHS })}
		></progress>
	{:else if net && ref}
		<div class="topbar">
			<div class="field">
				<span class="label">{t(lang, 'fit.mode')}</span>
				<SegmentedControl label={t(lang, 'fit.mode')} options={modeOptions} bind:value={mode} />
			</div>
		</div>

		{#if !algo}
			<h3>{L.youTitle}</h3>
			<p class="note">{L.youText}</p>
			<div class="pick">
				<Button onclick={() => pick(target - 1)} aria-label={L.prev}>←</Button>
				<span class="status tabular" role="status"
					>{fill(L.target, {
						i: target + 1,
						n: data.test.length,
						c: data.testLabels[target]
					})}</span
				>
				<Button onclick={() => pick(target + 1)} aria-label={L.next}>→</Button>
			</div>
			<div class="yougrid">
				<div class="plot">
					<LabelMap
						codes={testCodes}
						labels={data.testLabels}
						xDomain={youDomain.x}
						yDomain={youDomain.y}
						label={L.mapChart}
						xLabel={L.zAxis1}
						yLabel={L.zAxis2}
						ringed={[target]}
						ringColor="var(--series-2)"
						ringWidth={2.5}
					>
						{#snippet overlay({ xs, ys, innerWidth, innerHeight })}
							{#if path}
								<Line
									points={path.slice(0, pathStepper.index + 1).map((p) => ({ x: p[0], y: p[1] }))}
									xScale={xs}
									yScale={ys}
									color="var(--series-2)"
									width={2}
								/>
								{#if pathZ}
									<circle
										cx={xs(pathZ[0])}
										cy={ys(pathZ[1])}
										r="5"
										fill="var(--series-2)"
										stroke="var(--surface)"
										stroke-width="2"
									/>
								{/if}
							{/if}
							<DraggablePoints
								bind:points={() => handles, (v) => (handles = v)}
								xScale={xs}
								yScale={ys}
								{innerWidth}
								{innerHeight}
								radius={9}
								color="var(--series-3)"
								describe={(p) => fill(L.markerLabel, { a: f2(p.x), b: f2(p.y) })}
							/>
						{/snippet}
					</LabelMap>
					<Legend items={youLegend} />
				</div>
				<div class="imgs">
					{@render digit(
						data.pixels[480 + target].map((v) => v / 16),
						L.imgTarget,
						null
					)}
					{@render digit(encImg, L.imgEnc, encErr)}
					{@render digit(yourImg, L.imgYours, yourErr)}
					{#if path}
						{@render digit(pathImg, fill(L.imgBest, { s: pathStepper.index }), pathErr)}
					{/if}
				</div>
			</div>
			<p class="note">{L.explore}</p>

			<div class="board">
				<Scoreboard
					metric={L.metric}
					yours={path ? pathErr : yourErr}
					yoursLabel={path ? fill(L.gdLabel, { s: pathStepper.index }) : L.yoursLabel}
					yoursColor={path ? 'var(--series-2)' : 'var(--series-3)'}
					best={encErr}
					bestLabel={L.encoderLabel}
					format={f4}
					matchedText=""
					showGap={false}
				/>
				{#if path}
					<p class="note tabular">
						{fill(L.yourNote, { a: f2(yourCode[0]), b: f2(yourCode[1]), v: f4(yourErr) })}
					</p>
				{/if}
			</div>

			<div class="buttons">
				<Button variant="primary" onclick={findBest}>{L.find}</Button>
				{#if path}<Button onclick={clearPath}>{L.clear}</Button>{/if}
			</div>
			<p class="note">{fill(L.findHint, { n: BEST_STEPS })}</p>
			{#if path}
				<PlayControls stepper={pathStepper} />
				<p class="note tabular" role="status">
					{fill(L.result, {
						n: BEST_STEPS,
						a: f2(pathEnd![0]),
						b: f2(pathEnd![1]),
						v: f4(pathEndErr),
						e: f4(encErr)
					})}
					<strong>{pathEndErr < encErr ? L.better : L.notBetter}</strong>
				</p>
				<p class="note">{L.why}</p>
			{/if}
		{:else}
			<h3>{L.algoTitle}</h3>
			<p class="note">{fill(L.algoText, { n: EPOCHS })}</p>
			<PlayControls stepper={algoStepper} />
			<p class="status tabular" role="status">
				{fill(L.epochLine, {
					e: epoch,
					n: EPOCHS,
					a: f4(point?.train ?? 0),
					b: f4(point?.val ?? 0)
				})}
			</p>
			<div class="charts">
				<div class="plot">
					<LabelMap
						codes={algoCodes}
						labels={data.testLabels}
						xDomain={algoDomain.x}
						yDomain={algoDomain.y}
						label={L.mapChartAlgo}
						xLabel={L.zAxis1}
						yLabel={L.zAxis2}
						ringed={showcase}
					/>
				</div>
				<div class="plot">
					<Chart
						label={L.lossChart}
						height={340}
						margin={{ top: 14, right: 12, bottom: 42, left: 56 }}
					>
						{#snippet children({ innerWidth, innerHeight })}
							{@const sx = scaleLinear().domain([0, EPOCHS]).range([0, innerWidth])}
							{@const sy = scaleLinear().domain([0.02, lossTop]).range([innerHeight, 0])}
							<AxisY
								scale={sy}
								{innerWidth}
								ticks={7}
								format={(v) => fmt(lang, v, 2)}
								label={L.mseAxis}
								grid
							/>
							<AxisX scale={sx} {innerHeight} ticks={6} label={L.epochAxis} />
							<RuleY
								value={meanTest}
								yScale={sy}
								{innerWidth}
								label={L.refMean}
								labelAnchor="end"
							/>
							<RuleY value={pcaTest} yScale={sy} {innerWidth} label={L.refPca} labelAnchor="end" />
							<Line
								points={lossAt('train')}
								xScale={sx}
								yScale={sy}
								color="var(--series-2)"
								width={1.8}
								dashed
							/>
							<Line points={lossAt('val')} xScale={sx} yScale={sy} color="var(--series-2)" />
						{/snippet}
					</Chart>
					<Legend items={lossLegend} />
				</div>
			</div>

			<div class="board">
				<Scoreboard
					metric={L.board}
					yours={pcaTest}
					yoursLabel={L.pcaLabel}
					yoursColor="var(--series-1)"
					best={point?.val ?? null}
					bestLabel={fill(L.aeLabel, { e: epoch })}
					format={f4}
					matchedText=""
					showGap={false}
				/>
			</div>

			<div class="see">
				<h3>{L.showcase}</h3>
				<div class="strip" style:--n={showcase.length}>
					{#each showcase as i (i)}
						<div class="col">
							<span class="cap">{data.testLabels[i]}</span>
							<DigitImage
								values={data.test[i]}
								label={fill(L.digitLabel, { c: data.testLabels[i] })}
							/>
							<DigitImage
								values={algoRecon[i] ?? []}
								label={fill(L.rebuiltLabel, {
									c: data.testLabels[i],
									v: f4(algoRecon[i] ? errorAt(algoNet!, data.test[i], algoCodes[i]) : 0)
								})}
							/>
						</div>
					{/each}
				</div>
				<p class="note">{L.rowNote}</p>
			</div>

			<div class="see">
				<h3>{L.classTitle}</h3>
				<Chart
					label={L.classChart}
					height={230}
					margin={{ top: 10, right: 12, bottom: 44, left: 56 }}
				>
					{#snippet children({ innerWidth, innerHeight })}
						{@const sx = scaleBand<number>()
							.domain([0, 1, 2, 3, 4, 5, 6, 7, 8, 9])
							.range([0, innerWidth])
							.paddingInner(0.2)}
						{@const sy = scaleLinear().domain([0, 0.08]).range([innerHeight, 0])}
						{@const bw = sx.bandwidth() / 2}
						<AxisY
							scale={sy}
							{innerWidth}
							ticks={4}
							format={(v) => fmt(lang, v, 2)}
							label={L.mseAxis}
							grid
						/>
						<g transform="translate(0,{innerHeight})">
							<line x1="0" x2={innerWidth} stroke="var(--axis)" />
							{#each [0, 1, 2, 3, 4, 5, 6, 7, 8, 9] as c (c)}
								<text class="tick" x={sx(c)! + bw} y="16" text-anchor="middle">{c}</text>
							{/each}
							<text class="tick" x={innerWidth / 2} y="36" text-anchor="middle">{L.classAxis}</text>
						</g>
						{#each aeClass as v, c (c)}
							<rect
								x={sx(c)}
								y={sy(pcaPerClass[c])}
								width={bw}
								height={innerHeight - sy(pcaPerClass[c])}
								fill="var(--series-1)"
							/>
							<rect
								x={sx(c)! + bw}
								y={sy(v)}
								width={bw}
								height={innerHeight - sy(v)}
								fill="var(--series-2)"
							/>
						{/each}
					{/snippet}
				</Chart>
				<Legend items={classLegend} />
			</div>
		{/if}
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
	.note strong {
		color: var(--ink);
	}
	.status {
		margin: 0;
		font-size: 0.9rem;
	}
	progress {
		width: 100%;
		accent-color: var(--series-2);
	}
	.pick,
	.buttons {
		display: flex;
		flex-wrap: wrap;
		gap: 0.5rem;
		align-items: center;
	}
	.yougrid,
	.charts {
		display: grid;
		grid-template-columns: minmax(0, 1.5fr) minmax(0, 1fr);
		gap: 1rem 1.5rem;
		align-items: start;
	}
	.charts {
		grid-template-columns: repeat(2, minmax(0, 1fr));
	}
	.plot {
		min-width: 0;
		display: grid;
		gap: 0.25rem;
	}
	.imgs {
		display: grid;
		grid-template-columns: repeat(2, minmax(0, 1fr));
		gap: 0.6rem;
		max-width: 22rem;
	}
	.img {
		margin: 0;
		display: grid;
		gap: 0.2rem;
		min-width: 0;
	}
	figcaption {
		display: flex;
		flex-wrap: wrap;
		justify-content: space-between;
		gap: 0 0.4rem;
		font-size: 0.8rem;
		color: var(--ink-2);
	}
	.err {
		color: var(--ink);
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
		gap: 0.5rem;
	}
	.strip {
		display: grid;
		grid-template-columns: repeat(var(--n), minmax(0, 1fr));
		gap: 0.3rem;
	}
	.col {
		display: grid;
		gap: 0.2rem;
		min-width: 0;
		justify-items: stretch;
	}
	.cap {
		font-size: 0.8rem;
		color: var(--ink-2);
		text-align: center;
	}
	.tick {
		font-size: 11px;
		fill: var(--ink-2);
	}
	@media (max-width: 720px) {
		.yougrid,
		.charts {
			grid-template-columns: minmax(0, 1fr);
		}
	}
</style>

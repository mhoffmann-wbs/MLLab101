<script lang="ts">
	import { untrack } from 'svelte';
	import { scaleLinear, scaleLog } from 'd3';
	import { currentLang, fmt, t } from '#lib/i18n/index.ts';
	import { loadDigits, DIGIT_SIDE } from '#lib/data/digits.ts';
	import {
		correlate2d,
		fitKernel,
		kernelMse,
		kernelPath,
		maxPool,
		reluGrid,
		toGrid,
		type Grid
	} from '#lib/ml/conv.ts';
	import Chart from '#lib/viz/Chart.svelte';
	import AxisX from '#lib/viz/AxisX.svelte';
	import AxisY from '#lib/viz/AxisY.svelte';
	import Line from '#lib/viz/Line.svelte';
	import Button from '#lib/ui/Button.svelte';
	import Slider from '#lib/ui/Slider.svelte';
	import SegmentedControl from '#lib/ui/SegmentedControl.svelte';
	import Scoreboard from '#lib/ui/Scoreboard.svelte';
	import PlayControls from '#lib/ui/PlayControls.svelte';
	import { Stepper } from '#lib/ui/stepper.svelte.ts';
	import PythonPanel from '#lib/python/PythonPanel.svelte';
	import Heatmap from './Heatmap.svelte';
	import KernelEditor from './KernelEditor.svelte';
	import TwoKernels from './TwoKernels.svelte';
	import {
		IDENTITY,
		MYSTERIES,
		PRESETS,
		pickDigits,
		relChange,
		roundK,
		shiftRight,
		tenPow,
		TWO_START
	} from './helpers.ts';
	import { python, pythonTwo } from './python.ts';

	const text = {
		en: {
			loading: 'Loading the digits…',
			exOne: 'One kernel',
			exTwo: 'Both edges (two kernels)',
			scenarioOne:
				'One 3×3 kernel slides over six handwritten digits. A hidden kernel has made target maps; find it.',
			scenarioTwo:
				'The target is the strength of vertical edges, whether the stroke goes from dark to bright or from bright to dark. Two kernels each pass through ReLU, and their maps are added.',
			digit: 'Digit',
			digitNote: 'Six digits from the bundled set; the score is computed on all six.',
			padding: 'Padding',
			pad: { valid: 'valid (no padding)', same: 'same (zero border)' },
			kernel: 'Your kernel',
			kernelAlgo: 'Kernel at this step',
			exact: 'Exact answer (least squares)',
			kernelCell: 'Kernel weight, row {r}, column {c}',
			presets: 'Presets',
			preset: {
				identity: 'Identity',
				blur: 'Blur',
				sharpen: 'Sharpen',
				sobelX: 'Vertical edge (Sobel x)',
				sobelY: 'Horizontal edge (Sobel y)',
				outline: 'Outline'
			},
			mystery: 'Hidden kernel',
			mysteryName: 'Mystery {m}',
			numbers: 'Numbers in the cells',
			on: 'on',
			off: 'off',
			shift: 'Shift the digit one pixel right',
			shiftBack: 'Back to the original position',
			shiftNote:
				'Shifted by {n} px. The relative change caused by the shift: ReLU map {a}, pooled map {b}.',
			slide: 'Slide the window over the image',
			slideStop: 'Stop sliding',
			image: `Image (${DIGIT_SIDE}×${DIGIT_SIDE})`,
			feature: 'Feature map',
			featureAlgo: 'Feature map (algorithm)',
			target: 'Target map',
			relu: 'After ReLU',
			pool: 'After 2×2 max pooling',
			noTarget: 'The target is made with valid padding, so it is only shown there.',
			scale: 'Orange: positive, blue: negative, white: zero. Negative numbers carry a minus sign.',
			pixel: 'Row {r}, column {c}: {v}',
			cell: 'Row {r}, column {c}: {v}',
			computeTitle: 'The computation',
			computeHint:
				'Hover or focus a cell of the feature map, or slide the window: you see the nine products behind it.',
			window: 'Window at rows {r0}–{r1}, columns {c0}–{c1}',
			product: '{w} × {x} = {p}',
			outside: 'outside the image: 0',
			sum: 'Sum',
			afterRelu: 'after ReLU',
			poolCalc: 'Maximum of the four values {vals}',
			poolResult: 'Pooled value',
			score: 'MSE to the target maps',
			algoFinal: 'Algorithm after {n} steps',
			optimizer: 'Adam, from your kernel',
			lr: 'Learning rate',
			steps: 'Steps',
			run: 'Let the algorithm fit',
			rerun: 'Run again from your kernel',
			reset: 'Start again',
			stepNote: 'Step {i} of {n}.',
			lossChart:
				'Line chart on a logarithmic scale of the mean squared error to the target maps after each step, with the current step marked.',
			lossTitle: 'MSE per step (log scale)',
			stepAxis: 'step',
			exactMse: 'The least-squares kernel reaches an MSE of {v}: the exact answer.',
			exactMatch: 'It is the hidden kernel.',
			imageLabel: `The digit as ${DIGIT_SIDE}×${DIGIT_SIDE} grey values`,
			featureLabel: 'Feature map',
			targetLabel: 'Target map made by the hidden kernel',
			reluLabel: 'Feature map after ReLU',
			poolLabel: 'Map after 2×2 max pooling',
			kernelLabel: 'Kernel weights',
			exactLabel: 'Least-squares kernel',
			poolCell: 'Pooled cell row {r}, column {c}: {v}'
		},
		de: {
			loading: 'Die Ziffern werden geladen …',
			exOne: 'Ein Kernel',
			exTwo: 'Beide Kanten (zwei Kernel)',
			scenarioOne:
				'Ein 3×3-Kernel gleitet über sechs handgeschriebene Ziffern. Ein versteckter Kernel hat Zielkarten erzeugt; finde ihn.',
			scenarioTwo:
				'Das Ziel ist die Stärke senkrechter Kanten, ob der Strich von dunkel nach hell geht oder von hell nach dunkel. Zwei Kernel laufen jeweils durch ReLU, und ihre Karten werden addiert.',
			digit: 'Ziffer',
			digitNote:
				'Sechs Ziffern aus dem mitgelieferten Datensatz; der Score wird über alle sechs berechnet.',
			padding: 'Padding',
			pad: { valid: 'valid (ohne Rand)', same: 'same (Nullrand)' },
			kernel: 'Dein Kernel',
			kernelAlgo: 'Kernel in diesem Schritt',
			exact: 'Exakte Lösung (kleinste Quadrate)',
			kernelCell: 'Kernel-Gewicht, Zeile {r}, Spalte {c}',
			presets: 'Vorlagen',
			preset: {
				identity: 'Identität',
				blur: 'Weichzeichnen',
				sharpen: 'Schärfen',
				sobelX: 'Senkrechte Kante (Sobel x)',
				sobelY: 'Waagerechte Kante (Sobel y)',
				outline: 'Umriss'
			},
			mystery: 'Versteckter Kernel',
			mysteryName: 'Rätsel {m}',
			numbers: 'Zahlen in den Zellen',
			on: 'an',
			off: 'aus',
			shift: 'Ziffer um ein Pixel nach rechts schieben',
			shiftBack: 'Zurück an die ursprüngliche Stelle',
			shiftNote:
				'Um {n} px verschoben. Relative Änderung durch die Verschiebung: ReLU-Karte {a}, gepoolte Karte {b}.',
			slide: 'Fenster über das Bild schieben',
			slideStop: 'Schieben beenden',
			image: `Bild (${DIGIT_SIDE}×${DIGIT_SIDE})`,
			feature: 'Merkmalskarte',
			featureAlgo: 'Merkmalskarte (Algorithmus)',
			target: 'Zielkarte',
			relu: 'Nach ReLU',
			pool: 'Nach 2×2-Max-Pooling',
			noTarget: 'Das Ziel entsteht mit valid-Padding und wird deshalb nur dort gezeigt.',
			scale: 'Orange: positiv, Blau: negativ, Weiß: null. Negative Zahlen tragen ein Minuszeichen.',
			pixel: 'Zeile {r}, Spalte {c}: {v}',
			cell: 'Zeile {r}, Spalte {c}: {v}',
			computeTitle: 'Die Rechnung',
			computeHint:
				'Fahre über eine Zelle der Merkmalskarte oder fokussiere sie, oder schieb das Fenster: Du siehst die neun Produkte dahinter.',
			window: 'Fenster in den Zeilen {r0}–{r1}, Spalten {c0}–{c1}',
			product: '{w} × {x} = {p}',
			outside: 'außerhalb des Bildes: 0',
			sum: 'Summe',
			afterRelu: 'nach ReLU',
			poolCalc: 'Maximum der vier Werte {vals}',
			poolResult: 'Gepoolter Wert',
			score: 'MSE zu den Zielkarten',
			algoFinal: 'Algorithmus nach {n} Schritten',
			optimizer: 'Adam, ab deinem Kernel',
			lr: 'Lernrate',
			steps: 'Schritte',
			run: 'Algorithmus anpassen lassen',
			rerun: 'Nochmal von deinem Kernel starten',
			reset: 'Neu starten',
			stepNote: 'Schritt {i} von {n}.',
			lossChart:
				'Liniendiagramm auf logarithmischer Skala des mittleren quadratischen Fehlers zu den Zielkarten nach jedem Schritt, mit markiertem aktuellem Schritt.',
			lossTitle: 'MSE pro Schritt (log. Skala)',
			stepAxis: 'Schritt',
			exactMse: 'Der Kernel der kleinsten Quadrate erreicht einen MSE von {v}: die exakte Lösung.',
			exactMatch: 'Es ist der versteckte Kernel.',
			imageLabel: `Die Ziffer als ${DIGIT_SIDE}×${DIGIT_SIDE} Grauwerte`,
			featureLabel: 'Merkmalskarte',
			targetLabel: 'Zielkarte, vom versteckten Kernel erzeugt',
			reluLabel: 'Merkmalskarte nach ReLU',
			poolLabel: 'Karte nach 2×2-Max-Pooling',
			kernelLabel: 'Kernel-Gewichte',
			exactLabel: 'Kernel der kleinsten Quadrate',
			poolCell: 'Gepoolte Zelle Zeile {r}, Spalte {c}: {v}'
		}
	};

	const lang = $derived(currentLang());
	const L = $derived(text[lang]);
	const fill = (s: string, vars: Record<string, string | number>) =>
		s.replace(/\{(\w+)\}/g, (_, k) => String(vars[k]));
	const cp = (g: Grid): Grid => g.map((r) => [...r]);
	/** Short number: at most two decimals, no trailing zeros, true minus sign. */
	const num = (v: number, d = 2) =>
		new Intl.NumberFormat(lang === 'de' ? 'de-DE' : 'en-US', {
			maximumFractionDigits: d,
			useGrouping: false
		})
			.format(Math.abs(v) < 0.5 * 10 ** -d ? 0 : v)
			.replace('-', '−');
	const num1 = (v: number) => num(v, 1);
	const mseFmt = (v: number) =>
		v > 0 && v < 0.001
			? v
					.toExponential(1)
					.replace('.', lang === 'de' ? ',' : '.')
					.replace('-', '−')
			: fmt(lang, v, 3);
	const pct = (v: number) => `${fmt(lang, v * 100, 0)} %`;

	const STRIDE_TARGET = 100;
	const NO_HOVER = null;

	// --- data ---
	let rawDigits = $state<{ pixels: number[]; label: number }[] | null>(null);
	$effect(() => {
		loadDigits().then((d) => (rawDigits = pickDigits(d)));
	});
	const train = $derived((rawDigits ?? []).map((d) => toGrid(d.pixels.map((p) => p / 16))));

	// --- state ---
	let example = $state<'one' | 'two'>('one');
	let kernels2 = $state<Grid[]>(TWO_START.map((k) => k.map((r) => [...r])));
	let lr2 = $state(0.05);
	let steps2 = $state(200);
	let mode = $state<'manual' | 'model'>('manual');
	let which = $state('0');
	let padding = $state<'valid' | 'same'>('valid');
	let mystery = $state<'A' | 'B' | 'C'>('A');
	let kernel = $state<Grid>(cp(IDENTITY));
	let shift = $state(0);
	let numbers = $state<'on' | 'off'>('off');
	let lr = $state(0.05);
	let steps = $state(200);
	let hover = $state<{ map: 'feat' | 'relu' | 'pool'; r: number; c: number } | null>(NO_HOVER);
	let slideActive = $state(false);
	const stepper = new Stepper({ interval: 50 });
	const slide = new Stepper({ interval: 60 });

	// --- the task and the algorithm (cheap enough to always have ready) ---
	const mysteryKernel = $derived(MYSTERIES.find((m) => m.id === mystery)!.kernel);
	const targets = $derived(train.map((img) => correlate2d(img, mysteryKernel, 'valid')));
	const yourMse = $derived(train.length ? kernelMse(train, targets, kernel) : 0);
	const path = $derived(
		train.length
			? kernelPath(train, targets, kernel, { kind: 'adam', learningRate: lr }, steps)
			: [kernel]
	);
	const pathMse = $derived(train.length ? path.map((k) => kernelMse(train, targets, k)) : [0]);
	const exact = $derived(train.length ? fitKernel(train, targets, 3) : kernel);
	const exactMse = $derived(train.length ? kernelMse(train, targets, exact) : 0);
	const shownIdx = $derived.by(() => {
		const stride = Math.max(1, Math.ceil(steps / STRIDE_TARGET));
		const out: number[] = [];
		for (let i = 0; i <= steps; i += stride) out.push(i);
		if (out[out.length - 1] !== steps) out.push(steps);
		return out;
	});
	$effect(() => {
		const n = shownIdx.length;
		void path;
		untrack(() => stepper.load(n, { play: false }));
	});
	$effect(() => {
		void padding;
		untrack(() => {
			slide.pause();
			slideActive = false;
		});
	});
	$effect(() => () => {
		stepper.pause();
		slide.pause();
	});
	const stepNow = $derived(shownIdx[Math.min(stepper.index, shownIdx.length - 1)]);
	const algo = $derived(mode === 'model');
	const shownKernel = $derived(algo ? path[stepNow] : kernel);
	const shownMse = $derived(algo ? pathMse[stepNow] : yourMse);
	const finalMse = $derived(pathMse[steps]);

	// --- the maps ---
	const img = $derived(train.length ? shiftRight(train[Number(which)], shift) : []);
	const mapsOf = (image: Grid, k: Grid) => {
		const feat = correlate2d(image, k, padding);
		const relu = reluGrid(feat);
		return { feat, relu, pool: maxPool(relu, 2) };
	};
	const maps = $derived(train.length ? mapsOf(img, shownKernel) : null);
	const targetMap = $derived(train.length ? correlate2d(img, mysteryKernel, 'valid') : []);
	const mapMax = $derived(
		Math.max(
			0.5,
			...(maps?.feat.flat().map(Math.abs) ?? []),
			...(padding === 'valid' ? targetMap.flat().map(Math.abs) : [])
		)
	);
	const shiftChange = $derived.by(() => {
		if (!train.length || shift === 0) return null;
		const base = mapsOf(train[Number(which)], shownKernel);
		return { relu: relChange(base.relu, maps!.relu), pool: relChange(base.pool, maps!.pool) };
	});

	// --- hover / slide: which cell is being explained ---
	const padOff = $derived(padding === 'same' ? 1 : 0);
	const mapW = $derived(maps?.feat[0]?.length ?? DIGIT_SIDE - 2);
	const focus = $derived.by(() => {
		if (slideActive && maps)
			return { map: 'feat' as const, r: Math.floor(slide.index / mapW), c: slide.index % mapW };
		return hover;
	});
	const inWindow = (r: number, c: number) =>
		!!focus &&
		focus.map !== 'pool' &&
		r >= focus.r - padOff &&
		r < focus.r - padOff + 3 &&
		c >= focus.c - padOff &&
		c < focus.c - padOff + 3;
	const inBlock = (r: number, c: number) =>
		focus?.map === 'pool' && Math.floor(r / 2) === focus.r && Math.floor(c / 2) === focus.c;
	const calc = $derived.by(() => {
		if (!focus || !maps || !img.length) return null;
		if (focus.map === 'pool') {
			const vals = [0, 1].flatMap((u) =>
				[0, 1].map((v) => maps.relu[focus.r * 2 + u][focus.c * 2 + v])
			);
			return { kind: 'pool' as const, vals, max: maps.pool[focus.r][focus.c] };
		}
		const r0 = focus.r - padOff;
		const c0 = focus.c - padOff;
		const cells = shownKernel.flatMap((row, u) =>
			row.map((w, v) => {
				const x = img[r0 + u]?.[c0 + v];
				return { w, x, p: x === undefined ? 0 : w * x };
			})
		);
		const sum = cells.reduce((a, b) => a + b.p, 0);
		return { kind: 'conv' as const, cells, sum, r0, c0 };
	});

	function setHover(map: 'feat' | 'relu' | 'pool') {
		return (cell: { r: number; c: number } | null) => {
			if (cell && slideActive) {
				slide.pause();
				slideActive = false;
			}
			if (cell) hover = { map, ...cell };
			else if (hover?.map === map) hover = null;
		};
	}
	function toggleSlide() {
		if (slideActive) {
			slide.pause();
			slideActive = false;
			return;
		}
		hover = null;
		slideActive = true;
		slide.load((maps?.feat.length ?? DIGIT_SIDE - 2) * mapW);
	}

	function setPreset(k: Grid) {
		kernel = cp(k);
	}
	function reset() {
		stepper.pause();
		kernel = cp(IDENTITY);
		lr = 0.05;
		steps = 200;
		shift = 0;
	}

	const activeFeat = $derived(focus && focus.map !== 'pool' ? { r: focus.r, c: focus.c } : null);
	const activePool = $derived(focus?.map === 'pool' ? { r: focus.r, c: focus.c } : null);

	const exampleOptions = $derived([
		{ value: 'one' as const, label: L.exOne },
		{ value: 'two' as const, label: L.exTwo }
	]);
	function setExample(next: 'one' | 'two') {
		if (next === example) return;
		stepper.pause();
		slide.pause();
		slideActive = false;
		hover = null;
		stepper.load(shownIdx.length, { play: false });
		example = next;
	}
	const modeOptions = $derived([
		{ value: 'manual' as const, label: t(lang, 'fit.manual') },
		{ value: 'model' as const, label: t(lang, 'fit.model') }
	]);
	const digitOptions = $derived(
		(rawDigits ?? []).map((d, i) => ({ value: String(i), label: String(d.label) }))
	);
	const padOptions = $derived([
		{ value: 'valid' as const, label: L.pad.valid },
		{ value: 'same' as const, label: L.pad.same }
	]);
	const mysteryOptions = $derived(
		MYSTERIES.map((m) => ({ value: m.id, label: fill(L.mysteryName, { m: m.id }) }))
	);
	const numOptions = $derived([
		{ value: 'on' as const, label: L.on },
		{ value: 'off' as const, label: L.off }
	]);
	const cellName = (r: number, c: number) => fill(L.kernelCell, { r: r + 1, c: c + 1 });
	const nameCell = (tpl: string) => (r: number, c: number, v: number) =>
		fill(tpl, { r: r + 1, c: c + 1, v: num(v) });

	// --- loss chart ---
	const lossLo = $derived(
		10 ** Math.floor(Math.log10(Math.max(1e-9, Math.min(...pathMse.filter((v) => v > 0), 1))))
	);
	const lossHi = $derived(10 ** Math.ceil(Math.log10(Math.max(...pathMse, 1e-9) * 1.01)));
	const lossTicks = $derived.by(() => {
		const out: number[] = [];
		for (let v = lossLo; v <= lossHi * 1.0001; v *= 10) out.push(v);
		return out;
	});
	const clampLoss = (v: number) => Math.max(v, lossLo);
	const matchesMystery = $derived(
		exact.every((row, r) => row.every((v, c) => Math.abs(v - mysteryKernel[r][c]) < 1e-3))
	);
</script>

<div class="panel sim">
	{#if !rawDigits}
		<p class="note">{L.loading}</p>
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
			<p class="note scenario">{example === 'two' ? L.scenarioTwo : L.scenarioOne}</p>
		</div>
		<div class="topbar">
			<div class="field">
				<span class="label">{t(lang, 'fit.mode')}</span>
				<SegmentedControl label={t(lang, 'fit.mode')} options={modeOptions} bind:value={mode} />
			</div>
			<div class="field">
				<span class="label">{L.digit}</span>
				<SegmentedControl label={L.digit} options={digitOptions} bind:value={which} />
			</div>
			{#if example === 'one'}
				<div class="field">
					<span class="label">{L.padding}</span>
					<SegmentedControl label={L.padding} options={padOptions} bind:value={padding} />
				</div>
			{/if}
			<div class="field">
				<span class="label">{L.numbers}</span>
				<SegmentedControl label={L.numbers} options={numOptions} bind:value={numbers} />
			</div>
		</div>

		{#if example === 'two'}
			<TwoKernels
				{train}
				bind:kernels={kernels2}
				bind:lr={lr2}
				bind:steps={steps2}
				which={Number(which)}
				{algo}
				numbers={numbers === 'on'}
				{num}
				{mseFmt}
			/>
		{:else}
			<div class="setup">
				<div class="kbox">
					<h3>{algo ? L.kernelAlgo : L.kernel}</h3>
					<KernelEditor
						kernel={shownKernel}
						label={L.kernelLabel}
						{cellName}
						readonly={algo}
						format={num}
						onchange={(r, c, v) => (kernel[r][c] = roundK(v))}
					/>
					{#if !algo}
						<div class="presets" role="group" aria-label={L.presets}>
							{#each PRESETS as p (p.id)}
								<Button onclick={() => setPreset(p.kernel)}
									>{L.preset[p.id as keyof typeof L.preset]}</Button
								>
							{/each}
						</div>
					{/if}
				</div>
				<div class="kbox">
					<div class="field">
						<span class="label">{L.mystery}</span>
						<SegmentedControl label={L.mystery} options={mysteryOptions} bind:value={mystery} />
					</div>
					<div class="buttons">
						<Button onclick={() => (shift = (shift + 1) % 4)}
							>{shift === 3 ? L.shiftBack : L.shift}</Button
						>
						<Button onclick={toggleSlide}>{slideActive ? L.slideStop : L.slide}</Button>
					</div>
					{#if shiftChange}
						<p class="note">
							{fill(L.shiftNote, {
								n: shift,
								a: pct(shiftChange.relu),
								b: pct(shiftChange.pool)
							})}
						</p>
					{/if}
				</div>
			</div>

			{#if slideActive}<PlayControls stepper={slide} />{/if}

			{#if maps}
				{@const tgtOn = padding === 'valid'}
				<div class="maps">
					<figure>
						<figcaption>{L.image}</figcaption>
						<Heatmap
							grid={img}
							kind="grey"
							max={1}
							label={L.imageLabel}
							hot={inWindow}
							cellLabel={nameCell(L.pixel)}
							format={num}
						/>
					</figure>
					<figure>
						<figcaption>{algo ? L.featureAlgo : L.feature}</figcaption>
						<Heatmap
							grid={maps.feat}
							kind="div"
							max={mapMax}
							label={L.featureLabel}
							numbers={numbers === 'on'}
							format={num1}
							cellLabel={nameCell(L.cell)}
							interactive
							hot={inBlock}
							active={activeFeat}
							onhover={setHover('feat')}
						/>
					</figure>
					<figure>
						<figcaption>{L.target}</figcaption>
						{#if tgtOn}
							<Heatmap
								grid={targetMap}
								kind="div"
								max={mapMax}
								label={L.targetLabel}
								numbers={numbers === 'on'}
								format={num1}
								cellLabel={nameCell(L.cell)}
							/>
						{:else}
							<p class="note">{L.noTarget}</p>
						{/if}
					</figure>
					<figure>
						<figcaption>{L.relu}</figcaption>
						<Heatmap
							grid={maps.relu}
							kind="pos"
							max={mapMax}
							label={L.reluLabel}
							numbers={numbers === 'on'}
							format={num1}
							cellLabel={nameCell(L.cell)}
							interactive
							hot={inBlock}
							active={activeFeat}
							onhover={setHover('relu')}
						/>
					</figure>
					<figure>
						<figcaption>{L.pool}</figcaption>
						<Heatmap
							grid={maps.pool}
							kind="pos"
							max={mapMax}
							label={L.poolLabel}
							numbers={numbers === 'on'}
							format={num1}
							cellLabel={nameCell(L.poolCell)}
							interactive
							active={activePool}
							onhover={setHover('pool')}
						/>
					</figure>
				</div>
				<p class="note">{L.scale}</p>

				<div class="calc" aria-live="polite">
					<h3>{L.computeTitle}</h3>
					{#if !calc}
						<p class="note">{L.computeHint}</p>
					{:else if calc.kind === 'conv'}
						<p class="note">
							{fill(L.window, {
								r0: calc.r0 + 1,
								r1: calc.r0 + 3,
								c0: calc.c0 + 1,
								c1: calc.c0 + 3
							})}
						</p>
						<div class="prods tabular">
							{#each calc.cells as cell, i (i)}
								<span class:dim={cell.x === undefined}>
									{cell.x === undefined
										? L.outside
										: fill(L.product, { w: num(cell.w), x: num(cell.x), p: num(cell.p) })}
								</span>
							{/each}
						</div>
						<p class="tabular result">
							{L.sum} = <strong>{num(calc.sum, 3)}</strong>, {L.afterRelu}
							<strong>{num(Math.max(0, calc.sum), 3)}</strong>
						</p>
					{:else}
						<p class="tabular result">
							{fill(L.poolCalc, { vals: calc.vals.map((v) => num(v)).join(', ') })}:
							{L.poolResult} <strong>{num(calc.max, 3)}</strong>
						</p>
					{/if}
				</div>
			{/if}

			<div class="readout">
				<Scoreboard
					metric={L.score}
					yoursLabel={algo ? t(lang, 'fit.current') : undefined}
					yoursColor={algo ? 'var(--series-2)' : undefined}
					yours={shownMse}
					best={finalMse}
					bestLabel={fill(L.algoFinal, { n: steps })}
					format={mseFmt}
					matchedText={algo ? '' : undefined}
					showGap={false}
				/>
			</div>

			{#if algo}
				<div class="controls">
					<Slider
						label={L.lr}
						bind:value={lr}
						min={0.01}
						max={0.3}
						step={0.01}
						format={(v) => fmt(lang, v, 2)}
					/>
					<Slider
						label={L.steps}
						bind:value={steps}
						min={50}
						max={300}
						step={10}
						format={(v) => fmt(lang, v, 0)}
					/>
				</div>
				<div class="buttons">
					<Button variant="primary" onclick={() => stepper.load(shownIdx.length)}
						>{stepper.index > 0 ? L.rerun : t(lang, 'fit.run')}</Button
					>
					<Button onclick={reset}>{L.reset}</Button>
				</div>
				<PlayControls {stepper} />
				<p class="note tabular">
					{L.optimizer}. {fill(L.stepNote, { i: stepNow, n: steps })}
				</p>

				<div class="losschart">
					<h3>{L.lossTitle}</h3>
					<Chart
						label={L.lossChart}
						height={190}
						margin={{ top: 8, right: 12, bottom: 34, left: 60 }}
					>
						{#snippet children({ innerWidth, innerHeight })}
							{@const sx = scaleLinear().domain([0, steps]).range([0, innerWidth])}
							{@const sy = scaleLog().domain([lossLo, lossHi]).range([innerHeight, 0])}
							<AxisY scale={sy} {innerWidth} tickValues={lossTicks} format={tenPow} />
							<AxisX scale={sx} {innerHeight} ticks={5} label={L.stepAxis} />
							<Line
								points={pathMse.map((v, i) => ({ x: i, y: clampLoss(v) }))}
								xScale={sx}
								yScale={sy}
								color="var(--series-2)"
							/>
							<circle class="now" cx={sx(stepNow)} cy={sy(clampLoss(pathMse[stepNow]))} r="5" />
						{/snippet}
					</Chart>
				</div>

				<div class="kbox">
					<h3>{L.exact}</h3>
					<KernelEditor
						kernel={exact}
						label={L.exactLabel}
						{cellName}
						readonly
						format={(v) => num(v, 3)}
					/>
					<p class="note">
						{fill(L.exactMse, { v: mseFmt(exactMse) })}
						{#if matchesMystery}{L.exactMatch}{/if}
					</p>
				</div>
			{:else}
				<p class="note">{L.digitNote}</p>
			{/if}
		{/if}
	{/if}
</div>

{#if rawDigits && example === 'two'}
	<PythonPanel
		code={pythonTwo({
			which: Number(which),
			kernels: kernels2,
			learningRate: lr2,
			steps: steps2
		})}
	/>
{:else if rawDigits}
	<PythonPanel
		code={python({
			which: Number(which),
			shift,
			padding,
			kernel,
			mystery: mysteryKernel,
			learningRate: lr,
			steps
		})}
	/>
{/if}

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
	.note {
		font-size: 0.85rem;
		color: var(--ink-2);
		margin: 0;
	}
	.setup {
		display: grid;
		grid-template-columns: repeat(auto-fit, minmax(240px, 1fr));
		gap: 1rem 1.5rem;
		align-items: start;
	}
	.kbox {
		display: grid;
		gap: 0.6rem;
		justify-items: start;
		min-width: 0;
	}
	.presets,
	.buttons {
		display: flex;
		flex-wrap: wrap;
		gap: 0.4rem;
	}
	.maps {
		display: grid;
		grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
		gap: 1rem;
		align-items: start;
	}
	figure {
		margin: 0;
		display: grid;
		gap: 0.3rem;
		min-width: 0;
	}
	figcaption {
		font-size: 0.85rem;
		font-weight: 600;
	}
	.calc {
		background: var(--surface-2);
		border-radius: 8px;
		padding: 0.7rem 1rem;
		display: grid;
		gap: 0.4rem;
		min-height: 9.5rem;
		align-content: start;
	}
	.prods {
		display: grid;
		grid-template-columns: repeat(3, minmax(0, 1fr));
		gap: 0.25rem 0.5rem;
		font-size: 0.85rem;
	}
	.dim {
		color: var(--ink-2);
	}
	.result {
		margin: 0;
	}
	.readout {
		background: var(--surface-2);
		border-radius: 8px;
		padding: 0.8rem 1rem;
	}
	.losschart {
		display: grid;
		gap: 0.25rem;
	}
	.now {
		fill: var(--series-2);
		stroke: var(--surface);
		stroke-width: 1.5;
	}
</style>

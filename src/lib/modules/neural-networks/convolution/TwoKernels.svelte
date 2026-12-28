<!--
	The "Both edges (two kernels)" example: two kernels, each followed by ReLU, and a second layer that
	adds the two rectified maps. The target is the strength of vertical edges in both directions,
	|Sobel x ⋆ image|, which no single kernel can produce.
-->
<script lang="ts">
	import { untrack } from 'svelte';
	import { scaleLinear, scaleLog } from 'd3';
	import { currentLang, fmt, t } from '#lib/i18n/index.ts';
	import {
		correlate2d,
		fitKernel,
		kernelMse,
		reluGrid,
		sumOfRelusMse,
		sumOfRelusPath,
		type Grid
	} from '#lib/ml/conv.ts';
	import { DIGIT_SIDE } from '#lib/data/digits.ts';
	import Chart from '#lib/viz/Chart.svelte';
	import AxisX from '#lib/viz/AxisX.svelte';
	import AxisY from '#lib/viz/AxisY.svelte';
	import Line from '#lib/viz/Line.svelte';
	import Button from '#lib/ui/Button.svelte';
	import Slider from '#lib/ui/Slider.svelte';
	import Scoreboard from '#lib/ui/Scoreboard.svelte';
	import PlayControls from '#lib/ui/PlayControls.svelte';
	import { Stepper } from '#lib/ui/stepper.svelte.ts';
	import Heatmap from './Heatmap.svelte';
	import KernelEditor from './KernelEditor.svelte';
	import { PRESETS, TWO_START, absEdgeTarget, logDomain, roundK, tenPow } from './helpers.ts';

	let {
		train,
		kernels = $bindable(),
		lr = $bindable(),
		steps = $bindable(),
		which,
		algo,
		numbers,
		num,
		mseFmt
	}: {
		/** The six digits as 14×14 grids, 0–1. */
		train: Grid[];
		/** Your two kernels, learning rate and steps (kept by the page for the Python snippet). */
		kernels: Grid[];
		lr: number;
		steps: number;
		which: number;
		algo: boolean;
		numbers: boolean;
		num: (v: number, d?: number) => string;
		mseFmt: (v: number) => string;
	} = $props();

	const text = {
		en: {
			kernel: 'Kernel {k}',
			kernelAlgo: 'Kernel {k} at this step',
			kernelLabel: 'Weights of kernel {k}',
			kernelCell: 'Kernel {k}, row {r}, column {c}',
			presets: 'Presets for kernel {k}',
			flip: 'Flip the signs',
			preset: {
				identity: 'Identity',
				blur: 'Blur',
				sharpen: 'Sharpen',
				sobelX: 'Vertical edge',
				sobelY: 'Horizontal edge',
				outline: 'Outline'
			},
			image: `Image (${DIGIT_SIDE}×${DIGIT_SIDE})`,
			imageLabel: `The digit as ${DIGIT_SIDE}×${DIGIT_SIDE} grey values`,
			reluK: 'Kernel {k} after ReLU',
			reluLabel: 'Feature map of kernel {k} after ReLU',
			sum: 'Sum of both (output)',
			sumLabel: 'Output: the two rectified maps added',
			target: 'Target: |vertical edge|',
			targetLabel: 'Target map: the strength of vertical edges in both directions',
			pixel: 'Row {r}, column {c}: {v}',
			cell: 'Row {r}, column {c}: {v}',
			scale: 'Orange: positive, blue: negative, white: zero.',
			computeTitle: 'The computation',
			computeHint: 'Hover or focus a cell of one of the three maps to see how it is made.',
			window: 'Window at rows {r0}–{r1}, columns {c0}–{c1}',
			lineK: 'Kernel {k}: sum of the nine products {z}, after ReLU {a}',
			lineSum: 'Output {a} + {b} = {s}; target {t}',
			score: 'MSE to the target maps',
			algoFinal: 'Algorithm after {n} steps',
			oneKernel:
				'One kernel alone gets no lower than about {v}: that is the best linear kernel (least squares on all windows), and ReLU does not help it.',
			same: 'Your two kernels are identical. They get the same gradient, so they stay identical at every step.',
			optimizer: 'Adam, from your two kernels',
			lr: 'Learning rate',
			steps: 'Steps',
			rerun: 'Run again from your kernels',
			reset: 'Start again',
			stepNote: 'Step {i} of {n}.',
			lossChart:
				'Line chart on a logarithmic scale of the mean squared error to the target maps after each step, with the current step marked.',
			lossTitle: 'MSE per step (log scale)',
			stepAxis: 'step'
		},
		de: {
			kernel: 'Kernel {k}',
			kernelAlgo: 'Kernel {k} in diesem Schritt',
			kernelLabel: 'Gewichte von Kernel {k}',
			kernelCell: 'Kernel {k}, Zeile {r}, Spalte {c}',
			presets: 'Vorlagen für Kernel {k}',
			flip: 'Vorzeichen umdrehen',
			preset: {
				identity: 'Identität',
				blur: 'Weichzeichnen',
				sharpen: 'Schärfen',
				sobelX: 'Senkrechte Kante',
				sobelY: 'Waagerechte Kante',
				outline: 'Umriss'
			},
			image: `Bild (${DIGIT_SIDE}×${DIGIT_SIDE})`,
			imageLabel: `Die Ziffer als ${DIGIT_SIDE}×${DIGIT_SIDE} Grauwerte`,
			reluK: 'Kernel {k} nach ReLU',
			reluLabel: 'Merkmalskarte von Kernel {k} nach ReLU',
			sum: 'Summe beider (Ausgabe)',
			sumLabel: 'Ausgabe: die beiden gleichgerichteten Karten addiert',
			target: 'Ziel: |senkrechte Kante|',
			targetLabel: 'Zielkarte: die Stärke senkrechter Kanten in beide Richtungen',
			pixel: 'Zeile {r}, Spalte {c}: {v}',
			cell: 'Zeile {r}, Spalte {c}: {v}',
			scale: 'Orange: positiv, Blau: negativ, Weiß: null.',
			computeTitle: 'Die Rechnung',
			computeHint:
				'Fahre über eine Zelle einer der drei Karten oder fokussiere sie, um zu sehen, wie sie entsteht.',
			window: 'Fenster in den Zeilen {r0}–{r1}, Spalten {c0}–{c1}',
			lineK: 'Kernel {k}: Summe der neun Produkte {z}, nach ReLU {a}',
			lineSum: 'Ausgabe {a} + {b} = {s}; Ziel {t}',
			score: 'MSE zu den Zielkarten',
			algoFinal: 'Algorithmus nach {n} Schritten',
			oneKernel:
				'Ein Kernel allein kommt nicht unter etwa {v}: So gut ist der beste lineare Kernel (kleinste Quadrate über alle Fenster), und ReLU hilft ihm nicht.',
			same: 'Deine beiden Kernel sind gleich. Sie bekommen denselben Gradienten und bleiben deshalb in jedem Schritt gleich.',
			optimizer: 'Adam, ab deinen beiden Kerneln',
			lr: 'Lernrate',
			steps: 'Schritte',
			rerun: 'Nochmal von deinen Kerneln starten',
			reset: 'Neu starten',
			stepNote: 'Schritt {i} von {n}.',
			lossChart:
				'Liniendiagramm auf logarithmischer Skala des mittleren quadratischen Fehlers zu den Zielkarten nach jedem Schritt, mit markiertem aktuellem Schritt.',
			lossTitle: 'MSE pro Schritt (log. Skala)',
			stepAxis: 'Schritt'
		}
	};

	const lang = $derived(currentLang());
	const L = $derived(text[lang]);
	const fill = (s: string, vars: Record<string, string | number>) =>
		s.replace(/\{(\w+)\}/g, (_, k) => String(vars[k]));
	const cp = (g: Grid): Grid => g.map((r) => [...r]);
	const num1 = (v: number) => num(v, 1);
	const STRIDE_TARGET = 100;

	// --- state ---
	let hover = $state<{ map: 'a' | 'b' | 'sum'; r: number; c: number } | null>(null);
	const stepper = new Stepper({ interval: 50 });

	// --- the task and the algorithm ---
	const targets = $derived(train.map(absEdgeTarget));
	const yourMse = $derived(sumOfRelusMse(train, targets, kernels));
	const path = $derived(
		sumOfRelusPath(train, targets, kernels, { kind: 'adam', learningRate: lr }, steps)
	);
	const pathMse = $derived(path.map((ks) => sumOfRelusMse(train, targets, ks)));
	const oneMse = $derived(kernelMse(train, targets, fitKernel(train, targets, 3)));
	const identical = $derived(
		kernels[0].every((row, r) => row.every((v, c) => v === kernels[1][r][c]))
	);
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
	$effect(() => () => stepper.pause());
	const stepNow = $derived(shownIdx[Math.min(stepper.index, shownIdx.length - 1)]);
	const shown = $derived(algo ? path[stepNow] : kernels);
	const shownMse = $derived(algo ? pathMse[stepNow] : yourMse);
	const finalMse = $derived(pathMse[steps]);

	// --- the maps of the chosen digit ---
	const img = $derived(train[which]);
	const z = $derived(shown.map((k) => correlate2d(img, k, 'valid')));
	const relus = $derived(z.map(reluGrid));
	const out = $derived(relus[0].map((row, r) => row.map((v, c) => v + relus[1][r][c])));
	const target = $derived(targets[which]);
	const mapMax = $derived(Math.max(0.5, ...out.flat(), ...target.flat()));

	const inWindow = (r: number, c: number) =>
		!!hover && r >= hover.r && r < hover.r + 3 && c >= hover.c && c < hover.c + 3;
	const setHover = (map: 'a' | 'b' | 'sum') => (cell: { r: number; c: number } | null) => {
		if (cell) hover = { map, ...cell };
		else if (hover?.map === map) hover = null;
	};
	const activeOf = (map: 'a' | 'b' | 'sum') =>
		hover?.map === map ? { r: hover.r, c: hover.c } : null;

	function setKernel(k: number, g: Grid) {
		kernels[k] = cp(g);
	}
	function flip(k: number) {
		kernels[k] = kernels[k].map((row) => row.map((v) => (v === 0 ? 0 : -v)));
	}
	function reset() {
		stepper.pause();
		kernels = TWO_START.map(cp);
		lr = 0.05;
		steps = 200;
	}

	const nameCell = (tpl: string) => (r: number, c: number, v: number) =>
		fill(tpl, { r: r + 1, c: c + 1, v: num(v) });
	const loss = $derived(logDomain(pathMse));
	const clampLoss = (v: number) => Math.max(v, loss.lo);
</script>

<div class="setup">
	{#each [0, 1] as k (k)}
		<div class="kbox">
			<h3>{fill(algo ? L.kernelAlgo : L.kernel, { k: k + 1 })}</h3>
			<KernelEditor
				kernel={shown[k]}
				label={fill(L.kernelLabel, { k: k + 1 })}
				cellName={(r, c) => fill(L.kernelCell, { k: k + 1, r: r + 1, c: c + 1 })}
				readonly={algo}
				format={num}
				onchange={(r, c, v) => (kernels[k][r][c] = roundK(v))}
			/>
			{#if !algo}
				<div class="presets" role="group" aria-label={fill(L.presets, { k: k + 1 })}>
					{#each PRESETS as p (p.id)}
						<Button onclick={() => setKernel(k, p.kernel)}
							>{L.preset[p.id as keyof typeof L.preset]}</Button
						>
					{/each}
					<Button onclick={() => flip(k)}>{L.flip}</Button>
				</div>
			{/if}
		</div>
	{/each}
</div>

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
	{#each [0, 1] as k (k)}
		{@const map = k === 0 ? ('a' as const) : ('b' as const)}
		<figure>
			<figcaption>{fill(L.reluK, { k: k + 1 })}</figcaption>
			<Heatmap
				grid={relus[k]}
				kind="pos"
				max={mapMax}
				label={fill(L.reluLabel, { k: k + 1 })}
				{numbers}
				format={num1}
				cellLabel={nameCell(L.cell)}
				interactive
				active={activeOf(map)}
				onhover={setHover(map)}
			/>
		</figure>
	{/each}
	<figure>
		<figcaption>{L.sum}</figcaption>
		<Heatmap
			grid={out}
			kind="pos"
			max={mapMax}
			label={L.sumLabel}
			{numbers}
			format={num1}
			cellLabel={nameCell(L.cell)}
			interactive
			active={activeOf('sum')}
			onhover={setHover('sum')}
		/>
	</figure>
	<figure>
		<figcaption>{L.target}</figcaption>
		<Heatmap
			grid={target}
			kind="pos"
			max={mapMax}
			label={L.targetLabel}
			{numbers}
			format={num1}
			cellLabel={nameCell(L.cell)}
		/>
	</figure>
</div>
<p class="note">{L.scale}</p>

<div class="calc" aria-live="polite">
	<h3>{L.computeTitle}</h3>
	{#if !hover}
		<p class="note">{L.computeHint}</p>
	{:else}
		{@const { r, c } = hover}
		<p class="note">
			{fill(L.window, { r0: r + 1, r1: r + 3, c0: c + 1, c1: c + 3 })}
		</p>
		{#each [0, 1] as k (k)}
			<p class="tabular result">
				{fill(L.lineK, { k: k + 1, z: num(z[k][r][c], 3), a: num(relus[k][r][c], 3) })}
			</p>
		{/each}
		<p class="tabular result">
			<strong
				>{fill(L.lineSum, {
					a: num(relus[0][r][c], 3),
					b: num(relus[1][r][c], 3),
					s: num(out[r][c], 3),
					t: num(target[r][c], 3)
				})}</strong
			>
		</p>
	{/if}
</div>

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
	<p class="note">{fill(L.oneKernel, { v: mseFmt(oneMse) })}</p>
	{#if identical}<p class="note">{L.same}</p>{/if}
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
	<p class="note tabular">{L.optimizer}. {fill(L.stepNote, { i: stepNow, n: steps })}</p>

	<div class="losschart">
		<h3>{L.lossTitle}</h3>
		<Chart label={L.lossChart} height={190} margin={{ top: 8, right: 12, bottom: 34, left: 60 }}>
			{#snippet children({ innerWidth, innerHeight })}
				{@const sx = scaleLinear().domain([0, steps]).range([0, innerWidth])}
				{@const sy = scaleLog().domain([loss.lo, loss.hi]).range([innerHeight, 0])}
				<AxisY scale={sy} {innerWidth} tickValues={loss.ticks} format={tenPow} />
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
{/if}

<style>
	h3 {
		margin: 0;
		font-size: 0.95rem;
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
	.note {
		font-size: 0.85rem;
		color: var(--ink-2);
		margin: 0;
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
		min-height: 7.5rem;
		align-content: start;
	}
	.result {
		margin: 0;
		font-size: 0.9rem;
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
	.now {
		fill: var(--series-2);
		stroke: var(--surface);
		stroke-width: 1.5;
	}
</style>

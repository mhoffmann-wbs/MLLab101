<script lang="ts">
	import { scaleLinear, scaleLog } from 'd3';
	import { untrack } from 'svelte';
	import { currentLang, fmt, t } from '#lib/i18n/index.ts';
	import { optimizePath, type OptimizerKind } from '#lib/ml/optimizers.ts';
	import { banana, ravine, twoValleys, type Surface } from '#lib/ml/surfaces.ts';
	import Chart from '#lib/viz/Chart.svelte';
	import AxisX from '#lib/viz/AxisX.svelte';
	import AxisY from '#lib/viz/AxisY.svelte';
	import Line from '#lib/viz/Line.svelte';
	import LossSurface from '#lib/viz/LossSurface.svelte';
	import Legend from '#lib/viz/Legend.svelte';
	import Slider from '#lib/ui/Slider.svelte';
	import Button from '#lib/ui/Button.svelte';
	import SegmentedControl from '#lib/ui/SegmentedControl.svelte';
	import Scoreboard from '#lib/ui/Scoreboard.svelte';
	import PlayControls from '#lib/ui/PlayControls.svelte';
	import { Stepper } from '#lib/ui/stepper.svelte.ts';
	import PythonPanel from '#lib/python/PythonPanel.svelte';
	import { python } from './python.ts';

	type SurfaceKey = 'ravine' | 'banana' | 'valleys';
	type Pt = [number, number];
	interface Cfg {
		lr: number;
		mu: number;
	}

	const BUDGET = 15;
	const KINDS: OptimizerKind[] = ['sgd', 'momentum', 'nesterov', 'adam'];
	const SURFACES: Record<SurfaceKey, Surface> = { ravine, banana, valleys: twoValleys };
	/** Longest step you can take in the fog, in plot units. */
	const MAX_STEP: Record<SurfaceKey, number> = { ravine: 1.5, banana: 0.8, valleys: 0.8 };
	const DIVERGED = 1e6;
	const LOSS_FLOOR = 1e-8;
	/** Tuned defaults (checked on each surface), so that every optimiser starts out looking sensible. */
	const DEFAULTS: Record<SurfaceKey, Record<OptimizerKind, Cfg>> = {
		ravine: {
			sgd: { lr: 0.05, mu: 0.9 },
			momentum: { lr: 0.1, mu: 0.5 },
			nesterov: { lr: 0.05, mu: 0.7 },
			adam: { lr: 0.3, mu: 0.9 }
		},
		banana: {
			sgd: { lr: 0.05, mu: 0.9 },
			momentum: { lr: 0.05, mu: 0.7 },
			nesterov: { lr: 0.03, mu: 0.7 },
			adam: { lr: 0.3, mu: 0.9 }
		},
		// Only momentum crosses the ridge with these; the others settle in the shallow valley.
		valleys: {
			sgd: { lr: 0.05, mu: 0.9 },
			momentum: { lr: 0.05, mu: 0.7 },
			nesterov: { lr: 0.03, mu: 0.7 },
			adam: { lr: 0.1, mu: 0.9 }
		}
	};
	const COLORS: Record<OptimizerKind, string> = {
		sgd: 'var(--series-7)',
		momentum: 'var(--series-5)',
		nesterov: 'var(--series-4)',
		adam: 'var(--series-2)'
	};
	const LR_MIN = 0.001;
	const LR_MAX = 1;

	const text = {
		en: {
			surface: 'Surface',
			ravine: 'Ravine',
			banana: 'Banana',
			valleys: 'Two valleys',
			scenario: {
				ravine: 'A long, narrow valley, tilted against the axes.',
				banana: 'A curved valley with a nearly flat floor.',
				valleys:
					'A shallow valley next to a deeper one, with a ridge between them. You start on the shallow side.'
			},
			legLocal: 'shallow valley (local minimum)',
			sgd: 'Gradient descent',
			momentum: 'Momentum',
			nesterov: 'Nesterov',
			adam: 'Adam',
			optimiser: 'Optimiser',
			view: 'Show',
			one: 'one optimiser',
			all: 'all four',
			lr: 'Learning rate η',
			mu: 'Momentum μ',
			steps: 'Steps',
			stepLen: 'Step length',
			map: 'Map of a loss surface with two parameters. Darker bands mean a lower loss. In the fog the bands are hidden. Your path is green, the optimisers’ paths are orange or coloured, and the star marks the minimum.',
			mapFog:
				'Map of a loss surface in the fog: the contour lines are hidden. You see your visited points and the arrow that points downhill at your position.',
			hintFog:
				'Click on the map to walk towards that point (at most {max} units per step), or step along the arrow with the button below. You have {n} steps; the lowest loss you reach counts.',
			hintDone:
				'Your walk is over. The contour lines are revealed; walk again or let the algorithm try.',
			hintAlgo: 'Contours are visible. Your own path, if you took one, is dashed.',
			legYours: 'your path',
			legMin: 'minimum',
			arrow: 'Downhill',
			stepsLeft: '{n} of {total} steps left',
			alongArrow: 'Step along the arrow',
			undo: 'Undo step',
			reveal: 'Reveal the map',
			again: 'Walk again',
			visited: 'Loss at the points you visited',
			start: 'start',
			position:
				'You are at ({x}, {y}), the loss here is {l}. The slope is ({gx}, {gy}), so the downhill direction is the arrow.',
			best: 'best',
			lossChart:
				'Line chart on a logarithmic axis: the loss after each step of the shown optimisers.',
			lossTitle: 'Loss per step (log scale)',
			stepAxis: 'step',
			diverged: 'Diverged: {names} left the map and the loss blew up. Lower the learning rate.',
			metric: 'Best loss within {n} steps',
			yoursLabel: 'You',
			algoLabel: 'Algorithm',
			readout: 'After {k} steps: ({x}, {y}), loss {l}'
		},
		de: {
			surface: 'Fläche',
			ravine: 'Tal',
			banana: 'Banane',
			valleys: 'Zwei Täler',
			scenario: {
				ravine: 'Ein langes, schmales Tal, schräg zu den Achsen.',
				banana: 'Ein gebogenes Tal mit fast flachem Boden.',
				valleys:
					'Ein flaches Tal neben einem tieferen, dazwischen ein Grat. Du startest auf der flachen Seite.'
			},
			legLocal: 'flaches Tal (lokales Minimum)',
			sgd: 'Gradientenabstieg',
			momentum: 'Momentum',
			nesterov: 'Nesterov',
			adam: 'Adam',
			optimiser: 'Optimierer',
			view: 'Anzeigen',
			one: 'ein Optimierer',
			all: 'alle vier',
			lr: 'Lernrate η',
			mu: 'Momentum μ',
			steps: 'Schritte',
			stepLen: 'Schrittlänge',
			map: 'Karte einer Verlustfläche mit zwei Parametern. Dunklere Bänder heißen geringerer Verlust. Im Nebel sind die Bänder verborgen. Dein Pfad ist grün, die Pfade der Optimierer sind orange oder farbig, der Stern markiert das Minimum.',
			mapFog:
				'Karte einer Verlustfläche im Nebel: Die Höhenlinien sind verborgen. Du siehst deine besuchten Punkte und den Pfeil, der an deiner Position bergab zeigt.',
			hintFog:
				'Klick auf die Karte, um in Richtung dieses Punkts zu gehen (höchstens {max} Einheiten pro Schritt), oder geh mit dem Knopf unten einen Schritt entlang des Pfeils. Du hast {n} Schritte; zählt der niedrigste Verlust, den du erreichst.',
			hintDone:
				'Dein Weg ist zu Ende. Die Höhenlinien sind aufgedeckt; geh noch einmal oder lass den Algorithmus ran.',
			hintAlgo:
				'Die Höhenlinien sind sichtbar. Dein eigener Pfad, falls du einen gegangen bist, ist gestrichelt.',
			legYours: 'dein Pfad',
			legMin: 'Minimum',
			arrow: 'Bergab',
			stepsLeft: 'noch {n} von {total} Schritten',
			alongArrow: 'Schritt entlang des Pfeils',
			undo: 'Schritt zurück',
			reveal: 'Karte aufdecken',
			again: 'Noch einmal gehen',
			visited: 'Verlust an den Punkten, die du besucht hast',
			start: 'Start',
			position:
				'Du stehst bei ({x}, {y}), der Verlust beträgt hier {l}. Das Gefälle ist ({gx}, {gy}), die Bergab-Richtung ist der Pfeil.',
			best: 'bester',
			lossChart:
				'Liniendiagramm mit logarithmischer Achse: der Verlust nach jedem Schritt der gezeigten Optimierer.',
			lossTitle: 'Verlust pro Schritt (logarithmisch)',
			stepAxis: 'Schritt',
			diverged:
				'Divergiert: {names} haben die Karte verlassen, der Verlust ist explodiert. Senke die Lernrate.',
			metric: 'Bester Verlust in {n} Schritten',
			yoursLabel: 'Du',
			algoLabel: 'Algorithmus',
			readout: 'Nach {k} Schritten: ({x}, {y}), Verlust {l}'
		}
	};

	const lang = $derived(currentLang());
	const L = $derived(text[lang]);
	const fill = (s: string, vars: Record<string, string | number>) =>
		s.replace(/\{(\w+)\}/g, (_, k) => String(vars[k]));

	let surfaceKey = $state<SurfaceKey>('ravine');
	let mode = $state<'manual' | 'model'>('manual');
	const S = $derived(SURFACES[surfaceKey]);
	const maxStep = $derived(MAX_STEP[surfaceKey]);

	// You
	let yours = $state<Pt[]>([ravine.start]);
	let revealed = $state(false);
	let stepLen = $state(0.75);
	const used = $derived(yours.length - 1);
	const walking = $derived(!revealed && used < BUDGET);
	const here = $derived(yours[yours.length - 1]);
	const yourLosses = $derived(yours.map((p) => S.f(p)));
	const yourBest = $derived(Math.min(...yourLosses));
	const gradHere = $derived(S.grad(here));

	// Algorithm
	let kind = $state<OptimizerKind>('sgd');
	let view = $state<'one' | 'all'>('one');
	let steps = $state(BUDGET);
	let cfgs = $state<Record<OptimizerKind, Cfg>>(structuredClone(DEFAULTS.ravine));
	const stepper = new Stepper({ interval: 120 });

	interface Run {
		kind: OptimizerKind;
		/** Points up to and including the first one where the loss blew up. */
		pts: Pt[];
		losses: number[];
		divergedAt: number | null;
	}

	function run(k: OptimizerKind): Run {
		const c = cfgs[k];
		const raw = optimizePath(
			{ kind: k, learningRate: c.lr, momentum: c.mu },
			S.grad,
			S.start,
			steps
		);
		const pts: Pt[] = [];
		const losses: number[] = [];
		let divergedAt: number | null = null;
		for (let i = 0; i < raw.length; i++) {
			const l = S.f(raw[i]);
			const clamp = (v: number) => Math.max(-1e4, Math.min(1e4, Number.isFinite(v) ? v : 1e4));
			pts.push([clamp(raw[i][0]), clamp(raw[i][1])]);
			losses.push(l);
			if (!(l < DIVERGED)) {
				divergedAt = i;
				break;
			}
		}
		return { kind: k, pts, losses, divergedAt };
	}

	const shownKinds = $derived<OptimizerKind[]>(view === 'all' ? KINDS : [kind]);
	const runs = $derived(
		Object.fromEntries(KINDS.map((k) => [k, run(k)])) as Record<OptimizerKind, Run>
	);
	const shownRuns = $derived(shownKinds.map((k) => runs[k]));
	const idx = $derived(stepper.length ? stepper.index : steps);
	const chosen = $derived(runs[kind]);

	const bestWithin = (losses: number[], n: number) => {
		const v = losses.slice(0, n + 1).filter((l) => !Number.isNaN(l));
		return v.length ? Math.min(...v) : Infinity;
	};
	const algoBest = $derived(bestWithin(chosen.losses, BUDGET));
	const divergedNames = $derived(
		shownRuns
			.filter((r) => r.divergedAt !== null && idx >= r.divergedAt)
			.map((r) => L[r.kind])
			.join(', ')
	);

	$effect(() => () => stepper.pause());

	// A new surface starts everything afresh.
	$effect(() => {
		const key = surfaceKey;
		untrack(() => {
			cfgs = structuredClone(DEFAULTS[key]);
			stepLen = MAX_STEP[key] / 2;
			resetWalk(key);
		});
	});

	// Any change to the optimiser settings shows the finished run, ready to be replayed.
	$effect(() => {
		const n = steps;
		void runs;
		untrack(() => {
			stepper.load(n + 1, { play: false });
			stepper.seek(n);
		});
	});

	function resetWalk(key: SurfaceKey = surfaceKey) {
		yours = [SURFACES[key].start];
		revealed = false;
	}

	function resetAll() {
		cfgs = structuredClone(DEFAULTS[surfaceKey]);
		steps = BUDGET;
		view = 'one';
		stepLen = maxStep / 2;
		resetWalk();
	}

	function walkTo(target: Pt) {
		if (!walking) return;
		const dx = target[0] - here[0];
		const dy = target[1] - here[1];
		const d = Math.hypot(dx, dy);
		if (d < 1e-9) return;
		const len = Math.min(d, maxStep);
		push([here[0] + (dx / d) * len, here[1] + (dy / d) * len]);
	}

	function alongArrow() {
		if (!walking) return;
		const [gx, gy] = gradHere;
		const g = Math.hypot(gx, gy);
		if (g < 1e-12) return;
		push([here[0] - (gx / g) * stepLen, here[1] - (gy / g) * stepLen]);
	}

	function push(p: Pt) {
		const [[x0, x1], [y0, y1]] = S.bounds;
		const q: Pt = [Math.min(x1, Math.max(x0, p[0])), Math.min(y1, Math.max(y0, p[1]))];
		yours = [...yours, q];
		if (yours.length - 1 >= BUDGET) revealed = true;
	}

	function undo() {
		if (used > 0 && !revealed) yours = yours.slice(0, -1);
	}

	const clamp01 = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v));
	function setLr(e: number) {
		cfgs[kind].lr = Number(clamp01(Math.exp(e), LR_MIN, LR_MAX).toPrecision(2));
	}

	let boxWidth = $state(0);
	const aspect = $derived((S.bounds[1][1] - S.bounds[1][0]) / (S.bounds[0][1] - S.bounds[0][0]));
	const mapHeight = $derived(Math.round(Math.min(Math.max(boxWidth * aspect, 260), 460)));
	let area = $state<SVGRectElement>();
	const uid = $props.id();

	const fog = $derived(mode === 'manual' && !revealed);

	const modeOptions = $derived([
		{ value: 'manual' as const, label: t(lang, 'fit.manual') },
		{ value: 'model' as const, label: t(lang, 'fit.model') }
	]);
	const surfaceOptions = $derived([
		{ value: 'ravine' as const, label: L.ravine },
		{ value: 'banana' as const, label: L.banana },
		{ value: 'valleys' as const, label: L.valleys }
	]);
	const kindOptions = $derived(KINDS.map((k) => ({ value: k, label: L[k] })));
	const viewOptions = $derived([
		{ value: 'one' as const, label: L.one },
		{ value: 'all' as const, label: L.all }
	]);
	const legendItems = $derived([
		...(mode === 'model'
			? shownRuns.map((r) => ({
					label: L[r.kind],
					color: view === 'all' ? COLORS[r.kind] : 'var(--series-2)'
				}))
			: []),
		...(yours.length > 1
			? [{ label: L.legYours, color: 'var(--series-3)', dashed: mode === 'model' }]
			: []),
		...(!fog ? [{ label: L.legMin, color: 'var(--ink)', kind: 'dot' as const }] : []),
		...(!fog && surfaceKey === 'valleys'
			? [{ label: L.legLocal, color: 'var(--ink)', kind: 'ring' as const }]
			: [])
	]);

	/** Compact number: plain for moderate values, exponent form for very large or small ones. */
	function fmtLoss(v: number): string {
		if (!Number.isFinite(v)) return '∞';
		if (v === 0) return '0';
		const a = Math.abs(v);
		if (a >= 1e4 || a < 1e-2) {
			const [m, e] = v.toExponential(1).split('e');
			const sup = String(Number(e))
				.replace('-', '⁻')
				.replace(/\d/g, (d) => '⁰¹²³⁴⁵⁶⁷⁸⁹'[Number(d)]);
			return `${fmt(lang, Number(m), 1)}×10${sup}`;
		}
		return fmt(lang, v, a < 1 ? 3 : 2);
	}
	const fmtPt = (v: number) => fmt(lang, v, 2);
	/** Axis tick: whole numbers plain, halves with one decimal. */
	const tick = (v: number) => fmt(lang, v, Number.isInteger(v) ? 0 : 1);

	const algoIdx = $derived(Math.min(idx, chosen.pts.length - 1));
	const algoPt = $derived(chosen.pts[algoIdx]);
	const algoLoss = $derived(chosen.losses[algoIdx]);

	function pathD(pts: Pt[], x: (v: number) => number, y: (v: number) => number) {
		return pts.length > 1
			? 'M' + pts.map((p) => `${x(p[0]).toFixed(1)},${y(p[1]).toFixed(1)}`).join('L')
			: '';
	}
</script>

<div class="panel sim">
	<div class="controls">
		<div class="field">
			<span class="label">{t(lang, 'fit.mode')}</span>
			<SegmentedControl label={t(lang, 'fit.mode')} options={modeOptions} bind:value={mode} />
		</div>
		<div class="field">
			<span class="label">{L.surface}</span>
			<SegmentedControl label={L.surface} options={surfaceOptions} bind:value={surfaceKey} />
		</div>
		<p class="note scenario">{L.scenario[surfaceKey]}</p>
	</div>

	{#if mode === 'manual'}
		<div class="controls">
			<Slider
				label={L.stepLen}
				bind:value={stepLen}
				min={0.05}
				max={maxStep}
				step={0.05}
				format={(v) => fmt(lang, v, 2)}
			/>
			<div class="buttons">
				<Button variant="primary" onclick={alongArrow} disabled={!walking}>{L.alongArrow}</Button>
				<Button onclick={undo} disabled={used === 0 || revealed}>{L.undo}</Button>
				<Button onclick={() => (revealed = true)} disabled={revealed}>{L.reveal}</Button>
				<Button onclick={() => resetWalk()}
					>{revealed || used > 0 ? L.again : t(lang, 'controls.reset')}</Button
				>
			</div>
		</div>
	{:else}
		<div class="controls">
			<div class="field">
				<span class="label">{L.optimiser}</span>
				<SegmentedControl label={L.optimiser} options={kindOptions} bind:value={kind} />
			</div>
			<div class="field">
				<span class="label">{L.view}</span>
				<SegmentedControl label={L.view} options={viewOptions} bind:value={view} />
			</div>
		</div>
		<div class="controls">
			<Slider
				label={L.lr}
				bind:value={() => Math.log(cfgs[kind].lr), setLr}
				min={Math.log(LR_MIN)}
				max={Math.log(LR_MAX)}
				step={0.01}
				format={(v) => fmt(lang, Math.exp(v), Math.exp(v) < 0.01 ? 4 : 3)}
			/>
			{#if kind === 'momentum' || kind === 'nesterov'}
				<Slider
					label={L.mu}
					bind:value={cfgs[kind].mu}
					min={0}
					max={0.99}
					step={0.01}
					format={(v) => fmt(lang, v, 2)}
				/>
			{/if}
			<Slider label={L.steps} bind:value={steps} min={1} max={100} />
			<div class="buttons">
				<Button onclick={resetAll}>{t(lang, 'controls.reset')}</Button>
			</div>
		</div>
		<PlayControls {stepper} />
	{/if}

	<div class="main">
		<div class="plot" bind:clientWidth={boxWidth}>
			<Chart
				label={fog ? L.mapFog : L.map}
				height={mapHeight}
				margin={{ top: 12, right: 12, bottom: 40, left: 44 }}
			>
				{#snippet children({ innerWidth, innerHeight })}
					{@const x = scaleLinear().domain(S.bounds[0]).range([0, innerWidth])}
					{@const y = scaleLinear().domain(S.bounds[1]).range([innerHeight, 0])}
					{#if fog}
						<rect width={innerWidth} height={innerHeight} class="fog" />
					{:else}
						<LossSurface
							loss={(a, b) => S.f([a, b])}
							xScale={x}
							yScale={y}
							{innerWidth}
							{innerHeight}
							levels={14}
						/>
					{/if}
					<AxisY scale={y} {innerWidth} grid={fog} ticks={5} format={tick} />
					<AxisX scale={x} {innerHeight} grid={fog} ticks={5} format={tick} />
					<clipPath id="clip-{uid}"><rect width={innerWidth} height={innerHeight} /></clipPath>
					{#if fog}
						<rect
							bind:this={area}
							class="hit"
							width={innerWidth}
							height={innerHeight}
							fill="transparent"
							role="presentation"
							style:cursor={walking ? 'crosshair' : undefined}
							onclick={(e) => {
								if (!area) return;
								const b = area.getBoundingClientRect();
								walkTo([
									x.invert(((e.clientX - b.left) / b.width) * innerWidth),
									y.invert(((e.clientY - b.top) / b.height) * innerHeight)
								]);
							}}
						/>
					{/if}
					<g clip-path="url(#clip-{uid})" pointer-events="none">
						{#if mode === 'model'}
							{#each shownRuns as r (r.kind)}
								{@const shown = r.pts.slice(0, Math.min(idx, r.pts.length - 1) + 1)}
								{@const col = view === 'all' ? COLORS[r.kind] : 'var(--series-2)'}
								<path
									d={pathD(shown, x, y)}
									fill="none"
									stroke={col}
									stroke-width={r.kind === kind ? 2.5 : 1.8}
									stroke-linejoin="round"
								/>
								{#each shown as p, i (i)}
									<circle cx={x(p[0])} cy={y(p[1])} r="2.5" fill={col} />
								{/each}
							{/each}
						{/if}
						{#if yours.length > 1}
							<path
								d={pathD(yours, x, y)}
								fill="none"
								stroke="var(--series-3)"
								stroke-width="2"
								stroke-dasharray={mode === 'model' ? '5 4' : undefined}
							/>
						{/if}
					</g>
					{#if !fog}
						<circle class="min" cx={x(S.min[0])} cy={y(S.min[1])} r="6" pointer-events="none" />
						{#if surfaceKey === 'valleys'}
							<circle
								class="localmin"
								cx={x(twoValleys.localMin[0])}
								cy={y(twoValleys.localMin[1])}
								r="6"
								pointer-events="none"
							/>
						{/if}
					{/if}
					{#if mode === 'manual'}
						{#each yours as p, i (i)}
							<circle class="you" cx={x(p[0])} cy={y(p[1])} r={i === used ? 6 : 4} />
							{#if i > 0}
								<text class="num" x={x(p[0]) + 8} y={y(p[1]) - 7}>{i}</text>
							{/if}
						{/each}
						{#if walking}
							{@const g = Math.hypot(gradHere[0], gradHere[1])}
							{#if g > 1e-12}
								{@const len = Math.min(80, Math.max(26, g * 4))}
								{@const ux = -gradHere[0] / g}
								{@const uy = gradHere[1] / g}
								{@const x0 = x(here[0])}
								{@const y0 = y(here[1])}
								{@const x1 = x0 + ux * len}
								{@const y1 = y0 + uy * len}
								<g class="arrow" pointer-events="none">
									<line {x1} {y1} x2={x0 + ux * 8} y2={y0 + uy * 8} />
									<path
										d="M{x1},{y1}L{x1 - ux * 9 - uy * 5},{y1 - uy * 9 + ux * 5}M{x1},{y1}L{x1 -
											ux * 9 +
											uy * 5},{y1 - uy * 9 - ux * 5}"
									/>
								</g>
							{/if}
						{/if}
					{/if}
				{/snippet}
			</Chart>
			<p class="hint">
				{#if mode === 'manual'}
					{walking ? fill(L.hintFog, { max: fmt(lang, maxStep, 1), n: BUDGET }) : L.hintDone}
				{:else}
					{L.hintAlgo}
				{/if}
			</p>
			<Legend items={legendItems} />
		</div>

		<div class="plot side">
			{#if mode === 'manual'}
				<p class="steps-left">
					<strong>{fill(L.stepsLeft, { n: BUDGET - used, total: BUDGET })}</strong>
				</p>
				<p class="note tabular">
					{fill(L.position, {
						x: fmtPt(here[0]),
						y: fmtPt(here[1]),
						l: fmtLoss(S.f(here)),
						gx: fmt(lang, gradHere[0], 1),
						gy: fmt(lang, gradHere[1], 1)
					})}
				</p>
				<h3 class="small">{L.visited}</h3>
				<ol class="visited tabular">
					{#each yourLosses as l, i (i)}
						<li class:best={l === yourBest}>
							<span class="k">{i === 0 ? L.start : i}</span>
							<span>{fmtLoss(l)}</span>
						</li>
					{/each}
				</ol>
			{:else}
				<Chart label={L.lossChart} height={200} margin={{ top: 8, right: 8, bottom: 30, left: 52 }}>
					{#snippet children({ innerWidth, innerHeight })}
						{@const all = shownRuns.flatMap((r) => r.losses.filter(Number.isFinite))}
						{@const top = Math.min(DIVERGED, Math.max(10, ...all))}
						{@const sx = scaleLinear().domain([0, steps]).range([0, innerWidth])}
						{@const sy = scaleLog().domain([LOSS_FLOOR, top]).range([innerHeight, 0]).clamp(true)}
						{@const decades = Array.from(
							{ length: Math.floor(Math.log10(top)) + 9 },
							(_, i) => 10 ** (i - 8)
						).filter((v) => v <= top && v >= LOSS_FLOOR && Math.round(Math.log10(v)) % 2 === 0)}
						<AxisY
							scale={sy}
							{innerWidth}
							tickValues={decades}
							format={(v) => `1e${Math.round(Math.log10(v))}`.replace('e-', 'e−')}
						/>
						<AxisX scale={sx} {innerHeight} ticks={5} label={L.stepAxis} />
						{#each shownRuns as r (r.kind)}
							<Line
								points={r.losses
									.slice(0, Math.min(idx, r.losses.length - 1) + 1)
									.map((v, i) => ({ x: i, y: Math.max(LOSS_FLOOR, Math.min(v, DIVERGED)) }))}
								xScale={sx}
								yScale={sy}
								color={view === 'all' ? COLORS[r.kind] : 'var(--series-2)'}
								width={r.kind === kind ? 2.5 : 1.8}
							/>
						{/each}
					{/snippet}
				</Chart>
				<p class="note">{L.lossTitle}</p>
				<p class="note tabular">
					{fill(L.readout, {
						k: algoIdx,
						x: fmtPt(algoPt[0]),
						y: fmtPt(algoPt[1]),
						l: fmtLoss(algoLoss)
					})}
				</p>
				{#if divergedNames}
					<p class="warn" role="status">{fill(L.diverged, { names: divergedNames })}</p>
				{/if}
			{/if}
		</div>
	</div>

	<div class="readout">
		<Scoreboard
			metric={fill(L.metric, { n: BUDGET })}
			yoursLabel={L.yoursLabel}
			bestLabel={`${L.algoLabel} (${L[kind]})`}
			yours={yourBest}
			best={algoBest}
			format={fmtLoss}
			showGap={false}
			matchedText=""
		/>
	</div>
</div>

<PythonPanel
	code={python({
		surface: surfaceKey,
		kind,
		learningRate: cfgs[kind].lr,
		momentum: cfgs[kind].mu,
		steps,
		start: S.start
	})}
/>

<style>
	.sim {
		margin: 1.5rem 0;
		display: grid;
		gap: 1rem;
	}
	.controls {
		display: grid;
		grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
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
	.steps-left {
		margin: 0;
	}
	.small {
		font-size: 0.9rem;
		margin: 0.75rem 0 0.35rem;
	}
	.fog {
		fill: var(--surface-2);
	}
	.min {
		fill: var(--ink);
		stroke: var(--surface);
		stroke-width: 2;
	}
	.localmin {
		fill: none;
		stroke: var(--ink);
		stroke-width: 2;
	}
	.scenario {
		flex: 1 1 260px;
		max-width: 60ch;
		align-self: end;
	}
	.you {
		fill: var(--series-3);
		stroke: var(--surface);
		stroke-width: 2;
	}
	.num {
		fill: var(--ink-2);
		font-size: 11px;
		font-weight: 600;
	}
	.arrow line,
	.arrow path {
		stroke: var(--series-3);
		stroke-width: 3;
		fill: none;
		stroke-linecap: round;
	}
	.visited {
		list-style: none;
		margin: 0;
		padding: 0;
		display: flex;
		flex-wrap: wrap;
		gap: 0.3rem;
		font-size: 0.85rem;
	}
	.visited li {
		display: flex;
		gap: 0.4rem;
		background: var(--surface-2);
		border-radius: 6px;
		padding: 0.15rem 0.5rem;
	}
	.visited .k {
		color: var(--ink-2);
	}
	.visited .best {
		font-weight: 700;
		outline: 2px solid var(--series-3);
	}
	.warn {
		font-size: 0.9rem;
		color: var(--ink);
		border-left: 4px solid var(--critical);
		padding: 0.25rem 0.75rem;
		margin: 0.5rem 0 0;
		background: var(--surface-2);
	}
	.readout {
		background: var(--surface-2);
		border-radius: 8px;
		padding: 0.8rem 1rem;
	}
	@media (max-width: 720px) {
		.main {
			grid-template-columns: minmax(0, 1fr);
		}
	}
</style>

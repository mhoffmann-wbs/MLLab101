<!--
	Gap statistic: K-Means on the data and on 20 uniform reference sets in the same box, for
	k = 1…6. You: drag points and pick k; both maps show K-Means at that k. Algorithm: the rule
	"smallest k with Gap(k) ≥ Gap(k + 1) − s_{k+1}" is checked step by step.
-->
<script lang="ts">
	import { scaleLinear } from 'd3';
	import { currentLang, fmt, t } from '#lib/i18n/index.ts';
	import { oneCloud, scoreLayouts, STOP_BOUNDS, type ScoreLayoutId } from '#lib/data/clusters.ts';
	import { fitKMeans } from '#lib/ml/kmeans.ts';
	import { gapStatistic, uniformReferences } from '#lib/ml/clusterScores.ts';
	import Chart from '#lib/viz/Chart.svelte';
	import AxisX from '#lib/viz/AxisX.svelte';
	import AxisY from '#lib/viz/AxisY.svelte';
	import Line from '#lib/viz/Line.svelte';
	import Legend from '#lib/viz/Legend.svelte';
	import DraggablePoints, { type Point } from '#lib/viz/DraggablePoints.svelte';
	import Slider from '#lib/ui/Slider.svelte';
	import Button from '#lib/ui/Button.svelte';
	import SegmentedControl from '#lib/ui/SegmentedControl.svelte';
	import PlayControls from '#lib/ui/PlayControls.svelte';
	import { Stepper } from '#lib/ui/stepper.svelte.ts';
	import PythonPanel from '#lib/python/PythonPanel.svelte';
	import { pythonGap } from './python.ts';

	const K_MAX = 6;
	const B = 20;
	const [XB, YB] = STOP_BOUNDS;
	const color = (c: number) => `var(--series-${(c % 6) + 1})`;

	type Example = 'cloud' | ScoreLayoutId;
	const layouts: Record<Example, { x: number; y: number }[]> = {
		cloud: oneCloud.points,
		...Object.fromEntries(Object.entries(scoreLayouts).map(([id, l]) => [id, l.points]))
	} as Record<Example, { x: number; y: number }[]>;

	const text = {
		en: {
			exCloud: 'One cloud',
			exClear: 'Clear groups',
			exClose: 'Close together',
			exOutlier: 'One far point',
			exNested: 'Groups of groups',
			exMoons: 'Two moons',
			scCloud: '36 points from one round cloud, without any groups. Can a score say "one cluster"?',
			scClear:
				'Three round groups, far apart. Watch which k the rule picks, and where the gap is largest.',
			scClose: 'Two groups that touch. Drag them apart or into each other.',
			scOutlier: 'Two groups and one far point in the north-east.',
			scNested: 'Four groups in two pairs: structure at two scales.',
			scMoons: 'Two interleaving moons.',
			k: 'Clusters (k)',
			chartData:
				'Map of the data, coloured by the K-Means clusters for the chosen k; the dashed box is the box the reference points are drawn in.',
			chartRef:
				'Map of one reference set: as many points as the data, uniform in the same box, coloured by their K-Means clusters for the chosen k.',
			point: 'Point {n} at {x} east, {y} north',
			dataTitle: 'Your data',
			refTitle: 'Reference set {b} of {B}',
			nextRef: 'Next reference set',
			wLine: 'W = {w} km², log W = {lw}',
			xAxis: 'km east',
			yAxis: 'km north',
			hintYou: 'Drag points; the gap is recomputed after every move.',
			logTitle: 'log W for k = 1…6',
			logChart:
				'Line chart of log W against k: the data, the mean of the reference sets (dashed) and each reference set (faint). The gap is the vertical distance between the data and the dashed line.',
			legData: 'data',
			legRefMean: 'mean of {B} reference sets',
			legRefOne: 'single reference sets',
			legGap: 'gap at k',
			gapTitle: 'Gap(k) with ± s_k',
			gapChart:
				'Chart of the gap against k with error bars of plus and minus s_k; the k the rule picks is filled, the current k ringed.',
			gapLine: 'At k = {k}: gap = {ref} − {lw} = {g} (s = {s})',
			ruleTitle: 'The rule',
			rule: 'Take the smallest k with Gap(k) ≥ Gap(k + 1) − s(k + 1): the next k does not clearly do better.',
			test: 'k = {k}: {g} ≥ {g1} − {s1} = {th}?',
			yes: 'yes, stop: k = {k}',
			no: 'no, go on',
			none: 'No k up to {k1} passes: the rule takes k = {k}.',
			picks: 'The gap statistic picks k = {k}.',
			largest: 'The largest gap is at k = {k}.',
			kAxis: 'k',
			computing: 'K-Means with k = {k} on the data and on all {B} reference sets.'
		},
		de: {
			exCloud: 'Eine Wolke',
			exClear: 'Klare Gruppen',
			exClose: 'Dicht beieinander',
			exOutlier: 'Ein ferner Punkt',
			exNested: 'Gruppen aus Gruppen',
			exMoons: 'Zwei Monde',
			scCloud:
				'36 Punkte aus einer runden Wolke, ganz ohne Gruppen. Kann ein Maß „ein Cluster“ sagen?',
			scClear:
				'Drei runde Gruppen, weit voneinander entfernt. Achte darauf, welches k die Regel wählt und wo die Lücke am größten ist.',
			scClose: 'Zwei Gruppen, die sich berühren. Zieh sie auseinander oder ineinander.',
			scOutlier: 'Zwei Gruppen und ein ferner Punkt im Nordosten.',
			scNested: 'Vier Gruppen in zwei Paaren: Struktur auf zwei Ebenen.',
			scMoons: 'Zwei ineinandergreifende Monde.',
			k: 'Cluster (k)',
			chartData:
				'Karte der Daten, eingefärbt nach den K-Means-Clustern für das gewählte k; das gestrichelte Rechteck ist der Kasten, in dem die Referenzpunkte gezogen werden.',
			chartRef:
				'Karte eines Referenzdatensatzes: so viele Punkte wie die Daten, gleichverteilt im selben Kasten, eingefärbt nach ihren K-Means-Clustern für das gewählte k.',
			point: 'Punkt {n} bei {x} Ost, {y} Nord',
			dataTitle: 'Deine Daten',
			refTitle: 'Referenzdatensatz {b} von {B}',
			nextRef: 'Nächster Referenzdatensatz',
			wLine: 'W = {w} km², log W = {lw}',
			xAxis: 'km nach Osten',
			yAxis: 'km nach Norden',
			hintYou: 'Zieh Punkte; die Lücke wird nach jeder Bewegung neu berechnet.',
			logTitle: 'log W für k = 1…6',
			logChart:
				'Liniendiagramm von log W über k: die Daten, das Mittel der Referenzdatensätze (gestrichelt) und jeder Referenzdatensatz (blass). Die Lücke ist der senkrechte Abstand zwischen den Daten und der gestrichelten Linie.',
			legData: 'Daten',
			legRefMean: 'Mittel von {B} Referenzdatensätzen',
			legRefOne: 'einzelne Referenzdatensätze',
			legGap: 'Lücke bei k',
			gapTitle: 'Gap(k) mit ± s_k',
			gapChart:
				'Diagramm der Lücke über k mit Fehlerbalken von plus und minus s_k; das k, das die Regel wählt, ist gefüllt, das aktuelle k umringt.',
			gapLine: 'Bei k = {k}: Gap = {ref} − {lw} = {g} (s = {s})',
			ruleTitle: 'Die Regel',
			rule: 'Nimm das kleinste k mit Gap(k) ≥ Gap(k + 1) − s(k + 1): Das nächste k ist nicht deutlich besser.',
			test: 'k = {k}: {g} ≥ {g1} − {s1} = {th}?',
			yes: 'ja, Stopp: k = {k}',
			no: 'nein, weiter',
			none: 'Kein k bis {k1} besteht: Die Regel nimmt k = {k}.',
			picks: 'Die Gap-Statistik wählt k = {k}.',
			largest: 'Die größte Lücke liegt bei k = {k}.',
			kAxis: 'k',
			computing: 'K-Means mit k = {k} auf den Daten und auf allen {B} Referenzdatensätzen.'
		}
	};
	const lang = $derived(currentLang());
	const L = $derived(text[lang]);
	const fill = (s: string, vars: Record<string, string | number>) =>
		s.replace(/\{(\w+)\}/g, (_, key) => String(vars[key]));

	let example = $state<Example>('cloud');
	let points = $state<Point[]>(oneCloud.points.map((p) => ({ ...p })));
	let mode = $state<'manual' | 'model'>('manual');
	let k = $state(1);
	let refIndex = $state(0);
	const stepper = new Stepper({ interval: 900 });
	$effect(() => () => stepper.pause());

	function setExample(next: Example) {
		if (next === example) return;
		example = next;
		points = layouts[next].map((p) => ({ ...p }));
		if (mode === 'model') stepper.load(steps.length);
	}
	function setMode(next: 'manual' | 'model') {
		mode = next;
		if (next === 'model') stepper.load(steps.length);
		else stepper.pause();
	}

	const X = $derived(points.map((p) => [p.x, p.y]));
	const gap = $derived(gapStatistic(X, { kMax: K_MAX, B, seed: 0, nInit: 50, refNInit: 10 }));
	const refs = $derived(uniformReferences(X, B, 0));
	const box = $derived({
		x0: Math.min(...points.map((p) => p.x)),
		x1: Math.max(...points.map((p) => p.x)),
		y0: Math.min(...points.map((p) => p.y)),
		y1: Math.max(...points.map((p) => p.y))
	});
	const largest = $derived(gap.gap.indexOf(Math.max(...gap.gap)) + 1);

	/** The rule's tests, up to the first that passes. */
	const tests = $derived(gap.tests.slice(0, Math.min(gap.chosen, K_MAX - 1)));
	/** Algorithm path: first the gap for k = 1…6, one k per step, then one step per test. */
	type Step = { kind: 'gap'; k: number } | { kind: 'test'; k: number; threshold: number };
	const steps = $derived<Step[]>([
		...gap.k.map((kk) => ({ kind: 'gap' as const, k: kk })),
		...tests.map((tt) => ({ kind: 'test' as const, k: tt.k, threshold: tt.threshold }))
	]);
	const step = $derived(mode === 'model' ? steps[Math.min(stepper.index, steps.length - 1)] : null);
	const lastStep = $derived(mode === 'model' && stepper.index >= steps.length - 1);
	const shownK = $derived(step ? step.k : k);
	/** How many k the charts show so far. */
	const upTo = $derived(step?.kind === 'gap' ? step.k : K_MAX);
	const testsDone = $derived(
		step?.kind === 'test' ? tests.slice(0, stepper.index - K_MAX + 1) : []
	);
	const cut = <T,>(xs: T[]) => xs.slice(0, upTo);

	const dataLabels = $derived(gap.labels[shownK - 1]);
	const refSet = $derived(refs[refIndex]);
	const refFit = $derived(fitKMeans(refSet, shownK, { seed: 0, nInit: 10 }));

	const modeOptions = $derived([
		{ value: 'manual' as const, label: t(lang, 'fit.manual') },
		{ value: 'model' as const, label: t(lang, 'fit.model') }
	]);
	const exampleOptions = $derived([
		{ value: 'cloud' as const, label: L.exCloud },
		{ value: 'clear' as const, label: L.exClear },
		{ value: 'close' as const, label: L.exClose },
		{ value: 'outlier' as const, label: L.exOutlier },
		{ value: 'nested' as const, label: L.exNested },
		{ value: 'moons' as const, label: L.exMoons }
	]);
	const scenario = $derived(
		{
			cloud: L.scCloud,
			clear: L.scClear,
			close: L.scClose,
			outlier: L.scOutlier,
			nested: L.scNested,
			moons: L.scMoons
		}[example]
	);

	/** Two decimals; values that round to zero print as 0, not −0. */
	const f2 = (v: number) => fmt(lang, Math.abs(v) < 0.005 ? 0 : v, 2);
	const fmtNum = (v: number) => v.toLocaleString(lang);
	let boxWidth = $state(0);
	const mapHeight = $derived(Math.round(Math.min(Math.max(boxWidth * 0.95, 220), 340)));
	const kTicks = Array.from({ length: K_MAX }, (_, i) => i + 1);
</script>

{#snippet map(pts: { x: number; y: number }[], labels: number[], label: string, draggable: boolean)}
	<Chart {label} height={mapHeight} margin={{ top: 8, right: 8, bottom: 40, left: 44 }}>
		{#snippet children({ innerWidth, innerHeight })}
			{@const side = Math.min(innerWidth, innerHeight)}
			{@const x = scaleLinear().domain(XB).range([0, side])}
			{@const y = scaleLinear().domain(YB).range([side, 0])}
			<AxisY scale={y} innerWidth={side} label={L.yAxis} grid ticks={5} format={fmtNum} />
			<AxisX scale={x} innerHeight={side} label={L.xAxis} ticks={5} format={fmtNum} />
			<rect
				class="box"
				x={x(box.x0)}
				y={y(box.y1)}
				width={x(box.x1) - x(box.x0)}
				height={y(box.y0) - y(box.y1)}
			/>
			{#each pts as p, i (i)}
				<circle class="pt" cx={x(p.x)} cy={y(p.y)} r="5" style="--c: {color(labels[i])}" />
			{/each}
			{#if draggable}
				<DraggablePoints
					bind:points
					xScale={x}
					yScale={y}
					innerWidth={side}
					innerHeight={side}
					stepX={0.05}
					stepY={0.05}
					radius={7}
					color="transparent"
					describe={(p) =>
						fill(L.point, {
							n: points.indexOf(p) + 1,
							x: fmt(lang, p.x, 2),
							y: fmt(lang, p.y, 2)
						})}
				/>
			{/if}
		{/snippet}
	</Chart>
{/snippet}

<div class="panel sim">
	<div class="top">
		<div class="field">
			<span class="label">{t(lang, 'fit.example')}</span>
			<SegmentedControl
				label={t(lang, 'fit.example')}
				options={exampleOptions}
				bind:value={() => example, setExample}
			/>
		</div>
		<p class="note scenario">{scenario}</p>
	</div>
	<div class="controls">
		<div class="field">
			<span class="label">{t(lang, 'fit.mode')}</span>
			<SegmentedControl
				label={t(lang, 'fit.mode')}
				options={modeOptions}
				bind:value={() => mode, setMode}
			/>
		</div>
		{#if mode === 'manual'}
			<Slider label={L.k} bind:value={k} min={1} max={K_MAX} step={1} format={(v) => String(v)} />
		{:else}
			<PlayControls {stepper} />
		{/if}
	</div>

	<div class="maps">
		<figure bind:clientWidth={boxWidth}>
			<figcaption>{L.dataTitle} · k = {shownK}</figcaption>
			{@render map(points, dataLabels, L.chartData, mode === 'manual')}
			<p class="note">
				{fill(L.wLine, {
					w: fmt(lang, Math.exp(gap.logW[shownK - 1]), 1),
					lw: f2(gap.logW[shownK - 1])
				})}
			</p>
		</figure>
		<figure>
			<figcaption>{fill(L.refTitle, { b: refIndex + 1, B })} · k = {shownK}</figcaption>
			{@render map(
				refSet.map(([x, y]) => ({ x, y })),
				refFit.labels,
				L.chartRef,
				false
			)}
			<div class="refnote">
				<p class="note">
					{fill(L.wLine, {
						w: fmt(lang, refFit.inertia, 1),
						lw: f2(gap.refLogW[refIndex][shownK - 1])
					})}
				</p>
				<Button onclick={() => (refIndex = (refIndex + 1) % B)}>{L.nextRef}</Button>
			</div>
		</figure>
	</div>
	{#if mode === 'manual'}<p class="note">{L.hintYou}</p>{/if}

	<div class="charts">
		<figure>
			<figcaption>{L.logTitle}</figcaption>
			<Chart label={L.logChart} height={220} margin={{ top: 10, right: 12, bottom: 42, left: 44 }}>
				{#snippet children({ innerWidth, innerHeight })}
					{@const all = [...gap.logW, ...gap.refLogW.flat()]}
					{@const sx = scaleLinear().domain([1, K_MAX]).range([0, innerWidth])}
					{@const sy = scaleLinear()
						.domain([Math.min(...all), Math.max(...all)])
						.nice()
						.range([innerHeight, 0])}
					<AxisY scale={sy} {innerWidth} ticks={4} grid format={(v) => fmt(lang, v, 1)} />
					<AxisX
						scale={sx}
						{innerHeight}
						label={L.kAxis}
						tickValues={kTicks}
						format={(v) => String(v)}
					/>
					{#each gap.refLogW as r, b (b)}
						<g opacity={b === refIndex ? 0.55 : 0.18}>
							<Line
								points={cut(r).map((v, i) => ({ x: i + 1, y: v }))}
								xScale={sx}
								yScale={sy}
								color="var(--ink-2)"
								width={b === refIndex ? 1.5 : 1}
							/>
						</g>
					{/each}
					<Line
						points={cut(gap.refMean).map((v, i) => ({ x: i + 1, y: v }))}
						xScale={sx}
						yScale={sy}
						color="var(--ink-2)"
						dashed
					/>
					<Line
						points={cut(gap.logW).map((v, i) => ({ x: i + 1, y: v }))}
						xScale={sx}
						yScale={sy}
						color="var(--series-1)"
					/>
					<line
						class="gapline"
						x1={sx(shownK)}
						x2={sx(shownK)}
						y1={sy(gap.logW[shownK - 1])}
						y2={sy(gap.refMean[shownK - 1])}
					/>
					{#each cut(gap.logW) as v, i (i)}
						<circle class="dot data" cx={sx(i + 1)} cy={sy(v)} r="3.5" />
					{/each}
				{/snippet}
			</Chart>
			<Legend
				items={[
					{ label: L.legData, color: 'var(--series-1)' },
					{ label: fill(L.legRefMean, { B }), color: 'var(--ink-2)', dashed: true },
					{ label: L.legRefOne, color: 'var(--border)' },
					{ label: L.legGap, color: 'var(--series-2)' }
				]}
			/>
			<p class="note">
				{fill(L.gapLine, {
					k: shownK,
					ref: f2(gap.refMean[shownK - 1]),
					lw: f2(gap.logW[shownK - 1]),
					g: f2(gap.gap[shownK - 1]),
					s: f2(gap.s[shownK - 1])
				})}
			</p>
		</figure>
		<figure>
			<figcaption>{L.gapTitle}</figcaption>
			<Chart label={L.gapChart} height={220} margin={{ top: 10, right: 12, bottom: 42, left: 44 }}>
				{#snippet children({ innerWidth, innerHeight })}
					{@const lo = Math.min(0, ...gap.gap.map((g, i) => g - gap.s[i]))}
					{@const hi = Math.max(...gap.gap.map((g, i) => g + gap.s[i]))}
					{@const sx = scaleLinear()
						.domain([0.6, K_MAX + 0.4])
						.range([0, innerWidth])}
					{@const sy = scaleLinear().domain([lo, hi]).nice().range([innerHeight, 0])}
					<AxisY scale={sy} {innerWidth} ticks={4} grid format={(v) => fmt(lang, v, 1)} />
					<AxisX
						scale={sx}
						{innerHeight}
						label={L.kAxis}
						tickValues={kTicks}
						format={(v) => String(v)}
					/>
					<line class="zero" x1="0" x2={innerWidth} y1={sy(0)} y2={sy(0)} />
					<Line
						points={cut(gap.gap).map((v, i) => ({ x: i + 1, y: v }))}
						xScale={sx}
						yScale={sy}
						color="var(--series-2)"
					/>
					{#each cut(gap.gap) as g, i (i)}
						<g class="err">
							<line x1={sx(i + 1)} x2={sx(i + 1)} y1={sy(g - gap.s[i])} y2={sy(g + gap.s[i])} />
							<line
								x1={sx(i + 1) - 4}
								x2={sx(i + 1) + 4}
								y1={sy(g - gap.s[i])}
								y2={sy(g - gap.s[i])}
							/>
							<line
								x1={sx(i + 1) - 4}
								x2={sx(i + 1) + 4}
								y1={sy(g + gap.s[i])}
								y2={sy(g + gap.s[i])}
							/>
						</g>
					{/each}
					{#if step?.kind === 'test'}
						<line
							class="threshold"
							x1={sx(step.k) - 10}
							x2={sx(step.k + 1) + 10}
							y1={sy(step.threshold)}
							y2={sy(step.threshold)}
						/>
					{/if}
					{#each cut(gap.gap) as g, i (i)}
						{@const isChosen = i + 1 === gap.chosen && (mode === 'manual' || lastStep)}
						<circle
							class="dot gap"
							class:chosen={isChosen}
							cx={sx(i + 1)}
							cy={sy(g)}
							r={isChosen ? 5.5 : 3.5}
						/>
						{#if i + 1 === shownK}
							<circle class="cur" cx={sx(i + 1)} cy={sy(g)} r="9" />
						{/if}
					{/each}
				{/snippet}
			</Chart>
			<div class="rule" aria-live="polite">
				{#if mode === 'manual'}
					<p class="note">{L.rule}</p>
					<p>
						<strong>{fill(L.picks, { k: gap.chosen })}</strong>
						{fill(L.largest, { k: largest })}
					</p>
				{:else if step?.kind === 'gap'}
					<p>
						{fill(L.computing, { k: step.k, B })}
						{fill(L.gapLine, {
							k: step.k,
							ref: f2(gap.refMean[step.k - 1]),
							lw: f2(gap.logW[step.k - 1]),
							g: f2(gap.gap[step.k - 1]),
							s: f2(gap.s[step.k - 1])
						})}
					</p>
				{:else if step}
					<p class="note">{L.rule}</p>
					<ul>
						{#each testsDone as s (s.k)}
							<li>
								{fill(L.test, {
									k: s.k,
									g: f2(gap.gap[s.k - 1]),
									g1: f2(gap.gap[s.k]),
									s1: f2(gap.s[s.k]),
									th: f2(s.threshold)
								})}
								<strong>{s.pass ? fill(L.yes, { k: s.k }) : L.no}</strong>
							</li>
						{/each}
					</ul>
					{#if lastStep}
						<p>
							{#if gap.chosen === K_MAX}{fill(L.none, { k1: K_MAX - 1, k: K_MAX })}{/if}
							<strong>{fill(L.picks, { k: gap.chosen })}</strong>
							{fill(L.largest, { k: largest })}
						</p>
					{/if}
				{/if}
			</div>
		</figure>
	</div>
</div>

<PythonPanel
	code={pythonGap({ points, B, kMax: K_MAX })}
	label={lang === 'de' ? 'Python-Code: Gap-Statistik' : 'Python code: gap statistic'}
/>

<style>
	.sim {
		margin: 1.5rem 0;
		display: grid;
		gap: 1rem;
	}
	.top {
		display: flex;
		flex-wrap: wrap;
		gap: 0.5rem 1.5rem;
		align-items: end;
	}
	.scenario {
		flex: 1 1 240px;
	}
	.controls {
		display: grid;
		grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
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
	.maps,
	.charts {
		display: grid;
		grid-template-columns: repeat(2, minmax(0, 1fr));
		gap: 1rem 1.5rem;
		align-items: start;
	}
	figure {
		margin: 0;
		min-width: 0;
	}
	figcaption {
		font-size: 0.9rem;
		font-weight: 600;
		margin-bottom: 0.25rem;
	}
	.refnote {
		display: flex;
		flex-wrap: wrap;
		justify-content: space-between;
		align-items: center;
		gap: 0.25rem 0.75rem;
	}
	.box {
		fill: none;
		stroke: var(--ink-2);
		stroke-dasharray: 4 3;
	}
	.pt {
		fill: var(--c);
		stroke: var(--ink);
		stroke-width: 1;
	}
	.gapline {
		stroke: var(--series-2);
		stroke-width: 3;
	}
	.dot.data {
		fill: var(--series-1);
	}
	.dot.gap {
		fill: var(--series-2);
		stroke: var(--surface);
	}
	.dot.chosen {
		stroke: var(--ink);
		stroke-width: 1.5;
	}
	.cur {
		fill: none;
		stroke: var(--ink);
		stroke-width: 1.5;
	}
	.err line {
		stroke: var(--series-2);
		stroke-width: 1.2;
	}
	.zero {
		stroke: var(--ink-2);
		stroke-width: 1;
	}
	.threshold {
		stroke: var(--ink);
		stroke-width: 1.5;
		stroke-dasharray: 5 3;
	}
	.rule {
		background: var(--surface-2);
		border-radius: 8px;
		padding: 0.6rem 0.8rem;
		margin-top: 0.5rem;
		font-size: 0.9rem;
	}
	.rule p {
		margin: 0.2rem 0;
	}
	.rule ul {
		margin: 0.25rem 0;
		padding-left: 1.1rem;
	}
	.note {
		font-size: 0.85rem;
		color: var(--ink-2);
		margin: 0.25rem 0 0;
	}
	@media (max-width: 720px) {
		.maps,
		.charts {
			grid-template-columns: minmax(0, 1fr);
		}
	}
</style>

<script lang="ts">
	import { scaleLinear } from 'd3';
	import { currentLang, fmt, t } from '#lib/i18n/index.ts';
	import { alignMap, type Point2 } from '#lib/ml/embedding.ts';
	import { Stepper } from '#lib/ui/stepper.svelte.ts';
	import Chart from '#lib/viz/Chart.svelte';
	import AxisX from '#lib/viz/AxisX.svelte';
	import AxisY from '#lib/viz/AxisY.svelte';
	import Line from '#lib/viz/Line.svelte';
	import RuleY from '#lib/viz/RuleY.svelte';
	import Legend from '#lib/viz/Legend.svelte';
	import DraggablePoints from '#lib/viz/DraggablePoints.svelte';
	import Slider from '#lib/ui/Slider.svelte';
	import Button from '#lib/ui/Button.svelte';
	import SegmentedControl from '#lib/ui/SegmentedControl.svelte';
	import Scoreboard from '#lib/ui/Scoreboard.svelte';
	import PlayControls from '#lib/ui/PlayControls.svelte';
	import PythonPanel from '#lib/python/PythonPanel.svelte';
	import MapPlot from './MapPlot.svelte';
	import PartnerBars from './PartnerBars.svelte';
	import {
		MAP,
		N,
		NAMES,
		STEPS,
		UNIFORM_LOSS,
		circleStart,
		learnedPath,
		loss,
		nearestOf,
		pathLoss
	} from './setup.ts';
	import { python } from './python.ts';

	const text = {
		en: {
			scenario:
				'Twelve ingredients and 114 dishes. Every two ingredients in the same dish are a pair: “b was with a”. Give each ingredient a point on the map so that ingredients used together sit close.',
			hintYou:
				'Drag the points, or focus one and use the arrow keys (Shift for bigger steps). Selecting an ingredient draws lines to its three nearest neighbours on your map and lists what your map predicts for its partners. The start is a circle on which the kinds of dish alternate, so it is not already solved.',
			ingredient: 'Ingredient',
			zoom: 'Zoom your map (about its centre)',
			circle: 'Back to the circle',
			pile: 'All on one spot',
			mapChart:
				'Square map of the twelve ingredients. Each is a point you can drag; the closer two points, the more often the ingredients were in the same dish.',
			point: '{name}, x {x}, y {y}',
			pointNoDrag: '{name}, x {x}, y {y}. Press Enter to select.',
			metric: 'Loss: mean −log P(partner | ingredient), lower is better',
			learnedLabel: 'Learned map',
			uniform:
				'Guessing uniformly among the 11 others scores {u}, a map with all points on one spot too.',
			partners: 'Partners of {name}: seen in the recipes and predicted by the map',
			partnersNote:
				'Each bar is a share of all the pairs that start with {name}. The loss asks that the map’s bars are as long as the blue ones.',
			legObserved: 'seen in the recipes',
			legYours: 'your map',
			legYoursCap: 'Your map',
			legLearned: 'learned map',
			legStep: 'algorithm, step {n}',
			nearYours: 'Nearest to {name} on your map: {list}.',
			nearStep: 'Nearest to {name} on the map of step {n}: {list}.',
			nearLearned: 'Nearest to {name} on the learned map: {list}.',
			nearData: 'Most often with {name} in the recipes: {list}.',
			// algorithm
			hintAlgo:
				'The algorithm starts with all twelve points in a small clump around the centre (random numbers with spread 0.1, as an embedding layer starts) and moves them by gradient descent with Adam to lower the same loss. It sees all pairs at every step.',
			stepOf: 'Step {i} of {n}: loss {l}.',
			stepChart:
				'Map of the twelve ingredients at the current step of the algorithm. Click a point to select it.',
			lossChart:
				'Line chart of the loss against the step. It starts near the uniform guess and falls to about 1.79.',
			xStep: 'Step',
			yLoss: 'Loss',
			legAlgo: 'algorithm',
			legUniform: 'guessing uniformly',
			legYoursLine: 'your map',
			metricNow: 'Loss: mean −log P(partner | ingredient), lower is better',
			algoNow: 'Algorithm, current step',
			compare: 'Your map and the learned map on one canvas',
			alignNote:
				'The loss only looks at distances, so a map can be rotated, mirrored and shifted without changing its score: two maps can only be compared up to that. The learned map is therefore rotated, mirrored and shifted (not scaled) to lie as close to yours as possible. Yours is faded.',
			compareChart:
				'Your map (faded) and the learned map, aligned onto it, on one square canvas. Click a point to select it.',
			wait: 'Play to the last step to put the learned map on top of yours.',
			faded: 'your map (faded)',
			lossYours: 'Your map: {a}. Learned map: {b}.'
		},
		de: {
			scenario:
				'Zwölf Zutaten und 114 Gerichte. Je zwei Zutaten im selben Gericht sind ein Paar: „b war mit a zusammen“. Gib jeder Zutat einen Punkt auf der Karte, sodass Zutaten, die zusammen vorkommen, nah beieinander liegen.',
			hintYou:
				'Zieh die Punkte, oder fokussiere einen und nutze die Pfeiltasten (Umschalt für größere Schritte). Wählst du eine Zutat aus, siehst du Linien zu ihren drei nächsten Nachbarn auf deiner Karte und eine Liste, was deine Karte für ihre Partner vorhersagt. Der Start ist ein Kreis, auf dem sich die Gerichtsarten abwechseln, also nicht schon gelöst.',
			ingredient: 'Zutat',
			zoom: 'Karte zoomen (um ihre Mitte)',
			circle: 'Zurück zum Kreis',
			pile: 'Alle auf einen Punkt',
			mapChart:
				'Quadratische Karte der zwölf Zutaten. Jede ist ein Punkt, den du ziehen kannst; je näher zwei Punkte, desto öfter waren die Zutaten im selben Gericht.',
			point: '{name}, x {x}, y {y}',
			pointNoDrag: '{name}, x {x}, y {y}. Mit Enter auswählen.',
			metric: 'Verlust: Mittel von −log P(Partner | Zutat), kleiner ist besser',
			learnedLabel: 'Gelernte Karte',
			uniform:
				'Gleichverteilt unter den 11 anderen zu raten ergibt {u}, eine Karte mit allen Punkten auf einer Stelle ebenso.',
			partners: 'Partner von {name}: in den Rezepten gesehen und von der Karte vorhergesagt',
			partnersNote:
				'Jeder Balken ist ein Anteil an allen Paaren, die mit {name} beginnen. Der Verlust verlangt, dass die Balken der Karte so lang sind wie die blauen.',
			legObserved: 'in den Rezepten gesehen',
			legYours: 'deine Karte',
			legYoursCap: 'Deine Karte',
			legLearned: 'gelernte Karte',
			legStep: 'Algorithmus, Schritt {n}',
			nearYours: 'Am nächsten bei {name} auf deiner Karte: {list}.',
			nearStep: 'Am nächsten bei {name} auf der Karte von Schritt {n}: {list}.',
			nearLearned: 'Am nächsten bei {name} auf der gelernten Karte: {list}.',
			nearData: 'Am häufigsten mit {name} in den Rezepten: {list}.',
			hintAlgo:
				'Der Algorithmus startet mit allen zwölf Punkten in einem kleinen Haufen um die Mitte (Zufallszahlen mit Streuung 0,1, so beginnt eine Embedding-Schicht) und verschiebt sie per Gradientenabstieg mit Adam, um denselben Verlust zu senken. Er sieht in jedem Schritt alle Paare.',
			stepOf: 'Schritt {i} von {n}: Verlust {l}.',
			stepChart:
				'Karte der zwölf Zutaten im aktuellen Schritt des Algorithmus. Klick auf einen Punkt wählt ihn aus.',
			lossChart:
				'Liniendiagramm des Verlusts gegen den Schritt. Er beginnt nahe am gleichverteilten Raten und fällt auf etwa 1,79.',
			xStep: 'Schritt',
			yLoss: 'Verlust',
			legAlgo: 'Algorithmus',
			legUniform: 'gleichverteilt raten',
			legYoursLine: 'deine Karte',
			metricNow: 'Verlust: Mittel von −log P(Partner | Zutat), kleiner ist besser',
			algoNow: 'Algorithmus, aktueller Schritt',
			compare: 'Deine Karte und die gelernte Karte auf einer Fläche',
			alignNote:
				'Der Verlust sieht nur Abstände, also lässt sich eine Karte drehen, spiegeln und verschieben, ohne dass sich ihr Wert ändert: Zwei Karten sind nur bis auf diese Bewegungen vergleichbar. Die gelernte Karte wird deshalb gedreht, gespiegelt und verschoben (nicht skaliert), sodass sie möglichst nah an deiner liegt. Deine ist ausgeblendet.',
			compareChart:
				'Deine Karte (ausgeblendet) und die gelernte Karte, auf sie ausgerichtet, auf einer quadratischen Fläche. Klick auf einen Punkt wählt ihn aus.',
			wait: 'Spiel bis zum letzten Schritt ab, um die gelernte Karte über deine zu legen.',
			faded: 'deine Karte (ausgeblendet)',
			lossYours: 'Deine Karte: {a}. Gelernte Karte: {b}.'
		}
	};

	const lang = $derived(currentLang());
	const L = $derived(text[lang]);
	const names = $derived(NAMES[lang]);
	const fill = (s: string, vars: Record<string, string | number>) =>
		s.replace(/\{(\w+)\}/g, (_, k) => String(vars[k]));
	const f2 = (v: number) => fmt(lang, v, 2);
	const f3 = (v: number) => fmt(lang, v, 3);
	const f4 = (v: number) => fmt(lang, v, 4);
	const list = (ids: number[]) => ids.map((i) => names[i]).join(', ');

	let mode = $state<'manual' | 'model'>('manual');
	let sel = $state(0);

	// --- You: place the ingredients ---
	let points = $state(circleStart().map(([x, y]) => ({ x, y })));
	/** The points when you last dragged: the zoom slider scales from here, so it can go back and forth. */
	let anchor = $state(circleStart().map(([x, y]) => ({ x, y })));
	let zoom = $state(1);
	const yours = $derived(points.map((p) => [p.x, p.y] as Point2));
	const yourLoss = $derived(loss(yours));
	const clampMap = (v: number) => Math.min(MAP, Math.max(-MAP, v));

	function setPoints(next: { x: number; y: number }[]) {
		points = next;
		anchor = next;
		zoom = 1;
	}
	function setZoom(v: number) {
		zoom = v;
		const cx = anchor.reduce((s, p) => s + p.x, 0) / N;
		const cy = anchor.reduce((s, p) => s + p.y, 0) / N;
		points = anchor.map((p) => ({
			x: clampMap(Number((cx + (p.x - cx) * v).toFixed(3))),
			y: clampMap(Number((cy + (p.y - cy) * v).toFixed(3)))
		}));
	}
	const resetCircle = () => setPoints(circleStart().map(([x, y]) => ({ x, y })));
	// all on one spot, nudged by a thousandth so that every point can still be picked
	const pile = () =>
		setPoints(
			Array.from({ length: N }, (_, i) => ({
				x: Number((0.001 * Math.cos((2 * Math.PI * i) / N)).toFixed(4)),
				y: Number((0.001 * Math.sin((2 * Math.PI * i) / N)).toFixed(4))
			}))
		);
	function pick(e: Event) {
		const circle = (e.target as Element).closest('circle');
		const group = (e.currentTarget as Element).querySelectorAll('circle');
		const i = circle ? Array.from(group).indexOf(circle as SVGCircleElement) : -1;
		if (i >= 0 && i < N) sel = i;
	}
	const describePoint = (p: { x: number; y: number }) =>
		fill(L.point, { name: names[Math.max(0, points.indexOf(p))], x: f2(p.x), y: f2(p.y) });

	// --- Algorithm: learn the map ---
	const path = learnedPath();
	const losses = pathLoss();
	const stepper = new Stepper({ interval: 40 });
	$effect(() => () => stepper.pause());
	const learnedLoss = losses[STEPS];
	const stepMap = $derived(path[stepper.index]);
	const stepLoss = $derived(losses[stepper.index]);
	const learned = path[STEPS];
	const atEnd = $derived(stepper.atEnd && stepper.length > 0);
	const aligned = $derived(alignMap(learned, yours));

	function setMode(next: 'manual' | 'model') {
		if (next === mode) return;
		mode = next;
		if (next === 'model') {
			if (stepper.length === 0) stepper.load(STEPS + 1);
		} else stepper.pause();
	}

	const lossSeries = $derived(losses.slice(0, stepper.index + 1).map((y, x) => ({ x, y })));
	const L_TOP = 2.5;
	const L_BOTTOM = 1.7;
	let boxWidth = $state(0);
	const chartHeight = $derived(Math.round(Math.min(Math.max(boxWidth * 0.9, 260), 400)));

	const modeOptions = $derived([
		{ value: 'manual' as const, label: t(lang, 'fit.manual') },
		{ value: 'model' as const, label: t(lang, 'fit.model') }
	]);
	const selectOptions = $derived(names.map((n, i) => ({ value: i, label: n })));
	const partnersLegend = $derived([
		{ label: L.legObserved, color: 'var(--series-1)', kind: 'swatch' as const },
		...(mode === 'manual' || atEnd
			? [{ label: L.legYours, color: 'var(--series-3)', kind: 'swatch' as const }]
			: []),
		...(mode === 'model'
			? [
					{
						label: atEnd ? L.legLearned : fill(L.legStep, { n: stepper.index }),
						color: 'var(--series-2)',
						kind: 'swatch' as const
					}
				]
			: [])
	]);
	const partnerMaps = $derived(
		mode === 'manual'
			? [{ label: L.legYours, color: 'var(--series-3)', map: yours }]
			: atEnd
				? [
						{ label: L.legYours, color: 'var(--series-3)', map: yours },
						{ label: L.legLearned, color: 'var(--series-2)', map: learned }
					]
				: [
						{
							label: fill(L.legStep, { n: stepper.index }),
							color: 'var(--series-2)',
							map: stepMap
						}
					]
	);
	const lossLegend = $derived([
		{ label: L.legAlgo, color: 'var(--series-2)' },
		{ label: L.legUniform, color: 'var(--ink-2)', dashed: true },
		...(yourLoss <= L_TOP
			? [{ label: L.legYoursLine, color: 'var(--series-3)', dashed: true }]
			: [])
	]);
	const aria = (i: number, p: Point2) =>
		fill(L.pointNoDrag, { name: names[i], x: f2(p[0]), y: f2(p[1]) });
</script>

<div class="panel sim">
	<div class="top">
		<div class="field">
			<span class="label">{t(lang, 'fit.mode')}</span>
			<SegmentedControl
				label={t(lang, 'fit.mode')}
				options={modeOptions}
				bind:value={() => mode, setMode}
			/>
		</div>
		<p class="note scenario">{L.scenario}</p>
	</div>

	{#if mode === 'manual'}
		<div class="controls">
			<Slider
				label={L.zoom}
				bind:value={() => zoom, setZoom}
				min={0.25}
				max={2}
				step={0.05}
				format={(v) => f2(v) + '×'}
			/>
			<label class="field">
				<span class="label">{L.ingredient}</span>
				<select bind:value={sel}>
					{#each selectOptions as o (o.value)}
						<option value={o.value}>{o.label}</option>
					{/each}
				</select>
			</label>
		</div>
		<div class="buttons">
			<Button onclick={resetCircle}>{L.circle}</Button>
			<Button onclick={pile}>{L.pile}</Button>
		</div>
		<p class="note">{L.hintYou}</p>

		<div class="main">
			<div class="plot">
				<MapPlot
					label={L.mapChart}
					layers={[{ map: yours, color: 'var(--series-3)', circles: false, labels: true }]}
					links={[{ map: yours, color: 'var(--series-3)' }]}
					{names}
					{sel}
					onselect={(i) => (sel = i)}
					extent={MAP}
					{aria}
				>
					{#snippet layer({ x, y, innerWidth, innerHeight })}
						<g role="presentation" onpointerdowncapture={pick} onfocusincapture={pick}>
							<DraggablePoints
								bind:points={() => points, setPoints}
								xScale={x}
								yScale={y}
								{innerWidth}
								{innerHeight}
								radius={6.5}
								color="var(--series-3)"
								stepX={0.02}
								stepY={0.02}
								describe={describePoint}
							/>
						</g>
					{/snippet}
				</MapPlot>
			</div>
			<div class="plot">
				<div class="readout">
					<Scoreboard
						metric={L.metric}
						yours={yourLoss}
						yoursLabel={L.legYoursCap}
						best={learnedLoss}
						bestLabel={L.learnedLabel}
						matchedText=""
						format={f3}
					/>
					<p class="note">{fill(L.uniform, { u: f3(UNIFORM_LOSS) })}</p>
				</div>
				<h3>{fill(L.partners, { name: names[sel] })}</h3>
				<Legend items={partnersLegend} />
				<PartnerBars {sel} observedLabel={L.legObserved} maps={partnerMaps} />
				<p class="hint">{fill(L.partnersNote, { name: names[sel] })}</p>
			</div>
		</div>
		<div class="stats">
			<span>{fill(L.nearYours, { name: names[sel], list: list(nearestOf(yours, sel)) })}</span>
		</div>
	{:else}
		<div class="controls">
			<PlayControls {stepper} />
			<label class="field">
				<span class="label">{L.ingredient}</span>
				<select bind:value={sel}>
					{#each selectOptions as o (o.value)}
						<option value={o.value}>{o.label}</option>
					{/each}
				</select>
			</label>
		</div>
		<p class="note">{L.hintAlgo}</p>

		<div class="main">
			<div class="plot" bind:clientWidth={boxWidth}>
				<MapPlot
					label={L.stepChart}
					layers={[{ map: stepMap, color: 'var(--series-2)', selectable: true, labels: true }]}
					links={[{ map: stepMap, color: 'var(--series-2)' }]}
					{names}
					{sel}
					onselect={(i) => (sel = i)}
					extent={2}
					{aria}
				/>
			</div>
			<div class="plot">
				<Chart label={L.lossChart} height={chartHeight}>
					{#snippet children({ innerWidth, innerHeight })}
						{@const x = scaleLinear().domain([0, STEPS]).range([0, innerWidth])}
						{@const y = scaleLinear().domain([L_BOTTOM, L_TOP]).range([innerHeight, 0])}
						<AxisY
							scale={y}
							{innerWidth}
							label={L.yLoss}
							grid
							ticks={5}
							format={(v) => fmt(lang, v, 1)}
						/>
						<AxisX scale={x} {innerHeight} label={L.xStep} ticks={5} />
						<RuleY value={UNIFORM_LOSS} yScale={y} {innerWidth} />
						{#if yourLoss <= L_TOP}
							<RuleY
								value={yourLoss}
								yScale={y}
								{innerWidth}
								color="var(--series-3)"
								labelAnchor="end"
							/>
						{/if}
						<Line points={lossSeries} xScale={x} yScale={y} color="var(--series-2)" width={2.5} />
					{/snippet}
				</Chart>
				<Legend items={lossLegend} />
			</div>
		</div>

		<div class="readout">
			<div class="stats tabular">
				<strong>{fill(L.stepOf, { i: stepper.index, n: STEPS, l: f3(stepLoss) })}</strong>
				<span>
					{fill(L.nearStep, {
						name: names[sel],
						n: stepper.index,
						list: list(nearestOf(stepMap, sel))
					})}
				</span>
			</div>
			<Scoreboard
				metric={L.metricNow}
				yours={yourLoss}
				yoursLabel={L.legYoursCap}
				best={stepLoss}
				bestLabel={L.algoNow}
				matchedText=""
				format={f3}
			/>
		</div>

		<h3>{L.compare}</h3>
		{#if atEnd}
			<p class="note">{L.alignNote}</p>
			<div class="main">
				<div class="plot">
					<MapPlot
						label={L.compareChart}
						layers={[
							{ map: yours, color: 'var(--series-3)', faded: true },
							{ map: aligned, color: 'var(--series-2)', selectable: true, labels: true }
						]}
						links={[
							{ map: yours, color: 'var(--series-3)' },
							{ map: aligned, color: 'var(--series-2)' }
						]}
						{names}
						{sel}
						onselect={(i) => (sel = i)}
						extent={MAP}
						{aria}
					/>
					<Legend
						items={[
							{ label: L.legLearned, color: 'var(--series-2)', kind: 'dot' },
							{ label: L.faded, color: 'var(--series-3)', kind: 'dot' }
						]}
					/>
				</div>
				<div class="plot">
					<h3>{fill(L.partners, { name: names[sel] })}</h3>
					<Legend items={partnersLegend} />
					<PartnerBars {sel} observedLabel={L.legObserved} maps={partnerMaps} />
					<div class="stats">
						<span>{fill(L.nearYours, { name: names[sel], list: list(nearestOf(yours, sel)) })}</span
						>
						<span>
							{fill(L.nearLearned, { name: names[sel], list: list(nearestOf(learned, sel)) })}
						</span>
					</div>
					<p class="note">{fill(L.lossYours, { a: f4(yourLoss), b: f4(learnedLoss) })}</p>
				</div>
			</div>
		{:else}
			<p class="note">{L.wait}</p>
		{/if}
	{/if}
</div>

<PythonPanel
	code={python({ yours: yours.map(([x, y]) => [Number(x.toFixed(3)), Number(y.toFixed(3))]) })}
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
	select {
		font: inherit;
		color: var(--ink);
		background: var(--surface);
		border: 1px solid var(--axis);
		border-radius: 6px;
		padding: 0.3rem 0.5rem;
		min-width: 10rem;
		max-width: 100%;
	}
	.buttons {
		display: flex;
		flex-wrap: wrap;
		gap: 0.4rem;
	}
	.main {
		display: grid;
		grid-template-columns: minmax(0, 1.2fr) minmax(0, 1fr);
		gap: 1rem 1.5rem;
		align-items: start;
	}
	.plot {
		min-width: 0;
		display: grid;
		gap: 0.5rem;
	}
	.hint,
	.note {
		margin: 0.25rem 0 0.5rem;
		font-size: 0.85rem;
		color: var(--ink-2);
	}
	.note {
		margin: 0;
	}
	h3 {
		margin: 0;
		font-size: 1rem;
	}
	.readout {
		background: var(--surface-2);
		border-radius: 8px;
		padding: 0.8rem 1rem;
		display: grid;
		gap: 0.5rem;
	}
	.stats {
		display: grid;
		gap: 0.25rem;
		font-size: 0.9rem;
	}
	@media (max-width: 720px) {
		.main {
			grid-template-columns: minmax(0, 1fr);
		}
	}
</style>

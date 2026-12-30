<!--
	BIRCH in the playground. The CF tree with threshold T turns the points into a few round
	summaries (circles). You: do the global step yourself and paint the summaries into groups;
	every point takes the group of its nearest summary centre. Algorithm: the points stream into
	the tree one at a time, then Ward linkage joins the summary centres into k groups.
-->
<script lang="ts">
	import { fmt } from '#lib/i18n/index.ts';
	import type { Lang } from '#lib/i18n/langs.ts';
	import { birchPath, nearestCentre, type BirchStep } from '#lib/ml/birch.ts';
	import Button from '#lib/ui/Button.svelte';
	import PlayControls from '#lib/ui/PlayControls.svelte';
	import Scoreboard from '#lib/ui/Scoreboard.svelte';
	import { Stepper } from '#lib/ui/stepper.svelte.ts';
	import ClusterPlot, { type PlotScales } from '../ClusterPlot.svelte';
	import ScoreNote from '../ScoreNote.svelte';
	import ViewLayout from '../ViewLayout.svelte';
	import { dataRadius } from '../geometry.ts';
	import {
		BIRCH_BRANCHING,
		clusterColor,
		runModel,
		scoreLabels,
		type FitMode,
		type Settings
	} from '../playground.ts';
	import { fill, viewText } from '../viewText.ts';

	let {
		mode = $bindable('manual'),
		X,
		truth,
		settings,
		lang
	}: {
		mode?: FitMode;
		X: number[][];
		truth: number[] | null;
		settings: Settings;
		lang: Lang;
	} = $props();

	const text = {
		en: {
			brush: 'Paint with group',
			brushName: 'Group {g}',
			erase: 'Ungroup',
			copy: 'Start from BIRCH’s groups',
			clear: 'Clear',
			hint: 'BIRCH has already squeezed the points into round summaries (circles, radius ≤ T). The global step is yours: pick a group, then click or drag across summaries to paint them. Every point takes the group of its nearest summary centre; grey points belong to an unpainted summary. More colours: raise k above.',
			summary: 'Summary {i}: {n} points, radius {r}, {g}',
			ungrouped: 'not grouped',
			painted: '{p} of {s} summaries painted.',
			run: 'Run step by step',
			idle: 'BIRCH reads every point once and keeps only the summaries. Run it to watch the tree grow.',
			start: 'Empty tree. The points arrive one at a time, in the order of the data.',
			absorb: 'Point {i} of {n} joins the nearest summary (radius now {r} ≤ T).',
			open: 'Point {i} of {n} opens a new summary: the nearest one would grow to radius {r} > T.',
			first: 'Point 1 of {n} opens the first summary.',
			split: ' A node holds more than {b} entries and is split.',
			grew: ' The root was split: the tree is now {h} levels deep.',
			global:
				'Global step: Ward linkage joins the {s} summary centres into {k} groups, and every point takes the group of its nearest centre.',
			fewer: 'Fewer summaries than k: every summary is its own group.',
			algorithm: 'BIRCH (Ward global step)',
			memory:
				'{n} points kept as {s} summaries (N, LS, SS): {c} numbers instead of {p} coordinates. Tree height {h}.',
			chart:
				'Data points coloured by group, with BIRCH’s summaries as circles of their radius around their centres.'
		},
		de: {
			brush: 'Malen mit Gruppe',
			brushName: 'Gruppe {g}',
			erase: 'Gruppe entfernen',
			copy: 'Mit den Gruppen von BIRCH starten',
			clear: 'Leeren',
			hint: 'BIRCH hat die Punkte schon in runde Zusammenfassungen gepackt (Kreise, Radius ≤ T). Den globalen Schritt machst du: Wähl eine Gruppe und klick auf Zusammenfassungen oder zieh darüber, um sie einzufärben. Jeder Punkt bekommt die Gruppe des nächsten Zentrums; graue Punkte gehören zu einer noch nicht gefärbten Zusammenfassung. Mehr Farben: erhöh oben k.',
			summary: 'Zusammenfassung {i}: {n} Punkte, Radius {r}, {g}',
			ungrouped: 'keine Gruppe',
			painted: '{p} von {s} Zusammenfassungen gefärbt.',
			run: 'Schrittweise starten',
			idle: 'BIRCH liest jeden Punkt einmal und behält nur die Zusammenfassungen. Starte den Lauf, um den Baum wachsen zu sehen.',
			start: 'Leerer Baum. Die Punkte kommen einzeln an, in der Reihenfolge der Daten.',
			absorb: 'Punkt {i} von {n} kommt in die nächste Zusammenfassung (Radius jetzt {r} ≤ T).',
			open: 'Punkt {i} von {n} eröffnet eine neue Zusammenfassung: die nächste würde auf Radius {r} > T wachsen.',
			first: 'Punkt 1 von {n} eröffnet die erste Zusammenfassung.',
			split: ' Ein Knoten hat mehr als {b} Einträge und wird geteilt.',
			grew: ' Die Wurzel wurde geteilt: der Baum hat jetzt {h} Ebenen.',
			global:
				'Globaler Schritt: Ward-Linkage fasst die {s} Zentren zu {k} Gruppen zusammen, und jeder Punkt bekommt die Gruppe seines nächsten Zentrums.',
			fewer: 'Weniger Zusammenfassungen als k: jede Zusammenfassung ist ihre eigene Gruppe.',
			algorithm: 'BIRCH (globaler Schritt mit Ward)',
			memory:
				'{n} Punkte, gespeichert als {s} Zusammenfassungen (N, LS, SS): {c} Zahlen statt {p} Koordinaten. Baumhöhe {h}.',
			chart:
				'Datenpunkte, nach Gruppe eingefärbt, mit den Zusammenfassungen von BIRCH als Kreise mit ihrem Radius um ihre Zentren.'
		}
	};
	const L = $derived(text[lang]);
	const V = $derived(viewText[lang]);

	const algo = $derived(runModel('birch', X, settings));
	const summaries = $derived(algo.summaries);
	const centres = $derived(summaries.map((s) => s.centre));
	const nearest = $derived(nearestCentre(X, centres));
	const algoScore = $derived(scoreLabels(X, truth, algo.labels));
	const groups = $derived(Math.max(1, Math.min(settings.k, X.length)));

	// You: a group per summary (−1 = not painted), valid for the summaries it was painted on
	let paint = $state.raw<{ of: typeof summaries; groups: number[] } | null>(null);
	const yourGroups = $derived(
		paint && paint.of === summaries ? paint.groups : summaries.map(() => -1)
	);
	let brush = $state(0);
	const brushValue = $derived(brush >= groups ? groups - 1 : brush);
	const paintedCount = $derived(yourGroups.filter((g) => g >= 0).length);
	const yourLabels = $derived(nearest.map((j) => yourGroups[j]));
	const yourScore = $derived(paintedCount ? scoreLabels(X, truth, yourLabels) : null);

	function setGroup(j: number, g: number) {
		if (yourGroups[j] === g) return;
		const next = yourGroups.slice();
		next[j] = g;
		paint = { of: summaries, groups: next };
	}
	const copyBirch = () => (paint = { of: summaries, groups: algo.centreLabels.slice() });
	const clear = () => (paint = null);

	// Painting with the pointer: one overlay catches down/move, so a drag paints along its way
	let painting = $state(false);
	function hit(e: PointerEvent, sc: PlotScales): number {
		const box = (e.currentTarget as SVGRectElement).getBoundingClientRect();
		const px = ((e.clientX - box.left) / box.width) * sc.innerWidth;
		const py = ((e.clientY - box.top) / box.height) * sc.innerHeight;
		const unit = dataRadius(1, sc.x);
		let best = -1;
		let bestD = Infinity;
		summaries.forEach((s, j) => {
			const d = Math.hypot(sc.x(s.centre[0]) - px, sc.y(s.centre[1]) - py);
			if (d <= Math.max(s.radius * unit, 12) && d < bestD) {
				bestD = d;
				best = j;
			}
		});
		return best;
	}
	function down(e: PointerEvent, sc: PlotScales) {
		painting = true;
		(e.currentTarget as Element).setPointerCapture?.(e.pointerId);
		const j = hit(e, sc);
		if (j >= 0) setGroup(j, brushValue);
	}
	function move(e: PointerEvent, sc: PlotScales) {
		if (!painting) return;
		const j = hit(e, sc);
		if (j >= 0) setGroup(j, brushValue);
	}
	function key(e: KeyboardEvent, j: number) {
		if (e.key !== 'Enter' && e.key !== ' ') return;
		e.preventDefault();
		setGroup(j, brushValue);
	}

	// Algorithm: the stream, then one more state for the global step
	const stepper = new Stepper();
	$effect(() => () => stepper.pause());
	let run = $state.raw<{ X: number[][]; t: number; k: number; path: BirchStep[] } | null>(null);
	const active = $derived(
		run && run.X === X && run.t === settings.threshold && run.k === groups ? run : null
	);
	$effect(() => {
		if (run && !active) stepper.pause();
	});
	function runAlgo() {
		const path = birchPath(X, {
			threshold: settings.threshold,
			branchingFactor: BIRCH_BRANCHING
		});
		run = { X, t: settings.threshold, k: groups, path };
		stepper.interval = Math.max(15, Math.round(6000 / path.length));
		stepper.load(path.length + 1);
	}
	const step = $derived(
		active && stepper.index < active.path.length ? active.path[stepper.index] : null
	);
	const streaming = $derived(mode === 'model' && !!step);

	/** What the plot shows: circles with a colour each, and point labels. */
	const circles = $derived.by(() => {
		if (streaming && step)
			return step.summaries.map((s) => ({
				centre: s.centre,
				radius: s.radius,
				n: s.n,
				group: -2,
				latest: s.id === step.event?.entry
			}));
		const g = mode === 'manual' ? yourGroups : algo.centreLabels;
		return summaries.map((s, j) => ({ ...s, group: g[j], latest: false }));
	});
	const shownLabels = $derived(
		mode === 'manual' ? (paintedCount ? yourLabels : null) : streaming ? null : algo.labels
	);
	const pointClass = (i: number) => {
		if (streaming && step) return i >= step.count ? 'faded' : '';
		if (mode === 'manual' && paintedCount) return yourLabels[i] < 0 ? 'unassigned' : '';
		return '';
	};
	const circleColour = (g: number) => (g === -2 ? 'var(--series-1)' : clusterColor(g));

	const r2 = (v: number) => (Number.isFinite(v) ? fmt(lang, v, 2) : '–');
	const phase = $derived.by(() => {
		if (!active) return L.idle;
		const n = X.length;
		if (!step)
			return summaries.length < groups
				? L.fewer
				: fill(L.global, { s: summaries.length, k: groups });
		const ev = step.event;
		if (!ev) return L.start;
		let s =
			ev.nearest < 0
				? fill(L.first, { n })
				: fill(ev.action === 'absorb' ? L.absorb : L.open, {
						i: step.count,
						n,
						r: r2(ev.radiusIfMerged)
					});
		if (ev.grew) s += fill(L.grew, { h: step.height });
		else if (ev.split.length) s += fill(L.split, { b: BIRCH_BRANCHING });
		return s;
	});
	const metric = $derived(V[algoScore.kind]);
	const describe = (j: number) =>
		fill(L.summary, {
			i: j + 1,
			n: summaries[j].n,
			r: r2(summaries[j].radius),
			g: yourGroups[j] >= 0 ? fill(L.brushName, { g: yourGroups[j] + 1 }) : L.ungrouped
		});
</script>

<svelte:window onpointerup={() => (painting = false)} onpointercancel={() => (painting = false)} />

<ViewLayout bind:mode {lang}>
	{#snippet controls()}
		{#if mode === 'manual'}
			<div class="field">
				<span class="label" id="birch-brush">{L.brush}</span>
				<div class="swatches" role="group" aria-labelledby="birch-brush">
					{#each Array.from({ length: groups }, (_, i) => i) as g (g)}
						<button
							type="button"
							class="swatch"
							aria-pressed={brushValue === g}
							aria-label={fill(L.brushName, { g: g + 1 })}
							style="--c: {clusterColor(g)}"
							onclick={() => (brush = g)}>{g + 1}</button
						>
					{/each}
					<button
						type="button"
						class="swatch erase"
						aria-pressed={brushValue === -1}
						aria-label={L.erase}
						onclick={() => (brush = -1)}>–</button
					>
				</div>
			</div>
			<div class="buttons">
				<Button onclick={copyBirch}>{L.copy}</Button>
				<Button onclick={clear} disabled={!paintedCount}>{L.clear}</Button>
			</div>
		{:else}
			<div class="buttons">
				<Button variant="primary" onclick={runAlgo}>{L.run}</Button>
			</div>
		{/if}
	{/snippet}
	{#snippet status()}
		{#if mode === 'model'}
			{#if active}<PlayControls {stepper} />{/if}
			<p class="phase" role="status">{phase}</p>
		{/if}
	{/snippet}
	{#snippet plot()}
		<ClusterPlot {X} labels={shownLabels} label={L.chart} {pointClass}>
			{#snippet under({ x, y })}
				{#each circles as c, j (j)}
					<circle
						class="disc"
						class:none={c.group === -1}
						class:latest={c.latest}
						cx={x(c.centre[0])}
						cy={y(c.centre[1])}
						r={Math.max(dataRadius(c.radius, x), 2.5)}
						style="--c: {circleColour(c.group)}"
					/>
				{/each}
			{/snippet}
			{#snippet over(sc)}
				{@const { x, y } = sc}
				{#each circles as c, j (j)}
					<path
						class="centre"
						d="M{x(c.centre[0]) - 4},{y(c.centre[1])}h8M{x(c.centre[0])},{y(c.centre[1]) - 4}v8"
					/>
				{/each}
				{#if mode === 'manual'}
					<rect
						class="paint"
						width={sc.innerWidth}
						height={sc.innerHeight}
						role="presentation"
						onpointerdown={(e) => down(e, sc)}
						onpointermove={(e) => move(e, sc)}
					/>
					{#each summaries as s, j (j)}
						<g
							class="act"
							role="button"
							tabindex="0"
							aria-label={describe(j)}
							onkeydown={(e) => key(e, j)}
						>
							<circle
								class="focus"
								cx={x(s.centre[0])}
								cy={y(s.centre[1])}
								r={Math.max(dataRadius(s.radius, x), 2.5) + 4}
							/>
						</g>
					{/each}
				{/if}
			{/snippet}
		</ClusterPlot>
		{#if mode === 'manual'}
			<p class="hint">{L.hint}</p>
		{/if}
	{/snippet}
	{#snippet readout()}
		<Scoreboard
			{metric}
			higherIsBetter
			yours={yourScore?.value ?? 0}
			best={algoScore.value}
			bestLabel={L.algorithm}
			matchedText={mode === 'model' ? '' : undefined}
			format={r2}
		/>
		<ScoreNote kind={algoScore.kind} {lang} />
		{#if mode === 'manual'}
			<p class="note strong">{fill(L.painted, { p: paintedCount, s: summaries.length })}</p>
		{/if}
		<p class="note">
			{fill(L.memory, {
				n: X.length,
				s: summaries.length,
				c: summaries.length * 4,
				p: X.length * 2,
				h: algo.height
			})}
		</p>
	{/snippet}
</ViewLayout>

<style>
	.field {
		display: grid;
		gap: 0.25rem;
		justify-items: start;
	}
	.label {
		font-size: 0.9rem;
		color: var(--ink-2);
	}
	.swatches {
		display: flex;
		flex-wrap: wrap;
		gap: 0.3rem;
	}
	.swatch {
		min-width: 2rem;
		height: 2rem;
		border-radius: 999px;
		border: 2px solid var(--border);
		background: color-mix(in srgb, var(--c) 30%, var(--surface));
		color: var(--ink);
		font: inherit;
		font-weight: 700;
		cursor: pointer;
	}
	.swatch.erase {
		background: var(--surface);
	}
	.swatch[aria-pressed='true'] {
		border-color: var(--ink);
		box-shadow: 0 0 0 2px var(--surface) inset;
	}
	.swatch:focus-visible {
		outline: 2px solid var(--accent);
		outline-offset: 2px;
	}
	.disc {
		fill: color-mix(in srgb, var(--c) 16%, transparent);
		stroke: var(--c);
		stroke-width: 1.5;
		pointer-events: none;
	}
	.disc.none {
		fill: none;
		stroke: var(--ink-2);
		stroke-dasharray: 3 3;
	}
	.disc.latest {
		stroke: var(--ink);
		stroke-width: 2.5;
	}
	.centre {
		stroke: var(--ink);
		stroke-width: 1.2;
		pointer-events: none;
	}
	.paint {
		fill: transparent;
		cursor: pointer;
		touch-action: none;
	}
	.act {
		outline: none;
		pointer-events: none;
	}
	.focus {
		fill: none;
	}
	.act:focus-visible .focus {
		stroke: var(--accent);
		stroke-width: 2.5;
	}
</style>

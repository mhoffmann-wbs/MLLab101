<script lang="ts">
	import { untrack } from 'svelte';
	import { scaleLinear, polygonHull } from 'd3';
	import { currentLang, fmt, t } from '#lib/i18n/index.ts';
	import {
		clusterDistance,
		cutAtHeight,
		labelsAfter,
		linkage,
		type Linkage,
		type Merge
	} from '#lib/ml/hierarchical.ts';
	import { villages, VILLAGE_BOUNDS } from '#lib/data/clusters.ts';
	import Chart from '#lib/viz/Chart.svelte';
	import AxisX from '#lib/viz/AxisX.svelte';
	import AxisY from '#lib/viz/AxisY.svelte';
	import Dendrogram from '#lib/viz/Dendrogram.svelte';
	import Button from '#lib/ui/Button.svelte';
	import SegmentedControl from '#lib/ui/SegmentedControl.svelte';
	import Scoreboard from '#lib/ui/Scoreboard.svelte';
	import PlayControls from '#lib/ui/PlayControls.svelte';
	import { Stepper } from '#lib/ui/stepper.svelte.ts';
	import PythonPanel from '#lib/python/PythonPanel.svelte';
	import { python } from './python.ts';
	import Settlements from './Settlements.svelte';

	const text = {
		en: {
			linkage: 'Linkage',
			single: 'Single',
			complete: 'Complete',
			average: 'Average',
			ward: 'Ward',
			hint: 'Click a village, then another one, to merge their two groups. With the keyboard: Tab to a village, Enter or Space to select it.',
			selected: 'Selected: {c}. Now pick another group to merge it with.',
			undo: 'Undo last merge',
			ok: 'Merge {n}: {a} + {b} at distance {d}. That is the closest pair under {link} linkage.',
			bad: 'Merge {n}: {a} + {b} at distance {d}. Not the closest pair: {ca} + {cb} were closer, at {cd}.',
			done: 'Everything is in one group. The tree on the right is the history of your merges.',
			metric: 'Merges of the closest pair',
			tally: '{k} of {m} merges took the closest pair.',
			noMerges: 'No merges yet.',
			yourMerges: 'Your merges',
			closest: 'closest pair',
			notClosest: 'not the closest pair',
			algStart: 'Press the button to start with every village on its own.',
			algStep: 'Merge {n} of {m}: {a} + {b} at distance {d}.',
			algStep0: 'Every village is its own group.',
			cutInfo: 'Cut at {h}: {k} clusters.',
			cutHint:
				'Drag the dashed cut line, or move its handle with the arrow keys, to choose the clusters.',
			cutLabel: 'Cut height',
			map: 'Map of twelve villages, A to L, coloured by group.',
			tree: 'Dendrogram: the merges made so far, with merge distance on the vertical axis.',
			village: 'Village {n}, in the group {c}',
			km: 'km',
			distance: 'Merge distance',
			again: 'Run again',
			all: 'all',
			exVillages: 'Twelve villages',
			exSettlements: 'Three settlements',
			scenarioVillages: 'Twelve villages on a map, few enough to merge by hand.',
			scenarioSettlements:
				'Forty houses: a long village along a river, a town, a hamlet and two lone farms. Which linkage finds the three settlements?'
		},
		de: {
			linkage: 'Linkage',
			single: 'Single',
			complete: 'Complete',
			average: 'Average',
			ward: 'Ward',
			hint: 'Klick auf ein Dorf und dann auf ein weiteres, um ihre beiden Gruppen zu verschmelzen. Mit der Tastatur: Tab zu einem Dorf, Enter oder Leertaste wählt es aus.',
			selected: 'Ausgewählt: {c}. Wähle jetzt eine weitere Gruppe, um sie damit zu verschmelzen.',
			undo: 'Letzte Verschmelzung zurücknehmen',
			ok: 'Verschmelzung {n}: {a} + {b} bei Abstand {d}. Das ist das nächste Paar beim {link}-Linkage.',
			bad: 'Verschmelzung {n}: {a} + {b} bei Abstand {d}. Nicht das nächste Paar: {ca} + {cb} waren näher, bei {cd}.',
			done: 'Alles ist in einer Gruppe. Der Baum rechts ist die Geschichte deiner Verschmelzungen.',
			metric: 'Verschmelzungen des nächsten Paars',
			tally: '{k} von {m} Verschmelzungen nahmen das nächste Paar.',
			noMerges: 'Noch keine Verschmelzung.',
			yourMerges: 'Deine Verschmelzungen',
			closest: 'nächstes Paar',
			notClosest: 'nicht das nächste Paar',
			algStart: 'Drück den Knopf, um zu starten: Jedes Dorf ist zuerst allein.',
			algStep: 'Verschmelzung {n} von {m}: {a} + {b} bei Abstand {d}.',
			algStep0: 'Jedes Dorf ist eine eigene Gruppe.',
			cutInfo: 'Schnitt bei {h}: {k} Cluster.',
			cutHint:
				'Zieh die gestrichelte Schnittlinie oder bewege ihren Griff mit den Pfeiltasten, um die Cluster zu wählen.',
			cutLabel: 'Schnitthöhe',
			map: 'Karte mit zwölf Dörfern, A bis L, nach Gruppen eingefärbt.',
			tree: 'Dendrogramm: die bisherigen Verschmelzungen, der Verschmelzungsabstand steht auf der senkrechten Achse.',
			village: 'Dorf {n}, in der Gruppe {c}',
			km: 'km',
			distance: 'Verschmelzungsabstand',
			again: 'Neu abspielen',
			all: 'alle',
			exVillages: 'Zwölf Dörfer',
			exSettlements: 'Drei Siedlungen',
			scenarioVillages:
				'Zwölf Dörfer auf einer Karte, wenige genug, um sie von Hand zu verschmelzen.',
			scenarioSettlements:
				'Vierzig Häuser: ein langes Dorf entlang eines Flusses, eine Stadt, ein Weiler und zwei einzelne Höfe. Welches Linkage findet die drei Siedlungen?'
		}
	};

	const lang = $derived(currentLang());
	const L = $derived(text[lang]);
	const fill = (s: string, vars: Record<string, string | number>) =>
		s.replace(/\{(\w+)\}/g, (_, k) => String(vars[k]));

	const n = villages.length;
	const names = villages.map((v) => v.name);
	const X = villages.map((v) => [v.x, v.y]);
	const PALETTE = [1, 2, 3, 4, 5, 6, 7, 8].map((i) => `var(--series-${i})`);
	const METHODS: Linkage[] = ['single', 'complete', 'average', 'ward'];

	type Example = 'villages' | 'settlements';
	let example = $state<Example>('villages');
	let settlementsCode = $state('');
	const exampleOptions = $derived([
		{ value: 'villages' as const, label: L.exVillages },
		{ value: 'settlements' as const, label: L.exSettlements }
	]);
	function setExample(next: Example) {
		if (next === example) return;
		example = next;
		reset();
	}

	let mode = $state<'manual' | 'model'>('manual');
	let method = $state<Linkage>('average');
	/** Your merges as pairs of cluster ids (a new cluster gets the id n + its index). */
	let picks = $state<[number, number][]>([]);
	let selected = $state<number | null>(null);
	let cutOverride = $state<number | null>(null);
	const stepper = new Stepper({ interval: 600 });

	const label = (members: number[]) => {
		const s = [...members].sort((a, b) => a - b).map((i) => names[i]);
		return s.length === 1 ? s[0] : `{${s.join(', ')}}`;
	};

	/** Your merges replayed under the current linkage: distance, and whether it was the closest pair. */
	const you = $derived.by(() => {
		// eslint-disable-next-line svelte/prefer-svelte-reactivity -- local, not reactive state
		const members = new Map<number, number[]>(X.map((_, i) => [i, [i]]));
		const steps: {
			merge: Merge;
			ok: boolean;
			a: string;
			b: string;
			ca: string;
			cb: string;
			cd: number;
		}[] = [];
		picks.forEach(([p, q], idx) => {
			const a = Math.min(p, q);
			const b = Math.max(p, q);
			const ids = [...members.keys()].sort((u, v) => u - v);
			let best = { u: ids[0], v: ids[1], d: Infinity };
			for (let i = 0; i < ids.length; i++)
				for (let j = i + 1; j < ids.length; j++) {
					const d = clusterDistance(X, members.get(ids[i])!, members.get(ids[j])!, method);
					if (d < best.d - 1e-12) best = { u: ids[i], v: ids[j], d };
				}
			const A = members.get(a)!;
			const B = members.get(b)!;
			const d = clusterDistance(X, A, B, method);
			steps.push({
				merge: { a, b, distance: d, size: A.length + B.length },
				ok: d <= best.d + 1e-9,
				a: label(A),
				b: label(B),
				ca: label(members.get(best.u)!),
				cb: label(members.get(best.v)!),
				cd: best.d
			});
			members.delete(a);
			members.delete(b);
			members.set(n + idx, [...A, ...B]);
		});
		const clusterOf = new Array<number>(n);
		for (const [id, ms] of members) for (const i of ms) clusterOf[i] = id;
		return { steps, members, clusterOf };
	});
	const youMerges = $derived(you.steps.map((s) => s.merge));
	const youLabels = $derived(labelsAfter(youMerges, n, youMerges.length));
	const correct = $derived(you.steps.filter((s) => s.ok).length);
	const last = $derived(you.steps.at(-1));

	const merges = $derived(linkage(X, method));
	const step = $derived(stepper.length ? stepper.index : 0);
	const atEnd = $derived(stepper.length > 0 && stepper.atEnd);
	const cutDefault = $derived((merges[n - 4].distance + merges[n - 3].distance) / 2);
	const cut = $derived(cutOverride ?? cutDefault);
	const cutLabels = $derived(cutAtHeight(merges, n, cut));
	const cutK = $derived(new Set(cutLabels).size);
	const stepLabels = $derived(labelsAfter(merges, n, step));

	const yMax = $derived(
		Math.max(merges[n - 2].distance, ...youMerges.map((m) => m.distance)) * 1.06
	);

	const showCut = $derived(mode === 'model' && atEnd);
	const labels = $derived(mode === 'manual' ? youLabels : showCut ? cutLabels : stepLabels);
	const treeMerges = $derived(mode === 'manual' ? youMerges : merges.slice(0, step));
	const treeHighlight = $derived(
		mode === 'manual' ? youMerges.length - 1 : step > 0 && !showCut ? step - 1 : undefined
	);

	const leafOf = (id: number, ms: Merge[]): number => (id < n ? id : leafOf(ms[id - n].a, ms));
	/** Label of the group to emphasise on the map: the selected one (You) or the newest merge (Algorithm). */
	const emphasis = $derived.by(() => {
		if (mode === 'manual') return selected === null ? null : youLabels[leafOf(selected, youMerges)];
		if (showCut) return null;
		return step > 0 ? stepLabels[leafOf(n + step - 1, merges)] : null;
	});

	const groups = $derived.by(() => {
		// eslint-disable-next-line svelte/prefer-svelte-reactivity -- local, not reactive state
		const g = new Map<number, number[]>();
		labels.forEach((l, i) => g.set(l, [...(g.get(l) ?? []), i]));
		return [...g.entries()].map(([id, members]) => ({ id, members }));
	});
	/** Cut colours follow the dendrogram's cluster numbers; otherwise a group keeps the colour of its first village. */
	const colorOf = (g: { id: number; members: number[] }) =>
		showCut
			? PALETTE[g.id % PALETTE.length]
			: g.members.length > 1
				? PALETTE[g.members[0] % PALETTE.length]
				: 'var(--ink-2)';

	$effect(() => () => stepper.pause());
	$effect(() => {
		void method;
		untrack(() => {
			cutOverride = null;
			if (stepper.length) stepper.load(n);
		});
	});

	function clickVillage(i: number) {
		if (mode !== 'manual') return;
		const id = you.clusterOf[i];
		if (selected === null) selected = id;
		else if (selected === id) selected = null;
		else {
			picks = [...picks, [selected, id]];
			selected = null;
		}
	}
	function keyVillage(e: KeyboardEvent, i: number) {
		if (e.key === 'Enter' || e.key === ' ') {
			e.preventDefault();
			clickVillage(i);
		}
	}
	function undo() {
		picks = picks.slice(0, -1);
		selected = null;
	}
	function reset() {
		stepper.pause();
		stepper.load(0, { play: false });
		picks = [];
		selected = null;
		cutOverride = null;
	}
	function run() {
		cutOverride = null;
		stepper.load(n);
	}

	/** Blob around a group: its convex hull, drawn with a thick rounded stroke. */
	function blob(members: number[], x: (v: number) => number, y: (v: number) => number): string {
		const pts = members.map((i) => [x(villages[i].x), y(villages[i].y)] as [number, number]);
		const hull = polygonHull(pts) ?? pts;
		return 'M' + hull.map(([px, py]) => `${px.toFixed(1)},${py.toFixed(1)}`).join('L') + 'Z';
	}

	let mapWidth = $state(0);
	let treeWidth = $state(0);
	const mapHeight = $derived(Math.round(Math.min(Math.max(mapWidth * 0.95, 300), 440)));
	const methodLabel = $derived(L[method]);

	const modeOptions = $derived([
		{ value: 'manual' as const, label: t(lang, 'fit.manual') },
		{ value: 'model' as const, label: t(lang, 'fit.model') }
	]);
	const methodOptions = $derived(METHODS.map((m) => ({ value: m, label: L[m] })));
	const pct = (v: number) => `${fmt(lang, v * 100, 0)} %`;
	const dist = (v: number) => fmt(lang, v, 2);

	const message = $derived.by(() => {
		if (mode === 'manual') {
			if (selected !== null) return fill(L.selected, { c: label(you.members.get(selected)!) });
			if (!last) return L.hint;
			if (you.members.size === 1) return L.done;
			return L.hint;
		}
		if (!stepper.length) return L.algStart;
		if (step === 0) return L.algStep0;
		const m = merges[step - 1];
		const members = (id: number): number[] =>
			id < n ? [id] : [...members(merges[id - n].a), ...members(merges[id - n].b)];
		return fill(L.algStep, {
			n: step,
			m: n - 1,
			a: label(members(m.a)),
			b: label(members(m.b)),
			d: dist(m.distance)
		});
	});

	const pythonCode = $derived(
		python({
			names,
			points: villages.map((v) => [v.x, v.y]),
			method,
			k: cutK,
			cut
		})
	);
</script>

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
		<p class="note scenario">
			{example === 'settlements' ? L.scenarioSettlements : L.scenarioVillages}
		</p>
	</div>
	{#if example === 'settlements'}
		<Settlements bind:code={settlementsCode} />
	{:else}
		<div class="controls">
			<div class="field">
				<span class="label">{L.linkage}</span>
				<SegmentedControl label={L.linkage} options={methodOptions} bind:value={method} />
			</div>
			<div class="field">
				<span class="label">{t(lang, 'fit.mode')}</span>
				<SegmentedControl label={t(lang, 'fit.mode')} options={modeOptions} bind:value={mode} />
			</div>
		</div>

		<div class="buttons">
			{#if mode === 'manual'}
				<Button onclick={undo} disabled={picks.length === 0}>{L.undo}</Button>
			{:else}
				<Button variant="primary" onclick={run}
					>{stepper.length ? L.again : t(lang, 'fit.run')}</Button
				>
			{/if}
			<Button onclick={reset}>{t(lang, 'controls.reset')}</Button>
		</div>
		{#if mode === 'model'}<PlayControls {stepper} />{/if}

		<p class="msg">
			{message}
		</p>

		{#if mode === 'manual' && last}
			<p class="msg" class:warn={!last.ok}>
				{fill(last.ok ? L.ok : L.bad, {
					n: you.steps.length,
					a: last.a,
					b: last.b,
					d: dist(last.merge.distance),
					link: methodLabel,
					ca: last.ca,
					cb: last.cb,
					cd: dist(last.cd)
				})}
			</p>
		{/if}

		<div class="main">
			<div class="plot" bind:clientWidth={mapWidth}>
				<Chart label={L.map} height={mapHeight}>
					{#snippet children({ innerWidth, innerHeight })}
						{@const x = scaleLinear().domain(VILLAGE_BOUNDS[0]).range([0, innerWidth])}
						{@const y = scaleLinear().domain(VILLAGE_BOUNDS[1]).range([innerHeight, 0])}
						<AxisY scale={y} {innerWidth} label={L.km} grid ticks={5} />
						<AxisX scale={x} {innerHeight} label={L.km} ticks={5} />
						{#each groups as g (g.id)}
							{@const c = colorOf(g)}
							{@const hl = emphasis === g.id}
							{#if g.members.length > 1}
								<path class="blob" class:hl d={blob(g.members, x, y)} style:--c={c} />
							{:else if hl}
								<circle
									class="ring"
									cx={x(villages[g.members[0]].x)}
									cy={y(villages[g.members[0]].y)}
									r="13"
								/>
							{/if}
						{/each}
						{#each villages as v, i (i)}
							{@const c = colorOf(groups.find((g) => g.id === labels[i])!)}
							{#if mode === 'manual'}
								<g
									class="village act"
									role="button"
									tabindex="0"
									aria-pressed={selected === you.clusterOf[i]}
									aria-label={fill(L.village, {
										n: v.name,
										c: label(you.members.get(you.clusterOf[i])!)
									})}
									onclick={() => clickVillage(i)}
									onkeydown={(e) => keyVillage(e, i)}
								>
									<circle class="hit" cx={x(v.x)} cy={y(v.y)} r="15" />
									<circle class="focus" cx={x(v.x)} cy={y(v.y)} r="11" />
									<circle class="pt" cx={x(v.x)} cy={y(v.y)} r="6" fill={c} />
									<text class="name" x={x(v.x) + 9} y={y(v.y) - 8}>{v.name}</text>
								</g>
							{:else}
								<g class="village">
									<circle class="pt" cx={x(v.x)} cy={y(v.y)} r="6" fill={c} />
									<text class="name" x={x(v.x) + 9} y={y(v.y) - 8}>{v.name}</text>
								</g>
							{/if}
						{/each}
					{/snippet}
				</Chart>
			</div>

			<div class="plot" bind:clientWidth={treeWidth}>
				<Chart
					label={L.tree}
					height={mapHeight}
					margin={{ top: 12, right: 16, bottom: 36, left: 48 }}
				>
					{#snippet children({ innerWidth, innerHeight })}
						{@const x = scaleLinear()
							.domain([-0.5, n - 0.5])
							.range([0, innerWidth])}
						{@const y = scaleLinear().domain([0, yMax]).range([innerHeight, 0]).nice()}
						<AxisY scale={y} {innerWidth} label={L.distance} grid ticks={5} />
						<Dendrogram
							merges={treeMerges}
							{n}
							xScale={x}
							yScale={y}
							{innerWidth}
							{innerHeight}
							leafLabels={names}
							colors={PALETTE}
							cut={showCut ? cut : undefined}
							oncut={showCut ? (h) => (cutOverride = h) : undefined}
							cutLabel={L.cutLabel}
							highlight={treeHighlight}
						/>
					{/snippet}
				</Chart>
			</div>
		</div>

		{#if mode === 'manual' || showCut}
			<div class="readout">
				{#if mode === 'manual'}
					{#if you.steps.length}
						<Scoreboard
							metric={L.metric}
							yours={correct / you.steps.length}
							best={1}
							bestLabel={t(lang, 'fit.model')}
							format={pct}
							higherIsBetter
							showGap={false}
						/>
						<p class="note">{fill(L.tally, { k: correct, m: you.steps.length })}</p>
						<h3>{L.yourMerges}</h3>
						<ol class="list">
							{#each you.steps as s, i (i)}
								<li>
									{s.a} + {s.b}, {dist(s.merge.distance)}
									<span class="tag" class:warn={!s.ok}>{s.ok ? L.closest : L.notClosest}</span>
								</li>
							{/each}
						</ol>
					{:else}
						<p class="note">{L.noMerges}</p>
					{/if}
				{:else if showCut}
					<p class="msg">{fill(L.cutInfo, { h: dist(cut), k: cutK })}</p>
					<p class="note">{L.cutHint}</p>
				{/if}
			</div>
		{/if}
	{/if}
</div>

<PythonPanel code={example === 'settlements' ? settlementsCode : pythonCode} />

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
		display: flex;
		flex-wrap: wrap;
		gap: 0.75rem 2rem;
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
	.msg {
		margin: 0;
		min-height: 2.6em;
		font-size: 0.95rem;
	}
	.msg.warn {
		color: var(--series-2-ink);
	}
	.main {
		display: grid;
		grid-template-columns: minmax(0, 1fr) minmax(0, 1fr);
		gap: 1rem 1.5rem;
		align-items: start;
	}
	.plot {
		min-width: 0;
	}
	.readout {
		background: var(--surface-2);
		border-radius: 8px;
		padding: 0.8rem 1rem;
		display: grid;
		gap: 0.5rem;
	}
	.readout h3 {
		margin: 0.5rem 0 0;
		font-size: 0.95rem;
	}
	.note {
		font-size: 0.85rem;
		color: var(--ink-2);
		margin: 0;
	}
	.list {
		margin: 0;
		padding-left: 1.4rem;
		font-size: 0.85rem;
		columns: 2 14rem;
	}
	.tag {
		color: var(--ink-2);
		font-size: 0.8rem;
	}
	.tag.warn {
		color: var(--series-2-ink);
	}
	.blob {
		fill: color-mix(in srgb, var(--c) 18%, transparent);
		stroke: color-mix(in srgb, var(--c) 28%, transparent);
		stroke-width: 22;
		stroke-linejoin: round;
	}
	.blob.hl {
		fill: color-mix(in srgb, var(--c) 32%, transparent);
		stroke: color-mix(in srgb, var(--c) 48%, transparent);
	}
	.ring {
		fill: color-mix(in srgb, var(--ink) 12%, transparent);
		stroke: var(--ink);
		stroke-width: 1.5;
		stroke-dasharray: 3 3;
	}
	.pt {
		stroke: var(--surface);
		stroke-width: 1.5;
	}
	.name {
		font-size: 12px;
		font-weight: 600;
		fill: var(--ink);
		pointer-events: none;
	}
	.hit {
		fill: transparent;
	}
	.focus {
		fill: none;
	}
	.act {
		cursor: pointer;
		outline: none;
	}
	.act:focus-visible .focus {
		stroke: var(--ink);
		stroke-width: 2.5;
	}
	.act:hover .pt {
		stroke: var(--ink);
	}
	@media (max-width: 720px) {
		.main {
			grid-template-columns: minmax(0, 1fr);
		}
	}
</style>

<!--
	Section "Top down" of the hierarchical-clustering module: divisive clustering of 40 houses,
	in two examples (three settlements; two towns joined by a road). In You mode you drag a cutting line (two handles) into a group: the
	group it reaches into is split by the line's extension; in Algorithm mode bisecting K-Means splits the group with the largest spread by its
	best 2-means split, step by step. The tree on the right draws every group not split yet as a
	block whose height is its spread, so the algorithm always splits the tallest block.
-->
<script lang="ts">
	import { scaleLinear, polygonHull } from 'd3';
	import { currentLang, fmt, t } from '#lib/i18n/index.ts';
	import {
		bisect,
		bisectingKMeans,
		centre,
		firstSplits,
		leafGroups,
		rootTree,
		segmentReaches,
		splitByLine,
		spread,
		totalSpread,
		treeLabels,
		withoutLastSplit,
		withSplit,
		type DivisiveTree
	} from '#lib/ml/bisecting.ts';
	import { adjustedRandIndex } from '#lib/ml/kmeans.ts';
	import { cutTree, linkage, type Linkage } from '#lib/ml/hierarchical.ts';
	import {
		roadHouses,
		roadTownOf,
		ROAD_BOUNDS,
		settlementHouses,
		settlementOf,
		SETTLEMENT_BOUNDS,
		type Point2
	} from '#lib/data/clusters.ts';
	import Chart from '#lib/viz/Chart.svelte';
	import AxisX from '#lib/viz/AxisX.svelte';
	import AxisY from '#lib/viz/AxisY.svelte';
	import DraggablePoints, { type Point } from '#lib/viz/DraggablePoints.svelte';
	import Button from '#lib/ui/Button.svelte';
	import SegmentedControl from '#lib/ui/SegmentedControl.svelte';
	import Scoreboard from '#lib/ui/Scoreboard.svelte';
	import PlayControls from '#lib/ui/PlayControls.svelte';
	import { Stepper } from '#lib/ui/stepper.svelte.ts';
	import PythonPanel from '#lib/python/PythonPanel.svelte';
	import { pythonTopDown } from './python.ts';

	const text = {
		en: {
			hint: 'Drag the two round handles (or move them with the arrow keys) so that your cutting line reaches into the group you want to split, then press Split. The line splits that group along its extension. Up to {max} groups.',
			split: 'Split the group',
			undo: 'Undo',
			run: 'Split top-down',
			again: 'Run again',
			algStart:
				'Press the button: bisecting K-Means starts with all 40 houses in one group and splits one group per step.',
			algStep0: 'One group: all 40 houses, spread {v} km².',
			algStep:
				'Split {s}: the group with the largest spread ({m} houses, {v} km²) is cut along its best line. The spread drops by {d} km² to {t} km² in total.',
			metric: 'Spread left inside the groups (km², lower is better)',
			bestLabel: 'Bisecting K-Means, {k} groups',
			one: '1 group',
			many: '{k} groups',
			matched: 'You matched bisecting K-Means.',
			beat: 'You beat bisecting K-Means: it cannot take back an earlier split.',
			preview:
				'Your line splits a group of {m} houses (spread {v} km²) into {a} and {b} houses and lowers its spread by {d} km². The best line for this group lowers it by {best} km².',
			noGroup:
				'Your line does not reach into any group: move it across the group you want to split.',
			twoGroups:
				'Your line reaches into {c} groups: shorten it or move it so that it reaches into just one.',
			full: '{max} groups: that is enough here. Undo a split to try another one.',
			state: '{g}, spread {t} km², agreement with {truth} (adjusted Rand index) {a}.',
			truthSettlements: 'the three settlements',
			truthRoad: 'the two towns',
			exSettlements: 'Three settlements',
			exRoad: 'Two towns and a road',
			scenarioSettlements:
				'The 40 houses from above: a village along a river, a town, a hamlet and two lone farms.',
			scenarioRoad:
				'Two towns of 16 houses, joined by a road with 8 houses; each road house belongs to the nearer town.',
			compare: 'Compare with',
			single: 'Single',
			complete: 'Complete',
			average: 'Average',
			groups: 'Groups',
			metricAlg: 'Spread left inside the groups (km², lower is better)',
			ward: 'Ward',
			bottomUp: '{l} linkage (bottom up)',
			topDown: 'Bisecting K-Means (top down)',
			compareState: '{l} linkage cut into {g}: spread {t} km², agreement {a}.',
			map: 'Map of the 40 houses, coloured by group, with your split line through two draggable handles.',
			mapAlg: 'Map of the 40 houses, coloured by group, with the line of the latest split.',
			tree: 'Tree of the splits: every group not split yet is a block whose height is its spread and whose width is its number of houses; a split joins two blocks at the height of the group it split.',
			handle: 'Line handle at {x}, {y} km',
			km: 'km',
			spread: 'Spread (km²)',
			pythonLabel: 'Python code: top-down clustering'
		},
		de: {
			hint: 'Zieh die beiden runden Griffe (oder bewege sie mit den Pfeiltasten) so, dass deine Schnittlinie in die Gruppe reicht, die du teilen willst, und drück dann auf Teilen. Die Linie teilt diese Gruppe entlang ihrer Verlängerung. Bis zu {max} Gruppen.',
			split: 'Gruppe teilen',
			undo: 'Rückgängig',
			run: 'Von oben teilen',
			again: 'Neu abspielen',
			algStart:
				'Drück den Knopf: Bisecting K-Means beginnt mit allen 40 Häusern in einer Gruppe und teilt pro Schritt eine Gruppe.',
			algStep0: 'Eine Gruppe: alle 40 Häuser, Streuung {v} km².',
			algStep:
				'Teilung {s}: Die Gruppe mit der größten Streuung ({m} Häuser, {v} km²) wird entlang ihrer besten Linie geteilt. Die Streuung sinkt um {d} km² auf insgesamt {t} km².',
			metric: 'Streuung, die in den Gruppen bleibt (km², weniger ist besser)',
			bestLabel: 'Bisecting K-Means, {k} Gruppen',
			one: '1 Gruppe',
			many: '{k} Gruppen',
			matched: 'Du hast Bisecting K-Means eingeholt.',
			beat: 'Du schlägst Bisecting K-Means: Es kann keine frühere Teilung zurücknehmen.',
			preview:
				'Deine Linie teilt eine Gruppe aus {m} Häusern (Streuung {v} km²) in {a} und {b} Häuser und senkt ihre Streuung um {d} km². Die beste Linie für diese Gruppe senkt sie um {best} km².',
			noGroup:
				'Deine Linie reicht in keine Gruppe: Schieb sie über die Gruppe, die du teilen willst.',
			twoGroups:
				'Deine Linie reicht in {c} Gruppen: Kürze oder verschieb sie, bis sie nur in eine reicht.',
			full: '{max} Gruppen: Das reicht hier. Nimm eine Teilung zurück, um eine andere zu versuchen.',
			state: '{g}, Streuung {t} km², Übereinstimmung mit {truth} (adjustierter Rand-Index) {a}.',
			truthSettlements: 'den drei Siedlungen',
			truthRoad: 'den zwei Städten',
			exSettlements: 'Drei Siedlungen',
			exRoad: 'Zwei Städte und eine Straße',
			scenarioSettlements:
				'Die 40 Häuser von oben: ein Dorf entlang eines Flusses, eine Stadt, ein Weiler und zwei einzelne Höfe.',
			scenarioRoad:
				'Zwei Städte mit je 16 Häusern, verbunden durch eine Straße mit 8 Häusern; jedes Haus an der Straße gehört zur näheren Stadt.',
			compare: 'Vergleiche mit',
			single: 'Single',
			complete: 'Complete',
			average: 'Average',
			groups: 'Gruppen',
			metricAlg: 'Streuung, die in den Gruppen bleibt (km², weniger ist besser)',
			ward: 'Ward',
			bottomUp: '{l}-Linkage (von unten)',
			topDown: 'Bisecting K-Means (von oben)',
			compareState: '{l}-Linkage, in {g} geschnitten: Streuung {t} km², Übereinstimmung {a}.',
			map: 'Karte der 40 Häuser, nach Gruppen eingefärbt, mit deiner Teilungslinie durch zwei verschiebbare Griffe.',
			mapAlg: 'Karte der 40 Häuser, nach Gruppen eingefärbt, mit der Linie der letzten Teilung.',
			tree: 'Baum der Teilungen: Jede noch nicht geteilte Gruppe ist ein Block, so hoch wie ihre Streuung und so breit wie ihre Zahl an Häusern; eine Teilung verbindet zwei Blöcke auf der Höhe der Gruppe, die sie geteilt hat.',
			handle: 'Griff der Linie bei {x}, {y} km',
			km: 'km',
			spread: 'Streuung (km²)',
			pythonLabel: 'Python-Code: Clustering von oben'
		}
	};

	const lang = $derived(currentLang());
	const L = $derived(text[lang]);
	const fill = (s: string, vars: Record<string, string | number>) =>
		s.replace(/\{(\w+)\}/g, (_, k) => String(vars[k]));

	type Example = 'settlements' | 'road';
	type Box = [[number, number], [number, number]];
	interface ExampleSpec {
		houses: Point2[];
		/** The grouping a person sees, for the agreement score. */
		truth: number[];
		bounds: Box;
		/** Most splits allowed (sklearn's splits are stable up to here with n_init=50). */
		maxSplits: number;
		/** Linkage compared with in Algorithm mode, at first. */
		compare: Linkage;
		start: Point[];
		/** Comment on the truth labels in the Python snippet. */
		truthComment: string;
	}
	const SPECS: Record<Example, ExampleSpec> = {
		settlements: {
			houses: settlementHouses,
			truth: settlementOf,
			bounds: SETTLEMENT_BOUNDS,
			maxSplits: 7,
			compare: 'ward',
			start: [
				{ x: 2, y: 8.5 },
				{ x: 8, y: 0.8 }
			],
			truthComment: 'The settlement each house belongs to: 0 = river village, 1 = town, 2 = hamlet'
		},
		road: {
			houses: roadHouses,
			truth: roadTownOf,
			bounds: ROAD_BOUNDS,
			maxSplits: 3,
			compare: 'single',
			start: [
				{ x: 3, y: 7 },
				{ x: 4.2, y: 2 }
			],
			truthComment:
				'The town each house belongs to: 0 = west, 1 = east (road houses: the nearer town)'
		}
	};
	/** Bisecting K-Means on each example, computed once. */
	const ALGS: Record<Example, DivisiveTree> = {
		settlements: bisectingKMeans(
			settlementHouses.map((h) => [h.x, h.y]),
			SPECS.settlements.maxSplits
		),
		road: bisectingKMeans(
			roadHouses.map((h) => [h.x, h.y]),
			SPECS.road.maxSplits
		)
	};
	const PALETTE = [1, 2, 3, 4, 5, 6, 7, 8].map((i) => `var(--series-${i})`);
	const METHODS: Linkage[] = ['single', 'complete', 'average', 'ward'];

	let example = $state<Example>('settlements');
	const spec = $derived(SPECS[example]);
	const houses = $derived(spec.houses);
	const n = $derived(houses.length);
	const X = $derived(houses.map((h) => [h.x, h.y]));
	const truth = $derived(spec.truth);
	const BOUNDS = $derived(spec.bounds);
	const MAX_SPLITS = $derived(spec.maxSplits);
	const ALG = $derived(ALGS[example]);
	const ROOT_SPREAD = $derived(ALG.nodes[0].spread);

	let mode = $state<'manual' | 'model'>('manual');
	let compareMethod = $state<Linkage>('ward');
	let yours = $state<DivisiveTree>(rootTree(settlementHouses.map((h) => [h.x, h.y])));
	let handles = $state<Point[]>(SPECS.settlements.start.map((p) => ({ ...p })));
	const compareMerges = $derived(linkage(X, compareMethod));
	const stepper = new Stepper({ interval: 1100 });

	$effect(() => () => stepper.pause());

	/** Palette index per node: a split's left half keeps its group's colour, the right half gets the next one. */
	function colourIds(tree: DivisiveTree): number[] {
		const ids = [0];
		tree.splits.forEach((id, s) => {
			ids.push(ids[id], s + 1);
		});
		return ids;
	}

	const step = $derived(stepper.length ? stepper.index : 0);
	const tree = $derived(mode === 'manual' ? yours : firstSplits(ALG, step));
	const colours = $derived(colourIds(tree));
	const leaves = $derived(leafGroups(tree));
	const leafOf = $derived.by(() => {
		const out = new Array<number>(n);
		for (const id of leaves) for (const i of tree.nodes[id].members) out[i] = id;
		return out;
	});
	const k = $derived(leaves.length);
	const total = $derived(totalSpread(tree));
	const ari = $derived(adjustedRandIndex(truth, treeLabels(tree, n)));
	const groupsText = $derived(k === 1 ? L.one : fill(L.many, { k }));

	/** The compared linkage's tree cut into as many groups as bisecting K-Means has now (Algorithm mode). */
	const ward = $derived.by(() => {
		if (mode !== 'model' || k < 2) return null;
		const labels = cutTree(compareMerges, n, k);
		const groups = Array.from({ length: k }, (_, c) =>
			labels.flatMap((l, i) => (l === c ? [i] : []))
		);
		return {
			spread: groups.reduce((sum, g) => sum + spread(X, g), 0),
			ari: adjustedRandIndex(truth, labels)
		};
	});
	const groupOptions = $derived(
		Array.from({ length: MAX_SPLITS + 1 }, (_, i) => ({ value: i + 1, label: String(i + 1) }))
	);
	const methodOptions = $derived(METHODS.map((m) => ({ value: m, label: L[m] })));
	const exampleOptions = $derived([
		{ value: 'settlements' as const, label: L.exSettlements },
		{ value: 'road' as const, label: L.exRoad }
	]);
	const truthText = $derived(example === 'road' ? L.truthRoad : L.truthSettlements);
	const compareLabel = $derived(fill(L.bottomUp, { l: L[compareMethod] }));

	// You mode: the groups your cutting line reaches into, and how it would split them
	const P = $derived([handles[0].x, handles[0].y] as const);
	const Q = $derived([handles[1].x, handles[1].y] as const);
	const reached = $derived(
		leafGroups(yours)
			.filter((id) => segmentReaches(X, yours.nodes[id].members, P, Q))
			.map((id) => ({ id, cut: splitByLine(X, yours.nodes[id].members, P, Q) }))
			.filter(({ cut }) => cut.left.length > 0 && cut.right.length > 0)
	);
	/** The group your line splits: the only one it reaches into. */
	const target = $derived(reached.length === 1 ? reached[0] : null);
	const targetRight = $derived(new Set(target?.cut.right ?? []));
	const canSplit = $derived(target !== null && yours.splits.length < MAX_SPLITS);
	const best = $derived(target ? bisect(X, yours.nodes[target.id].members) : null);
	const algSpread = $derived(totalSpread(firstSplits(ALG, Math.min(k - 1, MAX_SPLITS))));

	function splitNow() {
		if (canSplit && target) yours = withSplit(X, yours, target.id, target.cut);
	}
	function undo() {
		yours = withoutLastSplit(yours);
	}
	function reset() {
		stepper.pause();
		stepper.load(0, { play: false });
		yours = rootTree(X);
		handles = spec.start.map((p) => ({ ...p }));
	}
	function setExample(next: Example) {
		if (next === example) return;
		example = next;
		compareMethod = spec.compare;
		reset();
	}

	// Algorithm mode: the latest split and its line (perpendicular bisector of the two centres)
	const lastSplit = $derived.by(() => {
		if (mode !== 'model' || step === 0) return null;
		const id = ALG.splits[step - 1];
		const nd = ALG.nodes[id];
		const [l, r] = nd.children!;
		return {
			id,
			node: nd,
			drop: nd.spread - ALG.nodes[l].spread - ALG.nodes[r].spread,
			a: centre(X, ALG.nodes[l].members),
			b: centre(X, ALG.nodes[r].members)
		};
	});

	/** The part of the line through p in direction d that lies inside the box (Liang–Barsky). */
	function clip(p: number[], d: number[], box: Box): [number[], number[]] | null {
		let lo = -Infinity;
		let hi = Infinity;
		for (let j = 0; j < 2; j++) {
			if (Math.abs(d[j]) < 1e-12) {
				if (p[j] < box[j][0] || p[j] > box[j][1]) return null;
				continue;
			}
			const t0 = (box[j][0] - p[j]) / d[j];
			const t1 = (box[j][1] - p[j]) / d[j];
			lo = Math.max(lo, Math.min(t0, t1));
			hi = Math.min(hi, Math.max(t0, t1));
		}
		if (lo > hi) return null;
		return [
			[p[0] + lo * d[0], p[1] + lo * d[1]],
			[p[0] + hi * d[0], p[1] + hi * d[1]]
		];
	}
	/** The box around a group's houses, with a margin. */
	function boxOf(members: number[], pad = 0.5): Box {
		const xs = members.map((i) => X[i][0]);
		const ys = members.map((i) => X[i][1]);
		return [
			[Math.min(...xs) - pad, Math.max(...xs) + pad],
			[Math.min(...ys) - pad, Math.max(...ys) + pad]
		];
	}
	/** Your line's extension across the group it splits, where the cut actually runs. */
	const yourExtension = $derived(
		target
			? clip([P[0], P[1]], [Q[0] - P[0], Q[1] - P[1]], boxOf(yours.nodes[target.id].members))
			: null
	);
	const algLine = $derived.by(() => {
		if (!lastSplit) return null;
		const { a, b, node } = lastSplit;
		return clip(
			[(a[0] + b[0]) / 2, (a[1] + b[1]) / 2],
			[a[1] - b[1], b[0] - a[0]],
			boxOf(node.members)
		);
	});

	/** Tree layout in house units: each leaf gets a slot as wide as its number of houses. */
	const layout = $derived.by(() => {
		const xs = new Array<number>(tree.nodes.length);
		const slots: [number, number][] = [];
		let at = 0;
		const place = (id: number): number => {
			const c = tree.nodes[id].children;
			if (c) return (xs[id] = (place(c[0]) + place(c[1])) / 2);
			const m = tree.nodes[id].members.length;
			slots[id] = [at, at + m];
			at += m;
			return (xs[id] = at - m / 2);
		};
		place(0);
		return { xs, slots };
	});

	function blob(members: number[], x: (v: number) => number, y: (v: number) => number): string {
		const pts = members.map((i) => [x(houses[i].x), y(houses[i].y)] as [number, number]);
		const hull = polygonHull(pts) ?? pts;
		return 'M' + hull.map(([px, py]) => `${px.toFixed(1)},${py.toFixed(1)}`).join('L') + 'Z';
	}

	let width = $state(0);
	const mapHeight = $derived(Math.round(Math.min(Math.max(width * 0.42, 260), 400)));
	const modeOptions = $derived([
		{ value: 'manual' as const, label: t(lang, 'fit.manual') },
		{ value: 'model' as const, label: t(lang, 'fit.model') }
	]);
	const num = (v: number) => fmt(lang, v, 2);
	const colourOf = (id: number) => PALETTE[colours[id] % PALETTE.length];
	const nextColour = $derived(PALETTE[(yours.splits.length + 1) % PALETTE.length]);
	/** Colour of house i: its group's, or in You mode the colour of its side of your line. */
	function houseColour(i: number) {
		const id = leafOf[i];
		if (mode === 'manual' && canSplit && targetRight.has(i)) return nextColour;
		return colourOf(id);
	}

	const message = $derived.by(() => {
		if (mode === 'manual') return fill(L.hint, { max: MAX_SPLITS + 1 });
		if (!stepper.length) return L.algStart;
		if (!lastSplit) return fill(L.algStep0, { v: num(ROOT_SPREAD) });
		return fill(L.algStep, {
			s: step,
			m: lastSplit.node.members.length,
			v: num(lastSplit.node.spread),
			d: num(lastSplit.drop),
			t: num(total)
		});
	});
	const previewText = $derived.by(() => {
		if (yours.splits.length >= MAX_SPLITS) return fill(L.full, { max: MAX_SPLITS + 1 });
		if (!target || !best)
			return reached.length ? fill(L.twoGroups, { c: reached.length }) : L.noGroup;
		const group = yours.nodes[target.id];
		return fill(L.preview, {
			m: group.members.length,
			v: num(group.spread),
			a: target.cut.left.length,
			b: target.cut.right.length,
			d: num(target.cut.drop),
			best: num(best.drop)
		});
	});

	const code = $derived(
		pythonTopDown({
			points: X,
			groups: truth,
			truthComment: spec.truthComment,
			method: compareMethod,
			k,
			mine: mode === 'manual' && k > 1 ? treeLabels(yours, n) : undefined
		})
	);
</script>

<div class="top">
	<div class="field">
		<span class="label">{t(lang, 'fit.example')}</span>
		<SegmentedControl
			label={t(lang, 'fit.example')}
			options={exampleOptions}
			bind:value={() => example, setExample}
		/>
	</div>
	<p class="note scenario">{example === 'road' ? L.scenarioRoad : L.scenarioSettlements}</p>
</div>

<div class="controls">
	<div class="field">
		<span class="label">{t(lang, 'fit.mode')}</span>
		<SegmentedControl label={t(lang, 'fit.mode')} options={modeOptions} bind:value={mode} />
	</div>
	{#if mode === 'model' && stepper.length}
		<div class="field">
			<span class="label">{L.groups}</span>
			<SegmentedControl
				label={L.groups}
				options={groupOptions}
				bind:value={() => step + 1, (v) => stepper.seek(v - 1)}
			/>
		</div>
		<div class="field">
			<span class="label">{L.compare}</span>
			<SegmentedControl label={L.compare} options={methodOptions} bind:value={compareMethod} />
		</div>
	{/if}
</div>

<div class="buttons">
	{#if mode === 'manual'}
		<Button variant="primary" onclick={splitNow} disabled={!canSplit}>{L.split}</Button>
		<Button onclick={undo} disabled={!yours.splits.length}>{L.undo}</Button>
	{:else}
		<Button variant="primary" onclick={() => stepper.load(MAX_SPLITS + 1)}>
			{stepper.length ? L.again : L.run}
		</Button>
	{/if}
	<Button onclick={reset}>{t(lang, 'controls.reset')}</Button>
</div>
{#if mode === 'model'}<PlayControls {stepper} />{/if}

<p class="msg">{message}</p>

<div class="main" bind:clientWidth={width}>
	<div class="plot">
		<Chart label={mode === 'manual' ? L.map : L.mapAlg} height={mapHeight}>
			{#snippet children({ innerWidth, innerHeight })}
				{@const x = scaleLinear().domain(BOUNDS[0]).range([0, innerWidth])}
				{@const y = scaleLinear().domain(BOUNDS[1]).range([innerHeight, 0])}
				<AxisY scale={y} {innerWidth} label={L.km} grid ticks={4} />
				<AxisX scale={x} {innerHeight} label={L.km} ticks={5} />
				{#each leaves as id (id)}
					{@const members = tree.nodes[id].members}
					{#if members.length > 1}
						<path
							class="blob"
							class:sel={mode === 'manual' && id === target?.id}
							d={blob(members, x, y)}
							style:--c={colourOf(id)}
						/>
					{/if}
				{/each}
				{#each houses as h, i (i)}
					<circle class="pt" cx={x(h.x)} cy={y(h.y)} r={5} fill={houseColour(i)} />
				{/each}
				{#if mode === 'manual'}
					{#if yourExtension}
						<line
							class="cut extension"
							x1={x(yourExtension[0][0])}
							y1={y(yourExtension[0][1])}
							x2={x(yourExtension[1][0])}
							y2={y(yourExtension[1][1])}
						/>
					{/if}
					<line class="cut yours" x1={x(P[0])} y1={y(P[1])} x2={x(Q[0])} y2={y(Q[1])} />
					<DraggablePoints
						bind:points={handles}
						xScale={x}
						yScale={y}
						{innerWidth}
						{innerHeight}
						radius={8}
						color="var(--series-3)"
						describe={(p) => fill(L.handle, { x: fmt(lang, p.x, 1), y: fmt(lang, p.y, 1) })}
					/>
				{:else if algLine}
					<line
						class="cut alg"
						x1={x(algLine[0][0])}
						y1={y(algLine[0][1])}
						x2={x(algLine[1][0])}
						y2={y(algLine[1][1])}
					/>
				{/if}
			{/snippet}
		</Chart>
	</div>
	<div class="plot">
		<Chart label={L.tree} height={mapHeight} margin={{ top: 12, right: 16, bottom: 20, left: 56 }}>
			{#snippet children({ innerWidth, innerHeight })}
				{@const x = scaleLinear().domain([0, n]).range([0, innerWidth])}
				{@const y = scaleLinear()
					.domain([0, ROOT_SPREAD * 1.04])
					.range([innerHeight, 0])
					.nice()}
				<AxisY scale={y} {innerWidth} label={L.spread} grid ticks={5} />
				{#each tree.nodes as nd, id (id)}
					{#if nd.children}
						{@const [l, r] = nd.children}
						<path
							class="link"
							class:hl={lastSplit?.id === id}
							d={`M${x(layout.xs[l])},${y(tree.nodes[l].spread)}V${y(nd.spread)}H${x(layout.xs[r])}V${y(tree.nodes[r].spread)}`}
						/>
					{/if}
				{/each}
				{#each leaves as id (id)}
					{@const nd = tree.nodes[id]}
					{@const [s0, s1] = layout.slots[id]}
					{@const x0 = x(s0) + 1.5}
					{@const w = Math.max(1, x(s1) - x(s0) - 3)}
					{@const top = Math.min(y(nd.spread), innerHeight - 2)}
					<rect
						class="leaf"
						class:sel={mode === 'manual' && id === target?.id}
						x={x0}
						y={top}
						width={w}
						height={innerHeight - top}
						style:--c={colourOf(id)}
					/>
					{#if w > 16 && innerHeight - top > 16}
						<text class="count" x={x0 + w / 2} y={innerHeight - 5} text-anchor="middle"
							>{nd.members.length}</text
						>
					{/if}
				{/each}
			{/snippet}
		</Chart>
	</div>
</div>

<div class="readout">
	{#if mode === 'manual'}
		<Scoreboard
			metric={L.metric}
			yours={total}
			best={k > 1 ? algSpread : null}
			bestLabel={fill(L.bestLabel, { k })}
			matchedText={total < algSpread * 0.995 ? L.beat : L.matched}
			format={num}
		/>
		<p class="note">{previewText}</p>
	{:else if ward}
		<Scoreboard
			metric={L.metricAlg}
			yours={ward.spread}
			yoursLabel={compareLabel}
			yoursColor="var(--ink-2)"
			best={total}
			bestLabel={L.topDown}
			matchedText=""
			showGap={false}
			format={num}
		/>
	{/if}
	<p class="note">
		{fill(L.state, { g: groupsText, t: num(total), a: num(ari), truth: truthText })}
	</p>
	{#if ward}
		<p class="note">
			{fill(L.compareState, {
				l: L[compareMethod],
				g: groupsText,
				t: num(ward.spread),
				a: num(ward.ari)
			})}
		</p>
	{/if}
</div>

<PythonPanel {code} label={L.pythonLabel} />

<style>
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
	.note {
		font-size: 0.85rem;
		color: var(--ink-2);
		margin: 0;
	}
	.blob {
		fill: color-mix(in srgb, var(--c) 18%, transparent);
		stroke: color-mix(in srgb, var(--c) 28%, transparent);
		stroke-width: 15px;
		stroke-linejoin: round;
	}
	.blob.sel {
		fill: color-mix(in srgb, var(--c) 30%, transparent);
		stroke: color-mix(in srgb, var(--ink) 22%, transparent);
	}
	.pt {
		stroke: var(--surface);
		stroke-width: 1;
	}
	.cut {
		stroke-width: 2;
		stroke-dasharray: 6 4;
		pointer-events: none;
	}
	.cut.yours {
		stroke: var(--series-3);
		stroke-width: 3;
		stroke-dasharray: none;
	}
	.cut.extension {
		stroke: var(--series-3);
		opacity: 0.6;
	}
	.cut.alg {
		stroke: var(--series-2);
	}
	.link {
		fill: none;
		stroke: var(--ink-2);
		stroke-width: 1.5;
	}
	.link.hl {
		stroke: var(--series-2);
		stroke-width: 3;
	}
	.leaf {
		fill: color-mix(in srgb, var(--c) 35%, transparent);
		stroke: var(--c);
		stroke-width: 1.5;
	}
	.leaf.sel {
		stroke: var(--ink);
		stroke-width: 3;
	}
	.count {
		font-size: 11px;
		fill: var(--ink);
		pointer-events: none;
	}
	@media (max-width: 720px) {
		.main {
			grid-template-columns: minmax(0, 1fr);
		}
	}
</style>

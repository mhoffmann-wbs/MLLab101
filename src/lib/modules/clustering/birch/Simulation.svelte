<script lang="ts">
	import { scaleLinear } from 'd3';
	import { currentLang, fmt, t } from '#lib/i18n/index.ts';
	import {
		addCF,
		birchPath,
		centreOf,
		fitsWithin,
		globalStep,
		mergedRadius,
		pointCF,
		radiusOf,
		summarySpread,
		type CF
	} from '#lib/ml/birch.ts';
	import { adjustedRandIndex, sqDistance } from '#lib/ml/kmeans.ts';
	import {
		FIRST_STRIKES,
		lightningStrikes,
		strikeCellOf,
		STRIKE_BOUNDS
	} from '#lib/data/clusters.ts';
	import Chart from '#lib/viz/Chart.svelte';
	import AxisX from '#lib/viz/AxisX.svelte';
	import AxisY from '#lib/viz/AxisY.svelte';
	import Legend from '#lib/viz/Legend.svelte';
	import Slider from '#lib/ui/Slider.svelte';
	import Button from '#lib/ui/Button.svelte';
	import SegmentedControl from '#lib/ui/SegmentedControl.svelte';
	import Scoreboard from '#lib/ui/Scoreboard.svelte';
	import PlayControls from '#lib/ui/PlayControls.svelte';
	import { Stepper } from '#lib/ui/stepper.svelte.ts';
	import PythonPanel from '#lib/python/PythonPanel.svelte';
	import CFTreeView from './CFTreeView.svelte';
	import { python } from './python.ts';

	const [XB, YB] = STRIKE_BOUNDS;
	const N = FIRST_STRIKES;
	const strikes = lightningStrikes.slice(0, N);
	const X = strikes.map((p) => [p.x, p.y]);
	const cells = strikeCellOf.slice(0, N);
	const color = (i: number) => `var(--series-${(i % 10) + 1})`;

	const text = {
		en: {
			threshold: 'Threshold T (largest radius)',
			branching: 'Branching factor B',
			groups: 'Storm cells (global step)',
			xAxis: 'km east',
			yAxis: 'km north',
			chart:
				'Map of the first 40 lightning strikes. Each summary is a circle around its centre with its radius; the next strike is marked with a ring.',
			summary: 'Summary {i}: N = {n}, radius {r} km. With the next strike: {m} km, {ok}.',
			fits: 'fits',
			tooWide: 'too wide',
			next: 'Strike {i} of {n}: put it into a summary (click a circle) or open a new one.',
			done: 'All {n} strikes are sorted. The global step groups the summaries below.',
			refused:
				'Not allowed: with strike {i}, summary {j} would get a radius of {r} km, more than T = {t} km.',
			newSummary: 'New summary',
			nearest: 'BIRCH’s choice',
			rest: 'BIRCH’s rule for the rest',
			undo: 'Undo',
			startOver: 'Start over',
			metric: 'Summaries after {m} of {n} strikes',
			metricAlgo: 'Summaries after {m} of {n} strikes',
			birch: 'BIRCH',
			beat: 'Fewer than BIRCH: you found a summary it never tries.',
			birchB: 'BIRCH, B = {b}',
			flat: 'Without a tree (B = 50)',
			memory:
				'{m} strikes kept as {s} summaries of (N, LS, SS): {k} numbers instead of {p} coordinates.',
			spread: 'Spread hidden inside the summaries: {a} km² (BIRCH: {b} km²).',
			spreadAlgo: 'Spread hidden inside the summaries: {a} km².',
			global:
				'Global step: Ward linkage joins the {s} summary centres into {k} groups, and every strike takes the group of its nearest centre. Agreement with the storm cells (adjusted Rand index): {a}.',
			fewer: 'Fewer summaries than groups: every summary is its own group.',
			legStrike: 'strike (colour: its summary)',
			legStrikeLeaf: 'strike (colour: its leaf)',
			legGroup: 'strike (colour: its group)',
			legSummary: 'summary: centre and radius',
			legNext: 'next strike',
			legT: 'threshold T',
			tree: 'The CF tree: one box per node, one cell per entry with its number of strikes. Leaf entries are coloured like their circles on the map.',
			height: 'Height of the tree: {h} ({l} leaves).',
			stepStart: 'An empty tree: one leaf without entries. Take the first step.',
			stepFirst: 'Strike 1 opens the first summary.',
			stepAbsorb:
				'Strike {i}: the closest summary below gets radius {r} km ≤ T = {t} km, so it absorbs the strike.',
			stepNew:
				'Strike {i}: the closest summary below would get radius {r} km > T = {t} km, so the strike opens a new summary.',
			stepSplit:
				' The leaf now has more than B = {b} entries: it splits around its two farthest entries.',
			stepGrow: ' The root split too, so the tree grows a level.',
			stepMissed:
				' The closest summary overall (radius with the strike: {r} km) sits in another branch: the walk down the tree never sees it.',
			stepGlobal:
				'Global step: Ward linkage on the {s} summary centres, cut into {k} groups. Every strike takes the group of its nearest centre.',
			nextStep: 'Next strike'
		},
		de: {
			threshold: 'Schwelle T (größter Radius)',
			branching: 'Verzweigungsgrad B',
			groups: 'Gewitterzellen (globaler Schritt)',
			xAxis: 'km nach Osten',
			yAxis: 'km nach Norden',
			chart:
				'Karte der ersten 40 Blitzeinschläge. Jede Zusammenfassung ist ein Kreis um ihr Zentrum mit ihrem Radius; der nächste Einschlag ist mit einem Ring markiert.',
			summary:
				'Zusammenfassung {i}: N = {n}, Radius {r} km. Mit dem nächsten Einschlag: {m} km, {ok}.',
			fits: 'passt',
			tooWide: 'zu breit',
			next: 'Einschlag {i} von {n}: Lege ihn in eine Zusammenfassung (klick einen Kreis) oder eröffne eine neue.',
			done: 'Alle {n} Einschläge sind einsortiert. Der globale Schritt fasst die Zusammenfassungen unten zu Gruppen zusammen.',
			refused:
				'Nicht erlaubt: Mit Einschlag {i} bekäme Zusammenfassung {j} einen Radius von {r} km, mehr als T = {t} km.',
			newSummary: 'Neue Zusammenfassung',
			nearest: 'Wahl von BIRCH',
			rest: 'BIRCHs Regel für den Rest',
			undo: 'Rückgängig',
			startOver: 'Von vorn',
			metric: 'Zusammenfassungen nach {m} von {n} Einschlägen',
			metricAlgo: 'Zusammenfassungen nach {m} von {n} Einschlägen',
			birch: 'BIRCH',
			beat: 'Weniger als BIRCH: Du hast eine Zusammenfassung gefunden, die es nie probiert.',
			birchB: 'BIRCH, B = {b}',
			flat: 'Ohne Baum (B = 50)',
			memory:
				'{m} Einschläge, gespeichert als {s} Zusammenfassungen aus (N, LS, SS): {k} Zahlen statt {p} Koordinaten.',
			spread: 'In den Zusammenfassungen versteckte Streuung: {a} km² (BIRCH: {b} km²).',
			spreadAlgo: 'In den Zusammenfassungen versteckte Streuung: {a} km².',
			global:
				'Globaler Schritt: Ward-Linkage fasst die {s} Zentren der Zusammenfassungen zu {k} Gruppen zusammen, und jeder Einschlag bekommt die Gruppe seines nächsten Zentrums. Übereinstimmung mit den Gewitterzellen (Adjusted Rand Index): {a}.',
			fewer: 'Weniger Zusammenfassungen als Gruppen: Jede Zusammenfassung ist ihre eigene Gruppe.',
			legStrike: 'Einschlag (Farbe: seine Zusammenfassung)',
			legStrikeLeaf: 'Einschlag (Farbe: sein Blatt)',
			legGroup: 'Einschlag (Farbe: seine Gruppe)',
			legSummary: 'Zusammenfassung: Zentrum und Radius',
			legNext: 'nächster Einschlag',
			legT: 'Schwelle T',
			tree: 'Der CF-Baum: ein Kasten pro Knoten, eine Zelle pro Eintrag mit seiner Zahl an Einschlägen. Einträge in Blättern sind gefärbt wie ihre Kreise auf der Karte.',
			height: 'Höhe des Baums: {h} ({l} Blätter).',
			stepStart: 'Ein leerer Baum: ein Blatt ohne Einträge. Mach den ersten Schritt.',
			stepFirst: 'Einschlag 1 eröffnet die erste Zusammenfassung.',
			stepAbsorb:
				'Einschlag {i}: Die nächste Zusammenfassung unten bekäme Radius {r} km ≤ T = {t} km, also nimmt sie den Einschlag auf.',
			stepNew:
				'Einschlag {i}: Die nächste Zusammenfassung unten bekäme Radius {r} km > T = {t} km, also eröffnet der Einschlag eine neue Zusammenfassung.',
			stepSplit:
				' Das Blatt hat jetzt mehr als B = {b} Einträge: Es teilt sich um seine zwei entferntesten Einträge.',
			stepGrow: ' Auch die Wurzel hat sich geteilt, also wächst der Baum um eine Ebene.',
			stepMissed:
				' Die insgesamt nächste Zusammenfassung (Radius mit dem Einschlag: {r} km) liegt in einem anderen Ast: Der Weg durch den Baum sieht sie nie.',
			stepGlobal:
				'Globaler Schritt: Ward-Linkage auf den {s} Zentren der Zusammenfassungen, geschnitten in {k} Gruppen. Jeder Einschlag bekommt die Gruppe seines nächsten Zentrums.',
			nextStep: 'Nächster Einschlag'
		}
	};

	const lang = $derived(currentLang());
	const L = $derived(text[lang]);
	const fill = (s: string, vars: Record<string, string | number>) =>
		s.replace(/\{(\w+)\}/g, (_, key) => String(vars[key]));
	const km = (v: number) => fmt(lang, v, 2);

	let mode = $state<'manual' | 'model'>('manual');
	let threshold = $state(0.8);
	let branching = $state(3);
	let k = $state(3);

	// ---------- You: your choices, replayed ----------
	/** Per strike: the index of the summary you put it into, or −1 for a new summary. */
	let picks = $state<number[]>([]);
	let message = $state('');
	let hovered = $state<number | null>(null);

	function replay(choices: number[], T: number) {
		const S: CF[] = [];
		const of: number[] = [];
		for (const [i, c] of choices.entries()) {
			const p = pointCF(X[i]);
			if (c < 0 || c >= S.length) {
				of.push(S.length);
				S.push(p);
			} else if (fitsWithin(S[c], p, T)) {
				of.push(c);
				S[c] = addCF(S[c], p);
			} else return { S, of, valid: i };
		}
		return { S, of, valid: choices.length };
	}
	const you = $derived(replay(picks, threshold));
	const m = $derived(you.valid);
	const finished = $derived(m >= N);

	function setThreshold(v: number) {
		threshold = v;
		// a smaller threshold can forbid earlier choices: keep yours up to the first one it forbids
		const r = replay(picks, v);
		if (r.valid < picks.length) picks = picks.slice(0, r.valid);
		message = '';
	}
	/** BIRCH's rule for strike i: the closest summary if it stays within T, else a new one. */
	function birchChoice(S: CF[], i: number): number {
		if (!S.length) return -1;
		let best = 0;
		S.forEach((s, j) => {
			if (sqDistance(centreOf(s), X[i]) < sqDistance(centreOf(S[best]), X[i])) best = j;
		});
		return fitsWithin(S[best], pointCF(X[i]), threshold) ? best : -1;
	}
	function choose(j: number) {
		if (finished) return;
		const p = pointCF(X[m]);
		if (j >= 0 && !fitsWithin(you.S[j], p, threshold)) {
			message = fill(L.refused, {
				i: m + 1,
				j: j + 1,
				r: km(mergedRadius(you.S[j], p)),
				t: km(threshold)
			});
			return;
		}
		message = '';
		picks = [...picks.slice(0, m), j];
	}
	function birchStep() {
		if (!finished) choose(birchChoice(you.S, m));
	}
	function birchRest() {
		let r = replay(picks.slice(0, m), threshold);
		const next = picks.slice(0, m);
		for (let i = m; i < N; i++) {
			next.push(birchChoice(r.S, i));
			r = replay(next, threshold);
		}
		picks = next;
		message = '';
	}
	function undo() {
		picks = picks.slice(0, Math.max(0, m - 1));
		message = '';
	}
	function startOver() {
		picks = [];
		message = '';
		hovered = null;
	}
	function keySummary(e: KeyboardEvent, j: number) {
		if (e.key === 'Enter' || e.key === ' ') {
			e.preventDefault();
			choose(j);
		}
	}

	/** BIRCH with one big leaf (sklearn's default B = 50 is more than 40 strikes need). */
	const flatPath = $derived(birchPath(X, { threshold, branchingFactor: 50 }));
	const flatSpread = (count: number) => summarySpread(flatPath[count].summaries);

	// ---------- Algorithm: the CF tree, strike by strike, then the global step ----------
	const path = $derived(birchPath(X, { threshold, branchingFactor: branching }));
	const stepper = new Stepper({ interval: 600 });
	$effect(() => {
		stepper.load(path.length + 1, { play: false });
	});
	$effect(() => () => stepper.pause());
	const index = $derived(Math.min(stepper.index, path.length));
	const atGlobal = $derived(index === path.length);
	const step = $derived(path[Math.min(index, path.length - 1)]);
	/** Which leaf entry took each strike (entries keep their id through splits). */
	const entryOf = $derived(path.slice(1).map((s) => s.event!.entry));
	/** Leaf colours: by order of first appearance, so a leaf keeps its colour while the tree grows. */
	const leafColour = $derived.by(() => {
		const ids: Record<number, number> = {};
		let next = 0;
		for (const s of path) for (const e of s.summaries) ids[e.leaf] ??= next++;
		return (leaf: number) => color(ids[leaf] ?? 0);
	});

	const stepText = $derived.by(() => {
		if (atGlobal) return fill(L.stepGlobal, { s: path.at(-1)!.summaries.length, k });
		const ev = step.event;
		if (!ev) return L.stepStart;
		if (ev.nearest < 0) return L.stepFirst;
		const vars = { i: step.count, r: km(ev.radiusIfMerged), t: km(threshold), b: branching };
		let s = fill(ev.action === 'absorb' ? L.stepAbsorb : L.stepNew, vars);
		// the closest summary overall, among those before this strike
		const before = path[index - 1].summaries;
		const x = X[step.count - 1];
		const closest = before.reduce((a, b) =>
			sqDistance(b.centre, x) < sqDistance(a.centre, x) ? b : a
		);
		if (closest.id !== ev.nearest)
			s += fill(L.stepMissed, { r: km(mergedRadius(closest, pointCF(x))) });
		if (ev.split.length) s += fill(L.stepSplit, vars);
		if (ev.grew) s += L.stepGrow;
		return s;
	});

	// ---------- What the map shows ----------
	interface Circle {
		id: number;
		label: number;
		cx: number;
		cy: number;
		r: number;
		n: number;
		color: string;
	}
	const algo = $derived(mode === 'model');
	const shownCount = $derived(algo ? step.count : m);
	const yourCircles = $derived(
		you.S.map((s, j) => {
			const [cx, cy] = centreOf(s);
			return { id: j, label: j + 1, cx, cy, r: radiusOf(s), n: s.n, color: color(j) };
		})
	);
	const algoCircles = $derived(
		step.summaries.map((s, j) => ({
			id: s.id,
			label: j + 1,
			cx: s.centre[0],
			cy: s.centre[1],
			r: s.radius,
			n: s.n,
			color: leafColour(s.leaf)
		}))
	);
	const circles: Circle[] = $derived(algo ? algoCircles : yourCircles);

	/** The global step, once all strikes are in. */
	const global = $derived.by(() => {
		const done = algo ? atGlobal : finished;
		if (!done) return null;
		const centres = algo
			? path.at(-1)!.summaries.map((s) => s.centre)
			: you.S.map((s) => centreOf(s));
		const g = globalStep(X, centres, k);
		return { ...g, count: centres.length, ari: adjustedRandIndex(cells, g.labels) };
	});
	const pointColour = (i: number): string => {
		if (global) return color(global.labels[i]);
		if (algo) {
			const id = entryOf[i];
			const s = step.summaries.find((e) => e.id === id);
			return s ? leafColour(s.leaf) : 'var(--ink-2)';
		}
		return color(you.of[i]);
	};
	const circleColour = (c: Circle, j: number) => (global ? color(global.centreLabels[j]) : c.color);
	const current = $derived(
		algo ? (atGlobal || !step.event ? -1 : step.count - 1) : finished ? -1 : m
	);

	/** Hover preview in You mode: the circle the summary would get with the next strike. */
	const preview = $derived.by(() => {
		if (algo || finished || hovered === null || !you.S[hovered]) return null;
		const merged = addCF(you.S[hovered], pointCF(X[m]));
		const [cx, cy] = centreOf(merged);
		return {
			cx,
			cy,
			r: radiusOf(merged),
			ok: fitsWithin(you.S[hovered], pointCF(X[m]), threshold)
		};
	});
	const describeSummary = (j: number) => {
		const s = you.S[j];
		const ok = !finished && fitsWithin(s, pointCF(X[m]), threshold);
		return fill(L.summary, {
			i: j + 1,
			n: s.n,
			r: km(radiusOf(s)),
			m: finished ? '–' : km(mergedRadius(s, pointCF(X[m]))),
			ok: ok ? L.fits : L.tooWide
		});
	};

	// ---------- Scores ----------
	const yourCount = $derived(you.S.length);
	const flatCount = $derived(flatPath[m].summaries.length);
	const algoCount = $derived(step.summaries.length);
	const algoFlatCount = $derived(flatPath[step.count].summaries.length);
	const yourSpread = $derived(summarySpread(you.S));

	let boxWidth = $state(0);
	const chartHeight = $derived(Math.round(Math.min(Math.max(boxWidth * 0.85, 300), 470)));
	const modeOptions = $derived([
		{ value: 'manual' as const, label: t(lang, 'fit.manual') },
		{ value: 'model' as const, label: t(lang, 'fit.model') }
	]);
	const branchingOptions = [2, 3, 4, 50].map((b) => ({ value: b, label: String(b) }));
	const legendItems = $derived([
		{
			label: global ? L.legGroup : algo ? L.legStrikeLeaf : L.legStrike,
			color: 'var(--series-1)',
			kind: 'dot' as const
		},
		{ label: L.legSummary, color: 'var(--series-1)', kind: 'ring' as const },
		...(current >= 0 ? [{ label: L.legNext, color: 'var(--ink)', kind: 'ring' as const }] : []),
		{ label: L.legT, color: 'var(--ink-2)', dashed: true }
	]);
	const fmtCount = (v: number) => String(Math.round(v));
	const fmtNum = (v: number) => v.toLocaleString(lang);
</script>

<div class="panel sim">
	<div class="controls">
		<div class="field">
			<span class="label">{t(lang, 'fit.mode')}</span>
			<SegmentedControl label={t(lang, 'fit.mode')} options={modeOptions} bind:value={mode} />
		</div>
		<Slider
			label={L.threshold}
			bind:value={() => threshold, setThreshold}
			min={0.3}
			max={1.5}
			step={0.1}
			format={(v) => `${fmt(lang, v, 1)} km`}
		/>
		{#if algo}
			<div class="field">
				<span class="label">{L.branching}</span>
				<SegmentedControl label={L.branching} options={branchingOptions} bind:value={branching} />
			</div>
		{/if}
		<Slider label={L.groups} bind:value={k} min={1} max={6} step={1} format={(v) => String(v)} />
	</div>

	{#if algo}
		<div class="buttons">
			<Button variant="primary" onclick={() => stepper.step(1)} disabled={stepper.atEnd}
				>{L.nextStep}</Button
			>
		</div>
		<PlayControls {stepper} />
		<p class="phase" role="status">{stepText}</p>
	{:else}
		<div class="buttons">
			<Button variant="primary" onclick={() => choose(-1)} disabled={finished}
				>{L.newSummary}</Button
			>
			<Button onclick={birchStep} disabled={finished}>{L.nearest}</Button>
			<Button onclick={birchRest} disabled={finished}>{L.rest}</Button>
			<Button onclick={undo} disabled={m === 0}>{L.undo}</Button>
			<Button onclick={startOver} disabled={m === 0}>{L.startOver}</Button>
		</div>
		<p class="phase" role="status">
			{message || (finished ? fill(L.done, { n: N }) : fill(L.next, { i: m + 1, n: N }))}
		</p>
	{/if}

	<div class="main">
		<div class="plot" bind:clientWidth={boxWidth}>
			<Chart label={L.chart} height={chartHeight}>
				{#snippet children({ innerWidth, innerHeight })}
					{@const x = scaleLinear().domain(XB).range([0, innerWidth])}
					{@const y = scaleLinear().domain(YB).range([innerHeight, 0])}
					{@const px = (r: number) => x(r) - x(0)}
					<AxisY scale={y} {innerWidth} label={L.yAxis} grid format={fmtNum} />
					<AxisX scale={x} {innerHeight} label={L.xAxis} ticks={5} format={fmtNum} />
					<!-- the threshold, for scale -->
					<g class="tkey">
						<circle
							class="tcircle"
							cx={innerWidth - px(threshold) - 6}
							cy={px(threshold) + 6}
							r={px(threshold)}
						/>
						<text x={innerWidth - px(threshold) - 6} y={2 * px(threshold) + 22}>T</text>
					</g>
					{#each circles as c, j (c.id)}
						<circle
							class="disc"
							cx={x(c.cx)}
							cy={y(c.cy)}
							r={Math.max(px(c.r), 3)}
							style="--c: {circleColour(c, j)}"
						/>
					{/each}
					{#if preview}
						<circle
							class="preview"
							class:bad={!preview.ok}
							cx={x(preview.cx)}
							cy={y(preview.cy)}
							r={Math.max(px(preview.r), 3)}
						/>
					{/if}
					{#each strikes.slice(0, shownCount) as p, i (i)}
						<circle class="pt" cx={x(p.x)} cy={y(p.y)} r="3.6" style="--c: {pointColour(i)}" />
					{/each}
					{#each circles as c, j (c.id)}
						<path
							class="centre"
							d="M{x(c.cx) - 5},{y(c.cy)}h10M{x(c.cx)},{y(c.cy) - 5}v10"
							style="--c: {circleColour(c, j)}"
						/>
					{/each}
					{#if !algo && !finished}
						{#each yourCircles as c, j (c.id)}
							<g
								class="act"
								role="button"
								tabindex="0"
								aria-label={describeSummary(j)}
								onclick={() => choose(j)}
								onkeydown={(e) => keySummary(e, j)}
								onpointerenter={() => (hovered = j)}
								onpointerleave={() => (hovered = null)}
								onfocus={() => (hovered = j)}
								onblur={() => (hovered = null)}
							>
								<circle class="hit" cx={x(c.cx)} cy={y(c.cy)} r={Math.max(px(c.r), 12)} />
								<circle class="focus" cx={x(c.cx)} cy={y(c.cy)} r={Math.max(px(c.r), 3) + 4} />
							</g>
						{/each}
					{/if}
					{#if current >= 0}
						<circle class="next" cx={x(strikes[current].x)} cy={y(strikes[current].y)} r="9" />
						<circle class="nextdot" cx={x(strikes[current].x)} cy={y(strikes[current].y)} r="3.6" />
					{/if}
				{/snippet}
			</Chart>
			<Legend items={legendItems} />
		</div>

		<div class="readout">
			{#if algo}
				<Scoreboard
					metric={fill(L.metricAlgo, { m: step.count, n: N })}
					yoursLabel={fill(L.birchB, { b: branching })}
					yoursColor="var(--series-2)"
					yours={algoCount}
					best={branching === 50 ? null : algoFlatCount}
					bestLabel={L.flat}
					matchedText=""
					showGap={false}
					format={fmtCount}
				/>
				<p class="note">
					{fill(L.memory, { m: step.count, s: algoCount, k: 4 * algoCount, p: 2 * step.count })}
				</p>
				<p class="note">
					{fill(L.spreadAlgo, { a: fmt(lang, summarySpread(step.summaries), 1) })}
				</p>
				<p class="note">
					{fill(L.height, {
						h: step.height,
						l: new Set(step.summaries.map((s) => s.leaf)).size || 1
					})}
				</p>
			{:else}
				<Scoreboard
					metric={fill(L.metric, { m, n: N })}
					yours={yourCount}
					best={flatCount}
					bestLabel={L.birch}
					matchedText={yourCount < flatCount ? L.beat : undefined}
					format={fmtCount}
				/>
				<p class="note">
					{fill(L.memory, { m, s: yourCount, k: 4 * yourCount, p: 2 * m })}
				</p>
				<p class="note">
					{fill(L.spread, { a: fmt(lang, yourSpread, 1), b: fmt(lang, flatSpread(m), 1) })}
				</p>
			{/if}
			{#if global}
				<p class="note strong">
					{global.count < k
						? L.fewer
						: fill(L.global, { s: global.count, k, a: fmt(lang, global.ari, 2) })}
				</p>
			{/if}
		</div>
	</div>

	{#if algo}
		<div class="treebox">
			<CFTreeView
				tree={step.tree}
				entryColor={(id, leaf) => {
					const j = step.summaries.findIndex((s) => s.id === id);
					return global ? color(global.centreLabels[j]) : leafColour(leaf);
				}}
				path={atGlobal ? [] : (step.event?.path ?? [])}
				entry={atGlobal ? -1 : (step.event?.entry ?? -1)}
				label={L.tree}
			/>
			<p class="note">{L.tree}</p>
		</div>
	{/if}
</div>

<PythonPanel
	code={python({
		strikes: X,
		threshold,
		branching: algo ? branching : 50,
		k,
		yours: !algo && finished ? yourCount : undefined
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
		grid-template-columns: repeat(auto-fit, minmax(190px, 1fr));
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
	.phase {
		margin: 0;
		font-weight: 600;
		min-height: 3em;
	}
	.main {
		display: grid;
		grid-template-columns: minmax(0, 1.5fr) minmax(220px, 1fr);
		gap: 1rem 1.5rem;
		align-items: start;
	}
	.plot {
		min-width: 0;
	}
	.disc {
		fill: color-mix(in srgb, var(--c) 18%, transparent);
		stroke: var(--c);
		stroke-width: 1.5;
	}
	.preview {
		fill: none;
		stroke: var(--ink);
		stroke-width: 2;
		stroke-dasharray: 5 3;
		pointer-events: none;
	}
	.preview.bad {
		stroke: var(--critical);
	}
	.pt {
		fill: var(--c);
		stroke: var(--surface);
		stroke-width: 1;
	}
	.centre {
		stroke: var(--ink);
		stroke-width: 1.5;
		pointer-events: none;
	}
	.tcircle {
		fill: none;
		stroke: var(--ink-2);
		stroke-width: 1.2;
		stroke-dasharray: 4 3;
	}
	.tkey text {
		font-size: 12px;
		fill: var(--ink-2);
		text-anchor: middle;
	}
	.next {
		fill: none;
		stroke: var(--ink);
		stroke-width: 2.5;
		pointer-events: none;
	}
	.nextdot {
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
	.act:focus-visible .focus,
	.act:hover .focus {
		stroke: var(--ink);
		stroke-width: 2;
	}
	.readout {
		background: var(--surface-2);
		border-radius: 8px;
		padding: 0.8rem 1rem;
		display: grid;
		gap: 0.5rem;
	}
	.treebox {
		display: grid;
		gap: 0.4rem;
		overflow-x: auto;
	}
	.note {
		font-size: 0.85rem;
		color: var(--ink-2);
		margin: 0;
	}
	.note.strong {
		color: var(--ink);
		font-weight: 600;
	}
	@media (max-width: 720px) {
		.main {
			grid-template-columns: minmax(0, 1fr);
		}
	}
</style>

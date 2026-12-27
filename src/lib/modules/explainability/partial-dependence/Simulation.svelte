<script lang="ts">
	import { line, scaleLinear } from 'd3';
	import { currentLang, fmt, t } from '#lib/i18n/index.ts';
	import { APPLICATION_FEATURES } from '#lib/data/applications.ts';
	import { centerIce, partialDependence, type PartialDependence } from '#lib/ml/explain.ts';
	import { FEATURE_LABELS, loanModel } from '../model.ts';
	import Chart from '#lib/viz/Chart.svelte';
	import AxisX from '#lib/viz/AxisX.svelte';
	import AxisY from '#lib/viz/AxisY.svelte';
	import Line from '#lib/viz/Line.svelte';
	import DraggablePoints, { type Point } from '#lib/viz/DraggablePoints.svelte';
	import Legend from '#lib/viz/Legend.svelte';
	import Button from '#lib/ui/Button.svelte';
	import SegmentedControl from '#lib/ui/SegmentedControl.svelte';
	import Scoreboard from '#lib/ui/Scoreboard.svelte';
	import PlayControls from '#lib/ui/PlayControls.svelte';
	import { Stepper } from '#lib/ui/stepper.svelte.ts';
	import PythonPanel from '#lib/python/PythonPanel.svelte';
	import { python } from './python.ts';

	const FEATURES = ['income', 'debtRatio', 'yearsInJob'] as const;
	type Feature = (typeof FEATURES)[number];
	/** Grid positions (of 20) of the six handles of your sketch. */
	const HANDLE_IDX = [0, 4, 8, 11, 15, 19];
	const START_Y = 0.5;
	/** Steps of the algorithm's animation: 5 single applicants, all of them, the average. */
	const N_PICK = 5;
	const LAST_STEP = N_PICK + 2;
	const Y_DOMAIN: [number, number] = [0, 1];
	/** Income bands that colour the centred lines (k€). */
	const LOW_INCOME = 30;
	const HIGH_INCOME = 45;

	const text = {
		en: {
			feature: 'Feature',
			scenario:
				'The loan model of this chapter, applied to the 240 training applications: what happens to P(repaid) if only this one feature changes?',
			short: { income: 'income', debtRatio: 'debt ratio', yearsInJob: 'years in job' },
			yAxis: 'P(repaid)',
			chart:
				'Chart of the predicted probability of repayment against one feature: your sketch, and in the algorithm mode one thin line per applicant and their average.',
			hint: 'Drag the six round handles up and down to sketch how P(repaid) depends on the feature. Nothing else is shown yet.',
			handle: 'Handle at {x}: P(repaid) {y}',
			reveal: 'Show the PD curve',
			legYours: 'your sketch',
			legIce: 'one applicant (ICE line)',
			legPd: 'partial dependence (average)',
			legImpossible: 'impossible for this applicant',
			legOwn: 'applicant’s own value',
			legRug: 'training rows (rug)',
			metric: 'RMSD to the PD curve',
			yourSketch: 'Your sketch',
			perfect: 'Perfect match',
			run: 'Build the curve',
			again: 'Build it again',
			reset: 'Reset the sketches',
			stepStart: 'Press the button: the algorithm builds the curve step by step.',
			stepApplicant:
				'Applicant {k} of {n}: income {income} k€, debt ratio {debt} %, {years} years in job, age {age}. The line is the prediction for this applicant if only the {feat} changed; the dot is where they really are (P = {p}).',
			stepAll: 'All 240 applicants, one thin line each.',
			stepAverage:
				'The average of the 240 lines at every grid value is the partial dependence (PD) curve.',
			general:
				'Over the grid the PD curve moves from {a} to {b}. The 240 individual lines move by between {lo} and {hi}.',
			debt: 'Below 25 % the PD curve is almost flat ({d1}), but only {flat} of the 240 lines are: the others wiggle between {lo1} and {hi1}. Above 25 % the lines change by between {lo2} and {hi2}, the average by {d2}. Over the whole range the lines of applicants earning at least 45 k€ change by {hiInc} on average, those under 30 k€ by {loInc}: the average hides that they react differently.',
			years:
				'{pct} % of all ICE points are impossible: years in job cannot exceed age − 20, so they are dashed. The worst case is an applicant aged {age} (years in job at most {max}): {n} of the 20 grid values are larger. The PD average still counts these made-up applicants.',
			exPlain: 'All lines',
			exCentred: 'Centred lines',
			scenarioCentred:
				'The same 240 lines, each shifted to start at 0 at the left end of the grid: you compare how far an applicant’s P(repaid) moves, not where it starts.',
			yAxisC: 'Change in P(repaid)',
			chartC:
				'Chart of the change in the predicted probability of repayment against one feature, every line starting at 0: your sketch, and in the algorithm mode one thin line per applicant and their average.',
			hintC:
				'Every centred line starts at 0, so the first handle stays there. Drag the other five to sketch how much P(repaid) changes on average as the feature grows.',
			handleC: 'Handle at {x}: change {y}',
			legLow: 'applicant earning under 30 k€',
			legMid: 'earning 30–45 k€',
			legHigh: 'earning 45 k€ or more',
			legPdC: 'partial dependence, centred (average)',
			metricC: 'RMSD to the centred PD curve',
			centred:
				'At the right end of the grid the centred lines lie between {lo} and {hi}, the middle half between {q1} and {q3}; the average moves by {pd}. Applicants under 30 k€ move by {loInc} on average, those earning 45 k€ or more by {hiInc}.'
		},
		de: {
			feature: 'Merkmal',
			scenario:
				'Das Kreditmodell dieses Kapitels, angewendet auf die 240 Trainingsanträge: Was passiert mit P(zurückgezahlt), wenn sich nur dieses eine Merkmal ändert?',
			short: { income: 'Einkommen', debtRatio: 'Schuldenquote', yearsInJob: 'Jahre im Job' },
			yAxis: 'P(zurückgezahlt)',
			chart:
				'Diagramm der vorhergesagten Rückzahlungswahrscheinlichkeit gegen ein Merkmal: deine Skizze und im Algorithmus-Modus je eine dünne Linie pro Antrag sowie ihr Mittelwert.',
			hint: 'Zieh die sechs runden Griffe hoch und runter, um zu skizzieren, wie P(zurückgezahlt) vom Merkmal abhängt. Mehr ist noch nicht zu sehen.',
			handle: 'Griff bei {x}: P(zurückgezahlt) {y}',
			reveal: 'PD-Kurve zeigen',
			legYours: 'deine Skizze',
			legIce: 'ein Antrag (ICE-Linie)',
			legPd: 'Partial Dependence (Mittelwert)',
			legImpossible: 'für diesen Antrag unmöglich',
			legOwn: 'echter Wert des Antrags',
			legRug: 'Trainingszeilen (Rug)',
			metric: 'RMSD zur PD-Kurve',
			yourSketch: 'Deine Skizze',
			perfect: 'Perfekte Übereinstimmung',
			run: 'Kurve aufbauen',
			again: 'Nochmal aufbauen',
			reset: 'Skizzen zurücksetzen',
			stepStart: 'Drück den Knopf: Der Algorithmus baut die Kurve Schritt für Schritt auf.',
			stepApplicant:
				'Antrag {k} von {n}: Einkommen {income} T€, Schuldenquote {debt} %, {years} Jahre im Job, Alter {age}. Die Linie ist die Vorhersage für diesen Antrag, wenn sich nur {feat} ändert; der Punkt zeigt, wo er wirklich liegt (P = {p}).',
			stepAll: 'Alle 240 Anträge, je eine dünne Linie.',
			stepAverage:
				'Der Mittelwert der 240 Linien an jedem Gitterwert ist die Partial-Dependence-Kurve (PD).',
			general:
				'Über das Gitter bewegt sich die PD-Kurve von {a} nach {b}. Die 240 einzelnen Linien bewegen sich um {lo} bis {hi}.',
			debt: 'Unter 25 % ist die PD-Kurve fast flach ({d1}), aber nur {flat} der 240 Linien sind es: Die übrigen wackeln zwischen {lo1} und {hi1}. Über 25 % ändern sich die Linien um {lo2} bis {hi2}, der Mittelwert um {d2}. Über den ganzen Bereich ändern sich die Linien von Anträgen mit mindestens 45 T€ Einkommen im Schnitt um {hiInc}, die unter 30 T€ um {loInc}: Der Mittelwert verbirgt, dass sie unterschiedlich reagieren.',
			years:
				'{pct} % aller ICE-Punkte sind unmöglich: Jahre im Job können nicht größer sein als Alter − 20, deshalb sind sie gestrichelt. Der schlimmste Fall ist ein Antrag mit Alter {age} (Jahre im Job höchstens {max}): {n} der 20 Gitterwerte sind größer. Der PD-Mittelwert zählt diese erfundenen Anträge trotzdem mit.',
			exPlain: 'Alle Linien',
			exCentred: 'Zentrierte Linien',
			scenarioCentred:
				'Dieselben 240 Linien, jede so verschoben, dass sie am linken Ende des Gitters bei 0 beginnt: Du vergleichst, wie weit sich P(zurückgezahlt) eines Antrags bewegt, nicht wo es startet.',
			yAxisC: 'Änderung von P(zurückgezahlt)',
			chartC:
				'Diagramm der Änderung der vorhergesagten Rückzahlungswahrscheinlichkeit gegen ein Merkmal, jede Linie beginnt bei 0: deine Skizze und im Algorithmus-Modus je eine dünne Linie pro Antrag sowie ihr Mittelwert.',
			hintC:
				'Jede zentrierte Linie beginnt bei 0, deshalb bleibt der erste Griff dort. Zieh die anderen fünf, um zu skizzieren, wie stark sich P(zurückgezahlt) im Mittel ändert, wenn das Merkmal wächst.',
			handleC: 'Griff bei {x}: Änderung {y}',
			legLow: 'Antrag mit unter 30 T€ Einkommen',
			legMid: '30–45 T€ Einkommen',
			legHigh: '45 T€ Einkommen oder mehr',
			legPdC: 'Partial Dependence, zentriert (Mittelwert)',
			metricC: 'RMSD zur zentrierten PD-Kurve',
			centred:
				'Am rechten Ende des Gitters liegen die zentrierten Linien zwischen {lo} und {hi}, die mittlere Hälfte zwischen {q1} und {q3}; der Mittelwert bewegt sich um {pd}. Anträge unter 30 T€ bewegen sich im Schnitt um {loInc}, die mit 45 T€ oder mehr um {hiInc}.'
		}
	};

	const lang = $derived(currentLang());
	const L = $derived(text[lang]);
	const fill = (s: string, vars: Record<string, string | number>) =>
		s.replace(/\{(\w+)\}/g, (_, k) => String(vars[k]));
	const signed = (v: number, d = 2) =>
		Math.abs(v) < 0.005 ? fmt(lang, 0, d) : (v > 0 ? '+' : '') + fmt(lang, v, d);

	const model = loanModel();
	const probTrain = model.proba(model.Xtrain);
	const mean = (a: number[]) => a.reduce((x, y) => x + y, 0) / a.length;

	const cache: Partial<Record<Feature, PartialDependence>> = {};
	function pdFor(f: Feature): PartialDependence {
		return (cache[f] ??= partialDependence(
			model.proba,
			model.Xtrain,
			APPLICATION_FEATURES.indexOf(f)
		));
	}

	/** Five applicants spread over the age range, shown one at a time. */
	const picks = (() => {
		const byAge = model.Xtrain.map((_, i) => i).sort(
			(a, b) => model.Xtrain[a][3] - model.Xtrain[b][3] || a - b
		);
		return [0.02, 0.25, 0.5, 0.75, 0.98].map((q) => byAge[Math.floor(q * (byAge.length - 1))]);
	})();

	let example = $state<'plain' | 'centred'>('plain');
	let feature = $state<Feature>('income');
	let mode = $state<'manual' | 'model'>('manual');
	let reveal = $state<'off' | 'on'>('off');
	const freshSketch = (y: number) => ({
		income: HANDLE_IDX.map(() => y),
		debtRatio: HANDLE_IDX.map(() => y),
		yearsInJob: HANDLE_IDX.map(() => y)
	});
	/** One sketch per feature and example: centred sketches start (and stay) at 0 on the left. */
	let sketches = $state({ plain: freshSketch(START_Y), centred: freshSketch(0) });
	const isC = $derived(example === 'centred');
	const sketch = $derived(sketches[example]);
	let ran = $state(false);
	const stepper = new Stepper({ interval: 1200 });

	const fi = $derived(APPLICATION_FEATURES.indexOf(feature));
	const pdRaw = $derived(pdFor(feature));
	/** What the chart shows: the ICE lines as they are, or centred at the first grid value. */
	const pd = $derived(isC ? centerIce(pdRaw) : pdRaw);
	/** Centred y range: the lines' range, padded and rounded out to tenths. */
	const yDomain = $derived.by((): [number, number] => {
		if (!isC) return Y_DOMAIN;
		const all = pd.ice.flat();
		return [
			Math.floor((Math.min(...all) - 0.03) * 10) / 10,
			Math.ceil((Math.max(...all) + 0.03) * 10) / 10
		];
	});
	const incomeBand = model.Xtrain.map((r) =>
		r[0] < LOW_INCOME ? 'low' : r[0] >= HIGH_INCOME ? 'high' : 'mid'
	);
	/** The dot of an applicant's own value, on the chart's scale. */
	const ownY = (r: number) => probTrain[r] - (isC ? pdRaw.ice[r][0] : 0);
	const grid = $derived(pd.grid);
	const xDomain = $derived<[number, number]>([grid[0], grid[grid.length - 1]]);
	const featureValues = $derived(model.Xtrain.map((r) => r[fi]));
	/** Per row: how many grid values (a prefix) are possible for that applicant. */
	const feasible = $derived(
		model.Xtrain.map((r) =>
			feature === 'yearsInJob' ? grid.filter((v) => v <= r[3] - 20).length : grid.length
		)
	);

	const handles = $derived<Point[]>(
		HANDLE_IDX.map((g, k) => ({ x: grid[g], y: sketch[feature][k] }))
	);
	function setHandles(next: Point[]) {
		sketches[example][feature] = next.map((p, k) => (isC && k === 0 ? 0 : Number(p.y.toFixed(2))));
	}
	/** Your sketch, linearly interpolated at the grid. */
	const yours = $derived(
		grid.map((v) => {
			const xs = handles.map((h) => h.x);
			if (v <= xs[0]) return handles[0].y;
			for (let k = 1; k < xs.length; k++) {
				if (v <= xs[k]) {
					const w = (v - xs[k - 1]) / (xs[k] - xs[k - 1]);
					return handles[k - 1].y + w * (handles[k].y - handles[k - 1].y);
				}
			}
			return handles[handles.length - 1].y;
		})
	);
	const rmsd = $derived(Math.sqrt(mean(yours.map((v, k) => (v - pd.average[k]) ** 2))));

	const step = $derived(ran ? stepper.index : -1);
	const nSel = $derived(Math.min(Math.max(step, 0), N_PICK));
	const showAll = $derived(mode === 'model' && step >= N_PICK + 1);
	const showPd = $derived(
		(mode === 'model' && step >= LAST_STEP) || (mode === 'manual' && reveal === 'on')
	);
	const selected = $derived(picks.slice(0, mode === 'model' ? nSel : 0));
	const current = $derived(
		mode === 'model' && step >= 1 && step <= N_PICK ? picks[step - 1] : null
	);

	/** Numbers read off the curves for the explanation under the chart. */
	const facts = $derived.by(() => {
		const last = grid.length - 1;
		const total = pd.ice.map((l) => l[last] - l[0]);
		const out = {
			a: pd.average[0],
			b: pd.average[last],
			lo: Math.min(...total),
			hi: Math.max(...total)
		};
		let debt = null;
		if (feature === 'debtRatio') {
			const kc = grid.findIndex((v) => v >= 25);
			const below = pd.ice.map((l) => l[kc] - l[0]);
			const above = pd.ice.map((l) => l[last] - l[kc]);
			const inc = model.Xtrain.map((r) => r[0]);
			const meanWhere = (cond: (i: number) => boolean) => mean(total.filter((_, i) => cond(i)));
			debt = {
				d1: pd.average[kc] - pd.average[0],
				d2: pd.average[last] - pd.average[kc],
				flat: below.filter((v) => Math.abs(v) < 0.02).length,
				lo1: Math.min(...below),
				hi1: Math.max(...below),
				lo2: Math.min(...above),
				hi2: Math.max(...above),
				hiInc: meanWhere((i) => inc[i] >= 45),
				loInc: meanWhere((i) => inc[i] < 30)
			};
		}
		let years = null;
		if (feature === 'yearsInJob') {
			const cells = feasible.reduce((s, c) => s + grid.length - c, 0);
			let worst = 0;
			feasible.forEach((c, i) => {
				if (c < feasible[worst]) worst = i;
			});
			years = {
				pct: (100 * cells) / (feasible.length * grid.length),
				age: model.Xtrain[worst][3],
				max: model.Xtrain[worst][3] - 20,
				n: grid.length - feasible[worst]
			};
		}
		let centred = null;
		if (isC) {
			const sorted = [...total].sort((a, b) => a - b);
			const q = (p: number) => sorted[Math.floor(p * (sorted.length - 1))];
			const band = (b: string) => mean(total.filter((_, i) => incomeBand[i] === b));
			centred = {
				q1: q(0.25),
				q3: q(0.75),
				pd: pd.average[last],
				loInc: band('low'),
				hiInc: band('high')
			};
		}
		return { ...out, debt, years, centred };
	});

	$effect(() => () => stepper.pause());

	function clearFit() {
		stepper.pause();
		ran = false;
		stepper.load(0, { play: false });
	}
	function setExample(next: 'plain' | 'centred') {
		if (next === example) return;
		example = next;
		feature = next === 'centred' ? 'debtRatio' : 'income';
		reveal = 'off';
		clearFit();
	}
	function setFeature(next: Feature) {
		if (next === feature) return;
		feature = next;
		clearFit();
	}
	function setMode(next: 'manual' | 'model') {
		if (next === mode) return;
		mode = next;
		if (next === 'manual') clearFit();
	}
	function runFit() {
		ran = true;
		stepper.load(LAST_STEP + 1);
	}
	function reset() {
		clearFit();
		reveal = 'off';
		sketches = { plain: freshSketch(START_Y), centred: freshSketch(0) };
	}

	let boxWidth = $state(0);
	const chartHeight = $derived(Math.round(Math.min(Math.max(boxWidth * 0.7, 300), 420)));

	const featureOptions = $derived(
		FEATURES.map((f) => ({ value: f, label: FEATURE_LABELS[lang][f] }))
	);
	const modeOptions = $derived([
		{ value: 'manual' as const, label: t(lang, 'fit.manual') },
		{ value: 'model' as const, label: t(lang, 'fit.model') }
	]);
	const exampleOptions = $derived([
		{ value: 'plain' as const, label: L.exPlain },
		{ value: 'centred' as const, label: L.exCentred }
	]);
	const revealOptions = $derived([
		{ value: 'off' as const, label: lang === 'de' ? 'aus' : 'off' },
		{ value: 'on' as const, label: lang === 'de' ? 'an' : 'on' }
	]);
	const legendItems = $derived([
		{ label: L.legRug, color: 'var(--series-1)', kind: 'swatch' as const, opacity: 0.4 },
		{ label: L.legYours, color: 'var(--series-3)', dashed: mode === 'model' },
		...(showAll && isC
			? [
					{ label: L.legLow, color: 'var(--series-7)' },
					{ label: L.legMid, color: 'var(--ink-2)' },
					{ label: L.legHigh, color: 'var(--series-1)' }
				]
			: selected.length || showAll
				? [{ label: L.legIce, color: 'var(--series-1)' }]
				: []),
		...((selected.length || showAll) && feature === 'yearsInJob'
			? [{ label: L.legImpossible, color: 'var(--series-1)', dashed: true }]
			: []),
		...(selected.length
			? [{ label: L.legOwn, color: 'var(--series-1)', kind: 'dot' as const }]
			: []),
		...(showPd ? [{ label: isC ? L.legPdC : L.legPd, color: 'var(--series-2)' }] : [])
	]);

	const caption = $derived.by(() => {
		if (!ran) return L.stepStart;
		if (current !== null) {
			const r = model.Xtrain[current];
			return fill(L.stepApplicant, {
				k: step,
				n: N_PICK,
				income: fmt(lang, r[0], 0),
				debt: fmt(lang, r[1], 0),
				years: fmt(lang, r[2], 0),
				age: fmt(lang, r[3], 0),
				feat: L.short[feature],
				p: fmt(lang, probTrain[current], 2)
			});
		}
		if (step === 0) return L.stepStart;
		return step === N_PICK + 1 ? L.stepAll : L.stepAverage;
	});
	const insight = $derived.by(() => {
		if (!(mode === 'model' && step >= LAST_STEP)) return [];
		const f = facts;
		if (f.centred) {
			const c = f.centred;
			const out = [
				fill(L.centred, {
					lo: signed(f.lo),
					hi: signed(f.hi),
					q1: signed(c.q1),
					q3: signed(c.q3),
					pd: signed(c.pd),
					loInc: signed(c.loInc),
					hiInc: signed(c.hiInc)
				})
			];
			if (f.years)
				out.push(
					fill(L.years, {
						pct: fmt(lang, f.years.pct, 0),
						age: f.years.age,
						max: f.years.max,
						n: f.years.n
					})
				);
			return out;
		}
		const lines = [
			fill(L.general, {
				a: fmt(lang, f.a, 2),
				b: fmt(lang, f.b, 2),
				lo: signed(f.lo),
				hi: signed(f.hi)
			})
		];
		if (f.debt) {
			const d = f.debt;
			lines.push(
				fill(L.debt, {
					d1: signed(d.d1),
					flat: d.flat,
					lo1: signed(d.lo1),
					hi1: signed(d.hi1),
					lo2: signed(d.lo2),
					hi2: signed(d.hi2),
					d2: signed(d.d2),
					hiInc: signed(d.hiInc),
					loInc: signed(d.loInc)
				})
			);
		}
		if (f.years) {
			lines.push(
				fill(L.years, {
					pct: fmt(lang, f.years.pct, 0),
					age: f.years.age,
					max: f.years.max,
					n: f.years.n
				})
			);
		}
		return lines;
	});

	/** Path of an ICE line from grid index `from` to the end (the impossible stretch). */
	function segment(l: number[], from: number, x: (v: number) => number, y: (v: number) => number) {
		return (
			line<number>()
				.x((_, k) => x(grid[from + k]))
				.y((v) => y(v))(l.slice(from)) ?? undefined
		);
	}

	const fmtNum = (v: number) => fmt(lang, v, 0);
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
		<p class="note scenario">{isC ? L.scenarioCentred : L.scenario}</p>
	</div>
	<div class="top">
		<div class="field">
			<span class="label">{L.feature}</span>
			<SegmentedControl
				label={L.feature}
				options={featureOptions}
				bind:value={() => feature, setFeature}
			/>
		</div>
	</div>
	<div class="field">
		<span class="label">{t(lang, 'fit.mode')}</span>
		<SegmentedControl
			label={t(lang, 'fit.mode')}
			options={modeOptions}
			bind:value={() => mode, setMode}
		/>
	</div>

	{#if mode === 'manual'}
		<div class="controls">
			<div class="field">
				<span class="label">{L.reveal}</span>
				<SegmentedControl label={L.reveal} options={revealOptions} bind:value={reveal} />
			</div>
			<div class="buttons">
				<Button onclick={reset}>{L.reset}</Button>
			</div>
		</div>
	{:else}
		<div class="controls">
			<div class="buttons">
				<Button variant="primary" onclick={runFit}>{ran ? L.again : L.run}</Button>
				<Button onclick={reset}>{L.reset}</Button>
			</div>
		</div>
		<PlayControls {stepper} />
	{/if}

	<div class="main">
		<div class="plot" bind:clientWidth={boxWidth}>
			<Chart label={isC ? L.chartC : L.chart} height={chartHeight}>
				{#snippet children({ innerWidth, innerHeight })}
					{@const x = scaleLinear().domain(xDomain).range([0, innerWidth])}
					{@const y = scaleLinear().domain(yDomain).range([innerHeight, 0])}
					{@const path = line<number>()
						.x((_, k) => x(grid[k]))
						.y((v) => y(v))}
					<AxisY
						scale={y}
						{innerWidth}
						label={isC ? L.yAxisC : L.yAxis}
						grid
						format={(v) => fmt(lang, v, 1)}
					/>
					<AxisX
						scale={x}
						{innerHeight}
						label={FEATURE_LABELS[lang][feature]}
						ticks={6}
						format={fmtNum}
					/>
					{#each featureValues as v, i (i)}
						{#if v >= xDomain[0] && v <= xDomain[1]}
							<line class="rug" x1={x(v)} x2={x(v)} y1={innerHeight - 7} y2={innerHeight} />
						{/if}
					{/each}
					{#if showAll}
						{#each pd.ice as l, i (i)}
							{@const n = feasible[i]}
							{@const band = isC ? incomeBand[i] : ''}
							<path class="ice {band}" d={path(l.slice(0, n)) ?? undefined} />
							{#if n < l.length}
								<path class="ice impossible {band}" d={segment(l, n - 1, x, y)} />
							{/if}
						{/each}
					{/if}
					{#each selected as r (r)}
						{@const l = pd.ice[r]}
						{@const n = feasible[r]}
						{@const own = model.Xtrain[r][fi]}
						{@const band = isC ? incomeBand[r] : ''}
						<path class="ice own {band}" d={path(l.slice(0, n)) ?? undefined} />
						{#if n < l.length}
							<path class="ice own impossible {band}" d={segment(l, n - 1, x, y)} />
						{/if}
						{#if own >= xDomain[0] && own <= xDomain[1]}
							<circle class="pt" cx={x(own)} cy={y(ownY(r))} r="5" />
						{/if}
					{/each}
					{#if showPd}
						<Line
							points={grid.map((v, k) => ({ x: v, y: pd.average[k] }))}
							xScale={x}
							yScale={y}
							color="var(--series-2)"
							width={3.5}
						/>
					{/if}
					<Line
						points={grid.map((v, k) => ({ x: v, y: yours[k] }))}
						xScale={x}
						yScale={y}
						color="var(--series-3)"
						dashed={mode === 'model'}
						width={2.5}
					/>
					{#if mode === 'manual'}
						<DraggablePoints
							bind:points={() => handles, setHandles}
							xScale={x}
							yScale={y}
							{innerWidth}
							{innerHeight}
							stepY={0.01}
							radius={8}
							color="var(--series-3)"
							describe={(p) =>
								fill(isC ? L.handleC : L.handle, { x: fmt(lang, p.x, 1), y: fmt(lang, p.y, 2) })}
						/>
					{/if}
				{/snippet}
			</Chart>
			{#if mode === 'manual'}<p class="hint">{isC ? L.hintC : L.hint}</p>{/if}
			<Legend items={legendItems} />
		</div>

		<div class="readout">
			<Scoreboard
				metric={isC ? L.metricC : L.metric}
				yoursLabel={L.yourSketch}
				yours={rmsd}
				best={0}
				bestLabel={L.perfect}
				matchedText=""
				showGap={false}
				format={(v) => fmt(lang, v, 3)}
			/>
			{#if mode === 'model'}
				<p class="note caption" aria-live="polite">{caption}</p>
				{#each insight as s, i (i)}
					<p class="note">{s}</p>
				{/each}
			{/if}
		</div>
	</div>
</div>

<PythonPanel
	code={python({ feature, handleIdx: HANDLE_IDX, sketch: sketch[feature], centred: isC })}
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
	.buttons {
		display: flex;
		flex-wrap: wrap;
		gap: 0.4rem;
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
	.hint {
		margin: 0.25rem 0 0.5rem;
		font-size: 0.85rem;
		color: var(--ink-2);
	}
	.rug {
		stroke: var(--series-1);
		stroke-opacity: 0.4;
		stroke-width: 1.5;
	}
	.ice {
		fill: none;
		stroke: var(--series-1);
		stroke-opacity: 0.08;
		stroke-width: 1.2;
	}
	.ice.impossible {
		stroke-dasharray: 3 3;
		stroke-opacity: 0.06;
	}
	.ice.low {
		stroke: var(--series-7);
		stroke-opacity: 0.14;
	}
	.ice.mid {
		stroke: var(--ink-2);
		stroke-opacity: 0.05;
	}
	.ice.high {
		stroke-opacity: 0.12;
	}
	.ice.own {
		stroke-opacity: 0.9;
		stroke-width: 2;
	}
	.ice.own.impossible {
		stroke-opacity: 0.55;
	}
	.pt {
		fill: var(--series-1);
		stroke: var(--surface);
		stroke-width: 1.5;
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
	.caption {
		color: var(--ink);
	}
	@media (max-width: 720px) {
		.main {
			grid-template-columns: minmax(0, 1fr);
		}
	}
</style>

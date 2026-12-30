<script lang="ts">
	import { scaleLinear } from 'd3';
	import { currentLang, fmt, t } from '#lib/i18n/index.ts';
	import { fitPca, projectedVariance } from '#lib/ml/pca.ts';
	import {
		bodySizes,
		BODY_BOUNDS,
		CLOUD_BOUNDS,
		correlatedCloud,
		heightWeight
	} from '#lib/data/clusters.ts';
	import { standardize } from '#lib/ml/linear.ts';
	import Chart from '#lib/viz/Chart.svelte';
	import AxisX from '#lib/viz/AxisX.svelte';
	import AxisY from '#lib/viz/AxisY.svelte';
	import Line from '#lib/viz/Line.svelte';
	import DraggablePoints, { type Point } from '#lib/viz/DraggablePoints.svelte';
	import Legend from '#lib/viz/Legend.svelte';
	import Slider from '#lib/ui/Slider.svelte';
	import Button from '#lib/ui/Button.svelte';
	import SegmentedControl from '#lib/ui/SegmentedControl.svelte';
	import Scoreboard from '#lib/ui/Scoreboard.svelte';
	import PlayControls from '#lib/ui/PlayControls.svelte';
	import { Stepper } from '#lib/ui/stepper.svelte.ts';
	import PythonPanel from '#lib/python/PythonPanel.svelte';
	import Spread, { type Strip } from './Spread.svelte';
	import { python, pythonCloud, pythonUnits, type Units } from './python.ts';

	type Example = 'body' | 'units' | 'cloud';
	const CLOUD_DEFAULT = { rho: 0.8, sd2: 1 };
	type Bounds = [[number, number], [number, number]];

	const START_ANGLE = 0;
	const SWEEP_STEPS = 90;
	const UNITS: Units[] = ['m', 'cm', 'mm', 'z'];

	const text = {
		en: {
			angle: 'Angle of your axis (°)',
			angleShort: 'Angle',
			hint: 'Drag the round handle to rotate your axis, or use the slider. The dots on each axis are the projections of the people; hover over an axis, or its strip below, to see where each person lands.',
			xAxis: 'Height (cm)',
			yAxis: 'Arm span (cm)',
			chart:
				'Scatter plot of height against arm span for 40 people with equal scaling on both axes, your axis through the mean, perpendicular lines to the projections and, after fitting, the two principal components.',
			handle: 'Handle of your axis, angle {a} degrees',
			legData: 'people',
			legProj: 'projections',
			legYours: 'your axis',
			legSweep: 'sweeping axis',
			legPcs: 'PC1 and PC2',
			metric: 'Variance kept',
			varAlong: 'Variance along the axis',
			total: 'Total variance',
			share: 'Share of the total',
			curveChart:
				'Line chart of the variance along an axis for every angle from 0 to 180 degrees, with your angle and the current sweep position marked.',
			curveAxis: 'axis angle',
			curveLabel: 'Variance along the axis by angle',
			curveNote:
				'The curve is a sinusoid: it peaks at PC1 and bottoms out at PC2, exactly 90° further.',
			legCurve: 'variance along the axis',
			legMax: 'maximum (PC1)',
			legMin: 'minimum (PC2)',
			restart: 'Sweep again',
			pc1: 'PC1 points at {a}° and keeps {s} % of the variance.',
			pc2: 'PC2 is at right angles and keeps the remaining {s} %.',
			exBody: 'Body sizes',
			exUnits: 'Different units',
			exCloud: 'Your own cloud',
			scenarioBody: 'Height and arm span of 40 people, both in centimetres.',
			scenarioCloud:
				'Two features in the same unit: x₁ with standard deviation 1, and x₂. Set how strongly they are correlated and how much x₂ spreads, then compare.',
			rho: 'Correlation ρ',
			sd2: 'Spread of x₂ (σ₂ / σ₁)',
			chartCloud:
				'Scatter plot of 40 points with the chosen correlation and spread, equal scaling on both axes, your axis and the axis at right angles through the mean, their projections and, after fitting, the two principal components.',
			scenarioUnits:
				'Height and weight of 40 people. Choose the unit of height, or standardise both features.',
			units: 'Units',
			uM: 'm, kg',
			uCm: 'cm, kg',
			uMm: 'mm, kg',
			uZ: 'standardised',
			xUnits: { m: 'Height (m)', cm: 'Height (cm)', mm: 'Height (mm)', z: 'Height (standardised)' },
			yUnits: {
				m: 'Weight (kg)',
				cm: 'Weight (kg)',
				mm: 'Weight (kg)',
				z: 'Weight (standardised)'
			},
			chartUnits:
				'Scatter plot of height against weight for 40 people in the chosen units, with equal scaling on both axes, your axis through the mean, perpendicular lines to the projections and, after fitting, the two principal components.',
			mixed: 'mixed units',
			tableTitle: 'PC1 for each choice of units',
			tableUnits: 'Units',
			tableKept: 'PC1 keeps of',
			tableHeight: 'height',
			tableWeight: 'weight',
			tableNote:
				'Same people, same information: only the unit changed. Standardised, both features count the same.',
			legPerp: 'at right angles',
			along: 'Along your axis ({a})',
			perp: 'At right angles ({a})',
			stripLabel:
				'Strip plot of the 40 projections onto the axis at {a}, centred on the mean, with a band of one standard deviation on either side; variance {v}.',
			spreadNote:
				'The band covers one standard deviation either side of the mean. Rotating moves spread from one axis to the other, but the two variances always add up to the total: {a} + {b} = {t}.'
		},
		de: {
			angle: 'Winkel deiner Achse (°)',
			angleShort: 'Winkel',
			hint: 'Zieh den runden Griff, um deine Achse zu drehen, oder nutze den Regler. Die Punkte auf jeder Achse sind die Projektionen der Personen; fahr mit der Maus über eine Achse oder ihren Streifen darunter, um zu sehen, wo jede Person landet.',
			xAxis: 'Körpergröße (cm)',
			yAxis: 'Armspannweite (cm)',
			chart:
				'Streudiagramm von Körpergröße gegen Armspannweite für 40 Personen mit gleichem Maßstab auf beiden Achsen, deiner Achse durch den Mittelpunkt, Loten auf die Projektionen und nach dem Anpassen den beiden Hauptkomponenten.',
			handle: 'Griff deiner Achse, Winkel {a} Grad',
			legData: 'Personen',
			legProj: 'Projektionen',
			legYours: 'deine Achse',
			legSweep: 'laufende Achse',
			legPcs: 'PC1 und PC2',
			metric: 'Erhaltene Varianz',
			varAlong: 'Varianz entlang der Achse',
			total: 'Gesamtvarianz',
			share: 'Anteil an der Gesamtvarianz',
			curveChart:
				'Liniendiagramm der Varianz entlang einer Achse für jeden Winkel von 0 bis 180 Grad, mit deinem Winkel und der aktuellen Position der laufenden Achse.',
			curveAxis: 'Achsenwinkel',
			curveLabel: 'Varianz entlang der Achse je Winkel',
			curveNote:
				'Die Kurve ist eine Sinuswelle: Sie hat ihr Maximum bei PC1 und ihr Minimum bei PC2, genau 90° weiter.',
			legCurve: 'Varianz entlang der Achse',
			legMax: 'Maximum (PC1)',
			legMin: 'Minimum (PC2)',
			restart: 'Noch einmal durchlaufen',
			pc1: 'PC1 zeigt in Richtung {a}° und erhält {s} % der Varianz.',
			pc2: 'PC2 steht im rechten Winkel darauf und erhält die übrigen {s} %.',
			exBody: 'Körpergrößen',
			exUnits: 'Verschiedene Einheiten',
			exCloud: 'Eigene Wolke',
			scenarioBody: 'Körpergröße und Armspannweite von 40 Personen, beide in Zentimetern.',
			scenarioCloud:
				'Zwei Merkmale in derselben Einheit: x₁ mit Standardabweichung 1 und x₂. Stell ein, wie stark sie korrelieren und wie weit x₂ streut, und vergleiche.',
			rho: 'Korrelation ρ',
			sd2: 'Streuung von x₂ (σ₂ / σ₁)',
			chartCloud:
				'Streudiagramm von 40 Punkten mit der gewählten Korrelation und Streuung, gleichem Maßstab auf beiden Achsen, deiner Achse und der Achse im rechten Winkel durch den Mittelpunkt, ihren Projektionen und nach dem Anpassen den beiden Hauptkomponenten.',
			scenarioUnits:
				'Körpergröße und Gewicht von 40 Personen. Wähl die Einheit der Größe oder standardisiere beide Merkmale.',
			units: 'Einheiten',
			uM: 'm, kg',
			uCm: 'cm, kg',
			uMm: 'mm, kg',
			uZ: 'standardisiert',
			xUnits: {
				m: 'Körpergröße (m)',
				cm: 'Körpergröße (cm)',
				mm: 'Körpergröße (mm)',
				z: 'Körpergröße (standardisiert)'
			},
			yUnits: {
				m: 'Gewicht (kg)',
				cm: 'Gewicht (kg)',
				mm: 'Gewicht (kg)',
				z: 'Gewicht (standardisiert)'
			},
			chartUnits:
				'Streudiagramm von Körpergröße gegen Gewicht für 40 Personen in den gewählten Einheiten, mit gleichem Maßstab auf beiden Achsen, deiner Achse durch den Mittelpunkt, Loten auf die Projektionen und nach dem Anpassen den beiden Hauptkomponenten.',
			mixed: 'gemischte Einheiten',
			tableTitle: 'PC1 je Wahl der Einheiten',
			tableUnits: 'Einheiten',
			tableKept: 'PC1 erhält von',
			tableHeight: 'Größe',
			tableWeight: 'Gewicht',
			tableNote:
				'Dieselben Personen, dieselbe Information: Nur die Einheit hat sich geändert. Standardisiert zählen beide Merkmale gleich.',
			legPerp: 'im rechten Winkel',
			along: 'Entlang deiner Achse ({a})',
			perp: 'Im rechten Winkel dazu ({a})',
			stripLabel:
				'Streifendiagramm der 40 Projektionen auf die Achse bei {a}, um den Mittelwert zentriert, mit einem Band von einer Standardabweichung auf jeder Seite; Varianz {v}.',
			spreadNote:
				'Das Band reicht eine Standardabweichung zu beiden Seiten des Mittelwerts. Drehen verschiebt Streuung von einer Achse auf die andere, aber die beiden Varianzen ergeben zusammen immer die Gesamtvarianz: {a} + {b} = {t}.'
		}
	};

	const uid = $props.id();
	const lang = $derived(currentLang());
	const L = $derived(text[lang]);
	const fill = (s: string, vars: Record<string, string | number>) =>
		s.replace(/\{(\w+)\}/g, (_, k) => String(vars[k]));

	const rad = (deg: number) => (deg * Math.PI) / 180;
	const BODY = bodySizes.map((p) => [p.x, p.y]);
	/** Height in cm and weight in kg; the other units are derived from it. */
	const HW = heightWeight.map((p) => [p.x, p.y]);
	const HW_Z = standardize(HW).Z;
	function inUnits(u: Units): number[][] {
		if (u === 'z') return HW_Z;
		const f = u === 'm' ? 0.01 : u === 'mm' ? 10 : 1;
		return HW.map(([h, w]) => [Number((h * f).toFixed(2)), w]);
	}

	/** Square plot window (equal scaling) around the data; raw units never go below 0. */
	function squareBounds(X: number[][], raw: boolean): Bounds {
		const lo = [0, 1].map((j) => Math.min(...X.map((r) => r[j])));
		const hi = [0, 1].map((j) => Math.max(...X.map((r) => r[j])));
		const span = 1.15 * Math.max(hi[0] - lo[0], hi[1] - lo[1]);
		const side = (j: number): [number, number] => {
			let a = (lo[j] + hi[j]) / 2 - span / 2;
			if (raw && a < 0) a = 0;
			return [a, a + span];
		};
		return [side(0), side(1)];
	}

	/** Everything that depends only on the data shown. */
	function analyse(X: number[][], bounds: Bounds) {
		const pca = fitPca(X);
		const totalVar = pca.explainedVariance.reduce((a, b) => a + b, 0);
		// Rounded to 0.1° first, so that a direction just below 180° reads as 0°.
		const pc1Angle =
			Number(
				(
					((Math.atan2(pca.components[0][1], pca.components[0][0]) * 180) / Math.PI + 180) %
					180
				).toFixed(1)
			) % 180;
		const curve = Array.from({ length: 181 }, (_, a) => ({
			x: a,
			y: projectedVariance(X, rad(a))
		}));
		const span = bounds[0][1] - bounds[0][0];
		// Share of each feature's own variance that PC1 keeps: loading² · λ₁ / Var(feature).
		const kept = [0, 1].map(
			(j) =>
				(pca.components[0][j] ** 2 * pca.explainedVariance[0]) /
				projectedVariance(X, j === 0 ? 0 : Math.PI / 2)
		);
		return {
			X,
			bounds,
			span,
			pca,
			mean: { x: pca.mean[0], y: pca.mean[1] },
			totalVar,
			pc1Angle,
			pc1Share: pca.explainedVarianceRatio[0],
			curve,
			curveMax: Math.max(...curve.map((p) => p.y)),
			sweep: [...Array.from({ length: SWEEP_STEPS }, (_, i) => (i * 180) / SWEEP_STEPS), pc1Angle],
			kept
		};
	}
	type Analysis = ReturnType<typeof analyse>;

	const bodyData = analyse(BODY, BODY_BOUNDS);
	const unitData = Object.fromEntries(
		UNITS.map((u) => {
			const X = inUnits(u);
			return [u, analyse(X, squareBounds(X, u !== 'z'))];
		})
	) as Record<Units, Analysis>;

	let example = $state<Example>('body');
	let units = $state<Units>('cm');
	let rho = $state(CLOUD_DEFAULT.rho);
	let sd2 = $state(CLOUD_DEFAULT.sd2);
	const cloud = $derived(correlatedCloud(rho, sd2).map((p) => [p.x, p.y]));
	const cloudData = $derived(analyse(cloud, CLOUD_BOUNDS));
	const D = $derived(
		example === 'body' ? bodyData : example === 'cloud' ? cloudData : unitData[units]
	);
	/** Decimals for variances: the standardised and the unit-free cloud have small numbers. */
	const dec = $derived(example === 'cloud' || (example === 'units' && units === 'z') ? 2 : 1);
	const X = $derived(D.X);
	const pca = $derived(D.pca);
	const mean = $derived(D.mean);
	const totalVar = $derived(D.totalVar);
	const pc1Angle = $derived(D.pc1Angle);
	const pc1Share = $derived(D.pc1Share);
	const curve = $derived(D.curve);
	const curveMax = $derived(D.curveMax);
	const SPAN = $derived(D.span);
	const bounds = $derived(D.bounds);
	/** Distance of the drag handle from the mean. */
	const handleR = $derived(0.4 * SPAN);
	const share = (deg: number) => projectedVariance(X, rad(deg)) / totalVar;
	const varUnit = $derived(
		example === 'body' ? ' cm²' : example === 'cloud' || units === 'z' ? '' : ` (${L.mixed})`
	);

	let mode = $state<'manual' | 'model'>('manual');
	let angle = $state(START_ANGLE);
	let path = $state<number[]>([]);
	const stepper = new Stepper({ interval: 60 });
	$effect(() => () => stepper.pause());

	const done = $derived(mode === 'model' && path.length > 0 && stepper.atEnd);
	const sweepAngle = $derived(mode === 'model' && path.length ? path[stepper.index] : null);
	const shownAngle = $derived(sweepAngle ?? angle);
	const shownShare = $derived(share(shownAngle));
	const shownColor = $derived(sweepAngle !== null ? 'var(--series-2)' : 'var(--series-3)');
	/** Which axis the projections are dropped onto: 0 = your axis, 1 = the one at right angles (while hovered). */
	let hoverAxis = $state<0 | 1 | null>(null);
	const focusAxis = $derived(hoverAxis ?? 0);
	/** Pointer held on the handle or the slider, or resting on the handle. */
	let pressing = $state(false);
	let overHandle = $state(false);
	/** The dashed drop lines only appear while you look at an axis, turn it, or the sweep plays. */
	const showDrops = $derived(hoverAxis !== null || pressing || overHandle || stepper.playing);
	const projColor = $derived(focusAxis === 0 ? shownColor : 'var(--muted)');

	const inside = (p: Point) =>
		p.x >= bounds[0][0] && p.x <= bounds[0][1] && p.y >= bounds[1][0] && p.y <= bounds[1][1];
	/** The handle sits on whichever side of the mean stays inside the plot. */
	const handles = $derived.by<Point[]>(() => {
		const d = { x: handleR * Math.cos(rad(angle)), y: handleR * Math.sin(rad(angle)) };
		const p = { x: mean.x + d.x, y: mean.y + d.y };
		return [inside(p) ? p : { x: mean.x - d.x, y: mean.y - d.y }];
	});
	function setHandles(next: Point[]) {
		const dx = next[0].x - mean.x;
		const dy = next[0].y - mean.y;
		if (Math.hypot(dx, dy) < SPAN / 100) return;
		let deg = (Math.atan2(dy, dx) * 180) / Math.PI;
		if (deg < 0) deg += 180;
		if (deg >= 180) deg -= 180;
		angle = Number(deg.toFixed(1));
	}

	let sweptOnce = $state(false);
	$effect(() => {
		if (done && example === 'units') sweptOnce = true;
	});

	function runSweep() {
		path = D.sweep;
		stepper.load(path.length);
	}
	function clearPath() {
		stepper.pause();
		path = [];
		stepper.load(0, { play: false });
	}
	function reset() {
		clearPath();
		angle = START_ANGLE;
		rho = CLOUD_DEFAULT.rho;
		sd2 = CLOUD_DEFAULT.sd2;
	}
	function setRho(v: number) {
		rho = v;
		clearPath();
	}
	function setSd2(v: number) {
		sd2 = v;
		clearPath();
	}
	function setExample(next: Example) {
		if (next === example) return;
		example = next;
		sweptOnce = false;
		reset();
	}
	function setUnits(next: Units) {
		if (next === units) return;
		units = next;
		clearPath();
	}
	const exampleOptions = $derived([
		{ value: 'body' as const, label: L.exBody },
		{ value: 'units' as const, label: L.exUnits },
		{ value: 'cloud' as const, label: L.exCloud }
	]);
	const unitOptions = $derived([
		{ value: 'm' as const, label: L.uM },
		{ value: 'cm' as const, label: L.uCm },
		{ value: 'mm' as const, label: L.uMm },
		{ value: 'z' as const, label: L.uZ }
	]);

	/** Parameter range t such that mean + t·d stays inside the plot area. */
	function reach(deg: number): [number, number] {
		const d = [Math.cos(rad(deg)), Math.sin(rad(deg))];
		const m = [mean.x, mean.y];
		let lo = -Infinity;
		let hi = Infinity;
		for (let c = 0; c < 2; c++) {
			if (Math.abs(d[c]) < 1e-9) continue;
			const a = (bounds[c][0] - m[c]) / d[c];
			const b = (bounds[c][1] - m[c]) / d[c];
			lo = Math.max(lo, Math.min(a, b));
			hi = Math.min(hi, Math.max(a, b));
		}
		return [lo, hi];
	}

	/** Arrow head of two pixel points as an open "V" path. */
	function head(x1: number, y1: number, x2: number, y2: number) {
		const a = Math.atan2(y2 - y1, x2 - x1);
		const s = 9;
		const f = (da: number) => `${x2 - s * Math.cos(a + da)},${y2 - s * Math.sin(a + da)}`;
		return `M${f(0.45)}L${x2},${y2}L${f(-0.45)}`;
	}

	let boxWidth = $state(0);
	const chartHeight = $derived(Math.round(Math.min(Math.max(boxWidth * 0.95, 300), 500)));

	const modeOptions = $derived([
		{ value: 'manual' as const, label: t(lang, 'fit.manual') },
		{ value: 'model' as const, label: t(lang, 'fit.model') }
	]);
	const legendItems = $derived([
		{ label: L.legData, color: 'var(--series-1)', kind: 'dot' as const },
		{ label: L.legProj, color: projColor, kind: 'dot' as const },
		{ label: L.legYours, color: 'var(--series-3)', dashed: mode === 'model' },
		{ label: L.legPerp, color: 'var(--muted)' },
		...(sweepAngle !== null ? [{ label: L.legSweep, color: 'var(--series-2)' }] : []),
		...(done ? [{ label: L.legPcs, color: 'var(--series-2)' }] : [])
	]);
	const pct = (v: number) => `${fmt(lang, v * 100, 1)} %`;
	const fmtNum = (v: number) => v.toLocaleString(lang);
	const xLabel = $derived(
		example === 'body' ? L.xAxis : example === 'cloud' ? 'x₁' : L.xUnits[units]
	);
	const yLabel = $derived(
		example === 'body' ? L.yAxis : example === 'cloud' ? 'x₂' : L.yUnits[units]
	);
	const unitLabel = (u: Units) => unitOptions.find((o) => o.value === u)?.label ?? u;
	const fmtDeg = (v: number) => `${fmt(lang, v, v % 1 === 0 ? 0 : 1)}°`;

	/** Largest distance of a point from the mean: the strips' shared half-width, the same at every angle. */
	const stripRadius = $derived(
		1.05 * Math.max(...X.map((p) => Math.hypot(p[0] - mean.x, p[1] - mean.y)))
	);
	const fmtVar = (v: number) => fmt(lang, v, dec);
	const strips = $derived.by<Strip[]>(() =>
		[shownAngle, shownAngle + 90].map((deg, k) => {
			const c = Math.cos(rad(deg));
			const s = Math.sin(rad(deg));
			const v = projectedVariance(X, rad(deg));
			const a = fmtDeg(Number((deg % 180).toFixed(1)));
			return {
				title: fill(k === 0 ? L.along : L.perp, { a }),
				value: `${fmtVar(v)}${varUnit} · ${pct(v / totalVar)}`,
				coords: X.map((p) => (p[0] - mean.x) * c + (p[1] - mean.y) * s),
				variance: v,
				color: k === 0 ? shownColor : 'var(--muted)',
				label: fill(L.stripLabel, { a, v: fmtVar(v) })
			};
		})
	);
	const spreadNote = $derived(
		fill(L.spreadNote, {
			a: fmtVar(strips[0].variance),
			b: fmtVar(strips[1].variance),
			t: fmtVar(totalVar)
		})
	);
</script>

<svelte:window onpointerup={() => (pressing = false)} onpointercancel={() => (pressing = false)} />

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
			{example === 'units'
				? L.scenarioUnits
				: example === 'cloud'
					? L.scenarioCloud
					: L.scenarioBody}
		</p>
	</div>
	<div class="top">
		<div class="field">
			<span class="label">{t(lang, 'fit.mode')}</span>
			<SegmentedControl label={t(lang, 'fit.mode')} options={modeOptions} bind:value={mode} />
		</div>
		{#if example === 'units'}
			<div class="field">
				<span class="label">{L.units}</span>
				<SegmentedControl
					label={L.units}
					options={unitOptions}
					bind:value={() => units, setUnits}
				/>
			</div>
		{/if}
	</div>
	{#if example === 'cloud'}
		<div class="controls">
			<Slider
				label={L.rho}
				bind:value={() => rho, setRho}
				min={-0.95}
				max={0.95}
				step={0.05}
				format={(v) => fmt(lang, v, 2)}
			/>
			<Slider
				label={L.sd2}
				bind:value={() => sd2, setSd2}
				min={0.1}
				max={1}
				step={0.05}
				format={(v) => fmt(lang, v, 2)}
			/>
		</div>
	{/if}

	{#if mode === 'manual'}
		<div class="controls" role="presentation" onpointerdown={() => (pressing = true)}>
			<Slider
				label={L.angle}
				bind:value={angle}
				min={0}
				max={179.5}
				step={0.5}
				format={(v) => fmtDeg(v)}
			/>
		</div>
	{:else}
		<div class="buttons">
			<Button variant="primary" onclick={runSweep}>
				{path.length ? L.restart : t(lang, 'fit.run')}
			</Button>
		</div>
		<PlayControls {stepper} />
	{/if}
	<div class="buttons">
		<Button onclick={reset}>{t(lang, 'controls.reset')}</Button>
	</div>

	<div class="main">
		<div class="plot" bind:clientWidth={boxWidth}>
			<Chart
				label={example === 'units' ? L.chartUnits : example === 'cloud' ? L.chartCloud : L.chart}
				height={chartHeight}
			>
				{#snippet children({ innerWidth, innerHeight })}
					{@const k = Math.min(innerWidth, innerHeight) / SPAN}
					{@const w = SPAN * k}
					{@const x = scaleLinear().domain(bounds[0]).range([0, w])}
					{@const y = scaleLinear()
						.domain(bounds[1])
						.range([innerHeight, innerHeight - w])}
					{@const d = [Math.cos(rad(shownAngle)), Math.sin(rad(shownAngle))]}
					{@const [t0, t1] = reach(shownAngle)}
					{@const [u0, u1] = reach(angle)}
					{@const q = [-d[1], d[0]]}
					{@const [p0, p1] = reach(shownAngle + 90)}
					{@const e = focusAxis === 0 ? d : q}
					<AxisY scale={y} innerWidth={w} label={yLabel} grid format={fmtNum} ticks={6} />
					<AxisX scale={x} {innerHeight} label={xLabel} ticks={6} format={fmtNum} />
					<clipPath id="pca-clip-{uid}">
						<rect y={innerHeight - w} width={w} height={w} />
					</clipPath>
					{#if mode === 'model'}
						<line
							class="axisline dashed"
							x1={x(mean.x + u0 * Math.cos(rad(angle)))}
							y1={y(mean.y + u0 * Math.sin(rad(angle)))}
							x2={x(mean.x + u1 * Math.cos(rad(angle)))}
							y2={y(mean.y + u1 * Math.sin(rad(angle)))}
							style:stroke="var(--series-3)"
						/>
					{/if}
					<line
						class="axisline perp"
						class:active={focusAxis === 1}
						x1={x(mean.x + p0 * q[0])}
						y1={y(mean.y + p0 * q[1])}
						x2={x(mean.x + p1 * q[0])}
						y2={y(mean.y + p1 * q[1])}
					/>
					<line
						class="axisline"
						class:faded={focusAxis === 1}
						x1={x(mean.x + t0 * d[0])}
						y1={y(mean.y + t0 * d[1])}
						x2={x(mean.x + t1 * d[0])}
						y2={y(mean.y + t1 * d[1])}
						style:stroke={shownColor}
					/>
					<g clip-path="url(#pca-clip-{uid})" class="drops" class:shown={showDrops}>
						{#each X as p, i (i)}
							{@const s = (p[0] - mean.x) * e[0] + (p[1] - mean.y) * e[1]}
							<line
								class="drop"
								x1={x(p[0])}
								y1={y(p[1])}
								x2={x(mean.x + s * e[0])}
								y2={y(mean.y + s * e[1])}
								style:stroke={projColor}
							/>
						{/each}
					</g>
					{#each X as p, i (i)}
						<circle class="pt" cx={x(p[0])} cy={y(p[1])} r="4.5" />
					{/each}
					<g clip-path="url(#pca-clip-{uid})">
						<!-- Projections onto both axes; the focused axis is drawn last, on top. -->
						{#each focusAxis === 0 ? [1, 0] : [0, 1] as k (k)}
							{@const v = k === 0 ? d : q}
							{#each X as p, i (i)}
								{@const s = (p[0] - mean.x) * v[0] + (p[1] - mean.y) * v[1]}
								<circle
									class="proj"
									cx={x(mean.x + s * v[0])}
									cy={y(mean.y + s * v[1])}
									r="3"
									style:fill={k === 0 ? shownColor : 'var(--muted)'}
								/>
							{/each}
						{/each}
					</g>
					{#if done}
						{#each [0, 1] as c (c)}
							{@const len = 2 * Math.sqrt(pca.explainedVariance[c])}
							{@const ex = x(mean.x + len * pca.components[c][0])}
							{@const ey = y(mean.y + len * pca.components[c][1])}
							<line class="arrow" x1={x(mean.x)} y1={y(mean.y)} x2={ex} y2={ey} />
							<path class="arrow" d={head(x(mean.x), y(mean.y), ex, ey)} />
							<text class="arrowlabel" x={ex + 6} y={ey - 6}>PC{c + 1}</text>
						{/each}
					{/if}
					<circle class="center" cx={x(mean.x)} cy={y(mean.y)} r="3" />
					{#each [{ v: d, a: t0, b: t1 }, { v: q, a: p0, b: p1 }] as h, k (k)}
						<line
							class="hit"
							role="presentation"
							x1={x(mean.x + h.a * h.v[0])}
							y1={y(mean.y + h.a * h.v[1])}
							x2={x(mean.x + h.b * h.v[0])}
							y2={y(mean.y + h.b * h.v[1])}
							onpointerenter={() => (hoverAxis = k as 0 | 1)}
							onpointerleave={() => (hoverAxis = null)}
						/>
					{/each}
					{#if mode === 'manual'}
						<g
							role="presentation"
							onpointerenter={() => (overHandle = true)}
							onpointerleave={() => (overHandle = false)}
							onpointerdown={() => (pressing = true)}
							onfocusin={() => (overHandle = true)}
							onfocusout={() => (overHandle = false)}
						>
							<DraggablePoints
								bind:points={() => handles, setHandles}
								xScale={x}
								yScale={y}
								innerWidth={w}
								{innerHeight}
								stepX={SPAN / 110}
								stepY={SPAN / 110}
								radius={9}
								color="var(--series-3)"
								describe={() => fill(L.handle, { a: fmt(lang, angle, 1) })}
							/>
						</g>
					{/if}
				{/snippet}
			</Chart>
			{#if mode === 'manual'}<p class="hint">{L.hint}</p>{/if}
			<Legend items={legendItems} />
			<Spread
				{strips}
				radius={stripRadius}
				note={spreadNote}
				active={hoverAxis ?? -1}
				onfocus={(k) => (hoverAxis = k)}
			/>
		</div>

		<div class="readout">
			<Scoreboard
				metric={L.metric}
				yoursLabel={sweepAngle !== null ? t(lang, 'fit.current') : undefined}
				yoursColor={sweepAngle !== null ? 'var(--series-2)' : undefined}
				yours={shownShare}
				best={pc1Share}
				bestLabel="PC1"
				higherIsBetter
				format={pct}
			/>
			<dl class="facts tabular">
				<dt>{L.angleShort}</dt>
				<dd>{fmtDeg(shownAngle)}</dd>
				<dt>{L.varAlong}</dt>
				<dd>{fmt(lang, projectedVariance(X, rad(shownAngle)), dec)}{varUnit}</dd>
				<dt>{L.total}</dt>
				<dd>{fmt(lang, totalVar, dec)}{varUnit}</dd>
				<dt>{L.share}</dt>
				<dd>{pct(shownShare)}</dd>
			</dl>
			{#if done}
				<p class="note">
					{fill(L.pc1, { a: fmt(lang, pc1Angle, 1), s: fmt(lang, pc1Share * 100, 1) })}
				</p>
				<p class="note">
					{fill(L.pc2, { s: fmt(lang, pca.explainedVarianceRatio[1] * 100, 1) })}
				</p>
			{/if}
			{#if mode === 'model'}
				<Chart
					label={L.curveChart}
					height={170}
					margin={{ top: 10, right: 12, bottom: 34, left: 48 }}
				>
					{#snippet children({ innerWidth, innerHeight })}
						{@const sx = scaleLinear().domain([0, 180]).range([0, innerWidth])}
						{@const sy = scaleLinear()
							.domain([0, curveMax * 1.08])
							.range([innerHeight, 0])}
						<AxisY scale={sy} {innerWidth} ticks={3} format={(v) => fmt(lang, v, dec - 1)} />
						<AxisX
							scale={sx}
							{innerHeight}
							tickValues={[0, 45, 90, 135, 180]}
							format={(v) => `${v}°`}
							label={L.curveAxis}
						/>
						<Line points={curve} xScale={sx} yScale={sy} color="var(--series-1)" />
						<line
							class="marker"
							x1={sx(angle)}
							x2={sx(angle)}
							y1={0}
							y2={innerHeight}
							style:stroke="var(--series-3)"
						/>
						<circle
							cx={sx(angle)}
							cy={sy(projectedVariance(X, rad(angle)))}
							r="5"
							class="mark"
							style:fill="var(--series-3)"
						/>
						{#if sweepAngle !== null}
							<circle
								cx={sx(sweepAngle)}
								cy={sy(projectedVariance(X, rad(sweepAngle)))}
								r="5.5"
								class="mark"
								style:fill="var(--series-2)"
							/>
						{/if}
						{#if done}
							<circle
								cx={sx(pc1Angle)}
								cy={sy(curveMax)}
								r="9"
								class="ring"
								style:stroke="var(--series-2)"
							/>
							<circle
								cx={sx((pc1Angle + 90) % 180)}
								cy={sy(pca.explainedVariance[1])}
								r="9"
								class="ring"
								style:stroke="var(--series-2)"
							/>
						{/if}
					{/snippet}
				</Chart>
				<p class="note">{L.curveLabel}</p>
				{#if done}<p class="note">{L.curveNote}</p>{/if}
			{/if}
			{#if mode === 'model' && example === 'units' && sweptOnce}
				<table class="units tabular">
					<caption>{L.tableTitle}</caption>
					<thead>
						<tr>
							<th scope="col" rowspan="2">{L.tableUnits}</th>
							<th scope="col" rowspan="2">PC1</th>
							<th scope="colgroup" colspan="2">{L.tableKept}</th>
						</tr>
						<tr>
							<th scope="col">{L.tableHeight}</th>
							<th scope="col">{L.tableWeight}</th>
						</tr>
					</thead>
					<tbody>
						{#each UNITS as u (u)}
							{@const a = unitData[u]}
							<tr class:current={u === units}>
								<th scope="row">{unitLabel(u)}</th>
								<td>{fmtDeg(Number(a.pc1Angle.toFixed(1)))}</td>
								<td>{fmt(lang, a.kept[0] * 100, 0)} %</td>
								<td>{fmt(lang, a.kept[1] * 100, 0)} %</td>
							</tr>
						{/each}
					</tbody>
				</table>
				<p class="note">{L.tableNote}</p>
			{/if}
		</div>
	</div>
</div>

{#if example === 'units'}
	<PythonPanel code={pythonUnits({ people: HW, units, angle })} />
{:else if example === 'cloud'}
	<PythonPanel code={pythonCloud({ points: cloud, rho, sd2, angle })} />
{:else}
	<PythonPanel code={python({ people: X, angle })} />
{/if}

<style>
	.sim {
		margin: 1.5rem 0;
		display: grid;
		gap: 1rem;
	}
	.top {
		display: flex;
		flex-wrap: wrap;
		gap: 0.75rem 1.5rem;
		align-items: end;
	}
	.scenario {
		flex: 1 1 240px;
	}
	.units {
		border-collapse: collapse;
		font-size: 0.85rem;
		width: 100%;
	}
	.units caption {
		text-align: left;
		font-weight: 700;
		padding-bottom: 0.25rem;
	}
	.units th,
	.units td {
		padding: 0.15rem 0.4rem;
		text-align: right;
		border-bottom: 1px solid var(--border);
	}
	.units thead th {
		color: var(--ink-2);
		font-weight: 600;
	}
	.units tbody th {
		text-align: left;
		font-weight: 600;
	}
	.units tr.current {
		background: var(--surface);
	}
	.units tr.current th,
	.units tr.current td {
		font-weight: 700;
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
	.pt {
		fill: var(--series-1);
		stroke: var(--surface);
		stroke-width: 1;
	}
	.proj {
		stroke: var(--surface);
		stroke-width: 1;
	}
	.drops {
		opacity: 0;
		transition: opacity 0.15s;
	}
	.drops.shown {
		opacity: 1;
	}
	.drop {
		stroke-width: 1;
		stroke-dasharray: 3 2;
		opacity: 0.6;
	}
	.axisline {
		stroke-width: 2.5;
		stroke-linecap: round;
	}
	.axisline.perp {
		stroke: var(--muted);
		stroke-width: 1.75;
	}
	.axisline.perp.active {
		stroke-width: 2.5;
	}
	.axisline.faded {
		opacity: 0.45;
	}
	.hit {
		stroke: transparent;
		stroke-width: 16;
		stroke-linecap: round;
		pointer-events: stroke;
		cursor: crosshair;
	}
	.axisline.dashed {
		stroke-dasharray: 6 5;
		opacity: 0.8;
	}
	.center {
		fill: var(--ink);
		stroke: var(--surface);
	}
	.arrow {
		stroke: var(--series-2);
		stroke-width: 3;
		fill: none;
		stroke-linecap: round;
		stroke-linejoin: round;
	}
	.arrowlabel {
		fill: var(--series-2-ink);
		font-weight: 700;
		font-size: 0.85rem;
	}
	.marker {
		stroke-width: 1;
		stroke-dasharray: 3 3;
	}
	.mark {
		stroke: var(--surface);
		stroke-width: 1.5;
	}
	.ring {
		fill: none;
		stroke-width: 2;
	}
	.readout {
		background: var(--surface-2);
		border-radius: 8px;
		padding: 0.8rem 1rem;
		display: grid;
		gap: 0.5rem;
	}
	.facts {
		display: grid;
		grid-template-columns: 1fr auto;
		gap: 0.2rem 0.75rem;
		margin: 0;
		font-size: 0.9rem;
	}
	.facts dt {
		color: var(--ink-2);
	}
	.facts dd {
		margin: 0;
		font-weight: 700;
		text-align: right;
	}
	.note {
		font-size: 0.85rem;
		color: var(--ink-2);
		margin: 0;
	}
	@media (max-width: 720px) {
		.main {
			grid-template-columns: minmax(0, 1fr);
		}
	}
</style>

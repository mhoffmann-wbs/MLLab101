<script lang="ts">
	import { scaleLinear } from 'd3';
	import { currentLang, fmt, t } from '#lib/i18n/index.ts';
	import {
		cross,
		direction,
		fitPca,
		perpendicular,
		varianceAlong,
		type PcaModel
	} from '#lib/ml/pca.ts';
	import { ellipsoid3d, ELLIPSOID_SDS, FLAT_SDS } from '#lib/data/clusters.ts';
	import Chart from '#lib/viz/Chart.svelte';
	import Scatter3D from '#lib/viz/Scatter3D.svelte';
	import Legend from '#lib/viz/Legend.svelte';
	import Spread, { type Strip } from './Spread.svelte';
	import { viewAlong, type Projected, type View3D } from '#lib/viz/project3d.ts';
	import Slider from '#lib/ui/Slider.svelte';
	import Button from '#lib/ui/Button.svelte';
	import SegmentedControl from '#lib/ui/SegmentedControl.svelte';
	import Scoreboard from '#lib/ui/Scoreboard.svelte';
	import PlayControls from '#lib/ui/PlayControls.svelte';
	import { Stepper } from '#lib/ui/stepper.svelte.ts';
	import PythonPanel from '#lib/python/PythonPanel.svelte';
	import { python3d } from './python.ts';

	type Shape = 'ellipsoid' | 'flat';
	type Vec = number[];

	const START = { turn: 0, tilt: 0, angle: 0 };
	const START_VIEW: View3D = { yaw: 0.5, pitch: 0.35, up: 2 };

	const text = {
		en: {
			shape: 'Cloud',
			ellipsoid: 'Ellipsoid',
			flat: 'Almost flat',
			scenarioEllipsoid:
				'60 points in three features of the same unit, spread like a squashed rugby ball with three axes of different length, and turned so that none of its axes lines up with x₁, x₂ or x₃.',
			scenarioFlat:
				'The same 60 points, but squeezed along their shortest axis to almost nothing: a thin, tilted disc.',
			step1: 'Step 1: aim your first axis',
			step2: 'Step 2: turn your second axis, at right angles to the first',
			turn: 'Turn',
			tilt: 'Tilt',
			angle: 'Angle of axis 2',
			hint: 'Drag the 3-D view, or focus it and use the arrow keys, to look at the cloud from another side. Your axes do not move when the view turns.',
			faceOn: 'Look at the plane face-on',
			edgeOn: 'Look along the plane',
			resetView: 'Reset view',
			reset: 'Reset axes',
			fit: 'Find the axes',
			view3d: 'The cloud in 3-D',
			flatYours: 'Flattened onto your plane',
			flatPca: "Flattened onto PCA's plane",
			chart3d:
				'Turnable 3-D scatter plot of 60 points with your two axes as arrows through the mean, your plane as a translucent patch and, in Algorithm mode, the principal components.',
			turnLabel: 'Turn the 3-D view',
			turned: 'turned {y}°, tilted {p}°',
			chartFlat:
				'Scatter plot of the 60 points flattened onto {which}: the coordinates along its two axes, drawn to scale.',
			yourPlane: 'your plane',
			pcaPlane: "PCA's plane",
			axis1: 'axis 1',
			axis2: 'axis 2',
			legData: 'points',
			legYours: 'your axes and plane',
			legPca: 'principal components',
			legDrop: 'distance to the plane (lost)',
			metric: 'Variance kept by the plane',
			along: 'Along {a}',
			yourAxis: 'your axis {k}',
			lost: 'Lost: at right angles to your plane',
			lostPca: 'Lost: along PC3',
			stripLabel:
				'Strip plot of the 60 coordinates along {a}, centred on the mean, with a band of one standard deviation on either side; variance {v}.',
			spreadNote:
				'Each band covers one standard deviation either side of the mean. However you aim, the three variances add up to the total: {a} + {b} + {c} = {t}. Hover over a strip to see its axis in the 3-D view.',
			bars: 'Explained variance of each component',
			pcNote:
				'PC1 is the longest axis. PC2 is the longest axis at right angles to PC1, and PC3 is what is left: the one direction at right angles to both.',
			pythonLabel: 'Python code: PCA in 3-D'
		},
		de: {
			shape: 'Wolke',
			ellipsoid: 'Ellipsoid',
			flat: 'Fast flach',
			scenarioEllipsoid:
				'60 Punkte in drei Merkmalen derselben Einheit, verteilt wie ein plattgedrückter Rugbyball mit drei unterschiedlich langen Achsen und so gedreht, dass keine seiner Achsen auf x₁, x₂ oder x₃ liegt.',
			scenarioFlat:
				'Dieselben 60 Punkte, aber entlang ihrer kürzesten Achse fast auf null gestaucht: eine dünne, schräge Scheibe.',
			step1: 'Schritt 1: Richte deine erste Achse aus',
			step2: 'Schritt 2: Dreh deine zweite Achse, im rechten Winkel zur ersten',
			turn: 'Drehen',
			tilt: 'Neigen',
			angle: 'Winkel von Achse 2',
			hint: 'Zieh die 3-D-Ansicht oder fokussiere sie und nutze die Pfeiltasten, um die Wolke von einer anderen Seite zu sehen. Deine Achsen bewegen sich dabei nicht.',
			faceOn: 'Von vorn auf die Ebene schauen',
			edgeOn: 'Entlang der Ebene schauen',
			resetView: 'Ansicht zurücksetzen',
			reset: 'Achsen zurücksetzen',
			fit: 'Achsen finden',
			view3d: 'Die Wolke in 3-D',
			flatYours: 'Auf deine Ebene abgeflacht',
			flatPca: 'Auf die Ebene der PCA abgeflacht',
			chart3d:
				'Drehbares 3-D-Streudiagramm von 60 Punkten mit deinen beiden Achsen als Pfeile durch den Mittelpunkt, deiner Ebene als durchscheinende Fläche und im Modus Algorithmus den Hauptkomponenten.',
			turnLabel: 'Die 3-D-Ansicht drehen',
			turned: 'gedreht {y}°, geneigt {p}°',
			chartFlat:
				'Streudiagramm der 60 Punkte, abgeflacht auf {which}: die Koordinaten entlang ihrer beiden Achsen, maßstabsgetreu.',
			yourPlane: 'deine Ebene',
			pcaPlane: 'die Ebene der PCA',
			axis1: 'Achse 1',
			axis2: 'Achse 2',
			legData: 'Punkte',
			legYours: 'deine Achsen und Ebene',
			legPca: 'Hauptkomponenten',
			legDrop: 'Abstand zur Ebene (verloren)',
			metric: 'Von der Ebene erhaltene Varianz',
			along: 'Entlang {a}',
			yourAxis: 'deiner Achse {k}',
			lost: 'Verloren: im rechten Winkel zu deiner Ebene',
			lostPca: 'Verloren: entlang PC3',
			stripLabel:
				'Streifendiagramm der 60 Koordinaten entlang {a}, um den Mittelwert zentriert, mit einem Band von einer Standardabweichung auf jeder Seite; Varianz {v}.',
			spreadNote:
				'Jedes Band reicht eine Standardabweichung zu beiden Seiten des Mittelwerts. Egal wohin du zielst, die drei Varianzen ergeben zusammen die Gesamtvarianz: {a} + {b} + {c} = {t}. Fahr mit der Maus über einen Streifen, um seine Achse in der 3-D-Ansicht zu sehen.',
			bars: 'Erklärte Varianz jeder Komponente',
			pcNote:
				'PC1 ist die längste Achse. PC2 ist die längste Achse im rechten Winkel zu PC1, und PC3 ist, was übrig bleibt: die eine Richtung im rechten Winkel zu beiden.',
			pythonLabel: 'Python-Code: PCA in 3-D'
		}
	};
	const lang = $derived(currentLang());
	const L = $derived(text[lang]);
	const fill = (s: string, vars: Record<string, string | number>) =>
		s.replace(/\{(\w+)\}/g, (_, k) => String(vars[k]));
	const rad = (deg: number) => (deg * Math.PI) / 180;
	const pct = (v: number) => `${fmt(lang, v * 100, 1)} %`;
	const num = (v: number) => fmt(lang, v, 2);
	const deg = (v: number) => `${fmt(lang, v, 0)}°`;

	function analyse(X: number[][]) {
		const pca = fitPca(X);
		const total = pca.explainedVariance.reduce((a, b) => a + b, 0);
		return { X, pca, total };
	}
	const DATA = {
		ellipsoid: analyse(ellipsoid3d(ELLIPSOID_SDS)),
		flat: analyse(ellipsoid3d(FLAT_SDS))
	};
	/** One frame for both clouds, so that switching does not rescale the view. */
	const R = Math.max(
		...[...DATA.ellipsoid.X, ...DATA.flat.X].map((p) => Math.hypot(p[0], p[1], p[2]))
	);
	const FRAME = { centre: [0, 0, 0], radius: R };

	let shape = $state<Shape>('ellipsoid');
	let mode = $state<'manual' | 'model'>('manual');
	let turn = $state(START.turn);
	let tilt = $state(START.tilt);
	let angle = $state(START.angle);
	let view = $state<View3D>({ ...START_VIEW });

	const D = $derived(DATA[shape]);
	const X = $derived(D.X);
	const pca = $derived<PcaModel>(D.pca);
	const mean = $derived(pca.mean);

	const w1 = $derived(direction(rad(turn), rad(tilt)));
	const w2 = $derived(perpendicular(rad(turn), rad(tilt), rad(angle)));
	const v1 = $derived(varianceAlong(X, w1));
	const v2 = $derived(varianceAlong(X, w2));
	const yourShare = $derived((v1 + v2) / D.total);
	const pcaShare = $derived(pca.explainedVarianceRatio[0] + pca.explainedVarianceRatio[1]);

	/** Algorithm playback: 0 = nothing yet, 1 = PC1, 2 = PC1 and PC2 with their plane, 3 = PC3 too. */
	const stepper = new Stepper({ interval: 900 });
	$effect(() => () => stepper.pause());
	let fitted = $state(false);
	const shownPcs = $derived(mode === 'model' && fitted ? stepper.index : 0);
	/** The plane drawn, flattened onto and measured: PCA's once it is found, otherwise yours. */
	const pcaPlane = $derived(shownPcs >= 2);
	const plane = $derived<[Vec, Vec]>(pcaPlane ? [pca.components[0], pca.components[1]] : [w1, w2]);
	const planeColor = $derived(pcaPlane ? 'var(--series-2)' : 'var(--series-3)');

	function fit() {
		fitted = true;
		stepper.load(4);
	}
	function clearFit() {
		stepper.pause();
		fitted = false;
		stepper.load(0, { play: false });
	}
	function setShape(next: Shape) {
		if (next === shape) return;
		shape = next;
		clearFit();
	}
	function setMode(next: 'manual' | 'model') {
		mode = next;
		if (next === 'manual') clearFit();
	}
	function resetAxes() {
		turn = START.turn;
		tilt = START.tilt;
		angle = START.angle;
		clearFit();
	}

	const centred = (p: readonly number[]) => p.map((v, j) => v - mean[j]);
	const dot = (a: readonly number[], b: readonly number[]) =>
		a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
	const at = (...terms: [number, Vec][]) =>
		[0, 1, 2].map((j) => mean[j] + terms.reduce((s, [k, v]) => s + k * v[j], 0));

	/** The plane as a patch two standard deviations wide along each of its axes. */
	const patch = $derived.by(() => {
		const [a, b] = plane;
		const sa = 2 * Math.sqrt(varianceAlong(X, a));
		const sb = 2 * Math.sqrt(varianceAlong(X, b));
		return [
			at([sa, a], [sb, b]),
			at([-sa, a], [sb, b]),
			at([-sa, a], [-sb, b]),
			at([sa, a], [-sb, b])
		];
	});
	/** Each point and its foot on the plane: the short lines show what flattening loses. */
	const drops = $derived(
		X.map((p) => {
			const c = centred(p);
			return [p, at([dot(c, plane[0]), plane[0]], [dot(c, plane[1]), plane[1]])];
		})
	);
	const flat = $derived(
		X.map((p) => {
			const c = centred(p);
			return [dot(c, plane[0]), dot(c, plane[1])];
		})
	);

	/** The three axes the strips measure: yours and the normal of your plane, or PC1–PC3 once PCA's plane is shown. */
	const axes3 = $derived<Vec[]>(pcaPlane ? pca.components : [w1, w2, cross(w1, w2)]);
	/** Strip under the pointer (0–2), whose axis is drawn highlighted in the 3-D view. */
	let hoverStrip = $state<number | null>(null);
	const stripColor = (k: number) =>
		k === 2 ? 'var(--muted)' : pcaPlane ? 'var(--series-2)' : 'var(--series-3)';
	const axisName = (k: number) => (pcaPlane ? `PC${k + 1}` : fill(L.yourAxis, { k: k + 1 }));
	const stripRadius = $derived(1.05 * Math.max(...X.map((p) => Math.hypot(...centred(p)))));
	const strips = $derived.by<Strip[]>(() =>
		axes3.map((v, k) => {
			const variance = varianceAlong(X, v);
			const title = k === 2 ? (pcaPlane ? L.lostPca : L.lost) : fill(L.along, { a: axisName(k) });
			return {
				title,
				value: `${num(variance)} · ${pct(variance / D.total)}`,
				coords: X.map((p) => dot(centred(p), v)),
				variance,
				color: stripColor(k),
				label: fill(L.stripLabel, {
					a: k === 2 && !pcaPlane ? L.lost : axisName(k),
					v: num(variance)
				})
			};
		})
	);
	const spreadNote = $derived(
		fill(L.spreadNote, {
			a: num(strips[0].variance),
			b: num(strips[1].variance),
			c: num(strips[2].variance),
			t: num(D.total)
		})
	);

	interface Arrow {
		v: Vec;
		len: number;
		label: string;
		color: string;
		dashed?: boolean;
		faded?: boolean;
		hot?: boolean;
	}
	const arrows = $derived.by<Arrow[]>(() => {
		const out: Arrow[] = [
			{
				v: w1,
				len: 2 * Math.sqrt(v1),
				label: '1',
				color: 'var(--series-3)',
				faded: shownPcs > 0
			},
			{
				v: w2,
				len: 2 * Math.sqrt(v2),
				label: '2',
				color: 'var(--series-3)',
				dashed: true,
				faded: shownPcs > 0
			}
		];
		for (let c = 0; c < shownPcs; c++)
			out.push({
				v: pca.components[c],
				len: 2 * Math.sqrt(Math.max(pca.explainedVariance[c], 0)),
				label: `PC${c + 1}`,
				color: 'var(--series-2)'
			});
		if (hoverStrip !== null) {
			for (const a of out) a.faded = true;
			const k = hoverStrip;
			out.push({
				v: axes3[k],
				len: 2 * Math.sqrt(strips[k].variance),
				label: pcaPlane ? `PC${k + 1}` : k === 2 ? '⊥' : String(k + 1),
				color: stripColor(k),
				dashed: !pcaPlane && k === 1,
				hot: true
			});
		}
		return out;
	});

	function head(a: Projected, b: Projected) {
		const ang = Math.atan2(b.y - a.y, b.x - a.x);
		const s = Math.min(9, Math.hypot(b.x - a.x, b.y - a.y) * 0.6);
		const f = (da: number) => `${b.x - s * Math.cos(ang + da)},${b.y - s * Math.sin(ang + da)}`;
		return `M${f(0.45)}L${b.x},${b.y}L${f(-0.45)}`;
	}

	const modeOptions = $derived([
		{ value: 'manual' as const, label: t(lang, 'fit.manual') },
		{ value: 'model' as const, label: t(lang, 'fit.model') }
	]);
	const shapeOptions = $derived([
		{ value: 'ellipsoid' as const, label: L.ellipsoid },
		{ value: 'flat' as const, label: L.flat }
	]);
	const legendItems = $derived([
		{ label: L.legData, color: 'var(--series-1)', kind: 'dot' as const },
		{ label: L.legYours, color: 'var(--series-3)' },
		...(shownPcs > 0 ? [{ label: L.legPca, color: 'var(--series-2)' }] : []),
		{ label: L.legDrop, color: 'var(--muted)', dashed: true }
	]);

	let boxWidth = $state(0);
	const plotHeight = $derived(Math.round(Math.min(Math.max(boxWidth, 260), 420)));

	const sds = $derived(shape === 'flat' ? FLAT_SDS : ELLIPSOID_SDS);
</script>

<div class="panel sim">
	<div class="top">
		<div class="field">
			<span class="label">{L.shape}</span>
			<SegmentedControl label={L.shape} options={shapeOptions} bind:value={() => shape, setShape} />
		</div>
		<p class="note scenario">{shape === 'flat' ? L.scenarioFlat : L.scenarioEllipsoid}</p>
	</div>
	<div class="top">
		<div class="field">
			<span class="label">{t(lang, 'fit.mode')}</span>
			<SegmentedControl
				label={t(lang, 'fit.mode')}
				options={modeOptions}
				bind:value={() => mode, setMode}
			/>
		</div>
		{#if mode === 'model'}
			<div class="buttons">
				<Button variant="primary" onclick={fit}>{L.fit}</Button>
			</div>
			<PlayControls {stepper} />
		{/if}
	</div>

	{#if mode === 'manual'}
		<div class="steps">
			<fieldset>
				<legend>{L.step1}</legend>
				<Slider label={L.turn} bind:value={turn} min={0} max={359} step={1} format={deg} />
				<Slider label={L.tilt} bind:value={tilt} min={-90} max={90} step={1} format={deg} />
			</fieldset>
			<fieldset>
				<legend>{L.step2}</legend>
				<Slider label={L.angle} bind:value={angle} min={0} max={179} step={1} format={deg} />
				<div class="buttons">
					<Button onclick={resetAxes}>{L.reset}</Button>
				</div>
			</fieldset>
		</div>
	{/if}

	<div class="maps">
		<figure bind:clientWidth={boxWidth}>
			<figcaption>{L.view3d}</figcaption>
			<Chart
				label={L.chart3d}
				height={plotHeight}
				margin={{ top: 8, right: 8, bottom: 8, left: 8 }}
			>
				{#snippet children({ innerWidth, innerHeight })}
					<Scatter3D
						points={X}
						{innerWidth}
						{innerHeight}
						bind:view
						frame={FRAME}
						axisLabels={['x₁', 'x₂', 'x₃']}
						label={L.turnLabel}
						describe={(y, p) => fill(L.turned, { y, p })}
					>
						{#snippet children(project)}
							{@const corners = patch.map(project)}
							<polygon
								class="plane"
								points={corners.map((c) => `${c.x},${c.y}`).join(' ')}
								style:fill={planeColor}
								style:stroke={planeColor}
							/>
							{#each drops as [p, q], i (i)}
								{@const a = project(p)}
								{@const b = project(q)}
								<line class="drop" x1={a.x} y1={a.y} x2={b.x} y2={b.y} />
							{/each}
							{#each arrows as ar, i (i)}
								{@const o = project(at([-ar.len, ar.v]))}
								{@const e = project(at([ar.len, ar.v]))}
								{@const lab = project(at([ar.len * 1.15, ar.v]))}
								<g class="arrow" class:faded={ar.faded} class:hot={ar.hot} style:--c={ar.color}>
									<line
										x1={o.x}
										y1={o.y}
										x2={e.x}
										y2={e.y}
										stroke-dasharray={ar.dashed ? '6 4' : undefined}
									/>
									<path d={head(o, e)} />
									{#if Math.hypot(e.x - o.x, e.y - o.y) > 24}
										<text x={lab.x} y={lab.y} text-anchor="middle" dominant-baseline="middle"
											>{ar.label}</text
										>
									{/if}
								</g>
							{/each}
						{/snippet}
					</Scatter3D>
				{/snippet}
			</Chart>
			<div class="buttons view">
				<Button onclick={() => (view = viewAlong(cross(plane[0], plane[1])))}>{L.faceOn}</Button>
				<Button onclick={() => (view = viewAlong(plane[1]))}>{L.edgeOn}</Button>
				<Button onclick={() => (view = { ...START_VIEW })}>{L.resetView}</Button>
			</div>
		</figure>
		<figure>
			<figcaption>{pcaPlane ? L.flatPca : L.flatYours}</figcaption>
			<Chart
				label={fill(L.chartFlat, { which: pcaPlane ? L.pcaPlane : L.yourPlane })}
				height={plotHeight}
				margin={{ top: 8, right: 8, bottom: 8, left: 8 }}
			>
				{#snippet children({ innerWidth, innerHeight })}
					{@const side = Math.min(innerWidth, innerHeight)}
					{@const x = scaleLinear()
						.domain([-R, R])
						.range([(innerWidth - side) / 2, (innerWidth + side) / 2])}
					{@const y = scaleLinear()
						.domain([-R, R])
						.range([(innerHeight + side) / 2, (innerHeight - side) / 2])}
					<rect
						class="frame"
						x={(innerWidth - side) / 2}
						y={(innerHeight - side) / 2}
						width={side}
						height={side}
					/>
					<line
						class="flataxis"
						x1={x(-R)}
						x2={x(R)}
						y1={y(0)}
						y2={y(0)}
						style:stroke={planeColor}
					/>
					<line
						class="flataxis"
						x1={x(0)}
						x2={x(0)}
						y1={y(-R)}
						y2={y(R)}
						style:stroke={planeColor}
						stroke-dasharray={pcaPlane ? undefined : '6 4'}
					/>
					<text class="flatlabel" x={x(R) - 4} y={y(0) - 6} text-anchor="end"
						>{pcaPlane ? 'PC1' : L.axis1}</text
					>
					<text class="flatlabel" x={x(0) + 6} y={y(R) + 14}>{pcaPlane ? 'PC2' : L.axis2}</text>
					{#each flat as [a, b], i (i)}
						<circle class="pt" cx={x(a)} cy={y(b)} r="4" />
					{/each}
				{/snippet}
			</Chart>
		</figure>
	</div>
	<p class="hint">{L.hint}</p>
	<Legend items={legendItems} />
	<Spread
		{strips}
		radius={stripRadius}
		note={spreadNote}
		active={hoverStrip ?? -1}
		onfocus={(k) => (hoverStrip = k)}
	/>

	<div class="readout">
		<Scoreboard
			metric={L.metric}
			yours={yourShare}
			best={fitted && mode === 'model' && shownPcs >= 2 ? pcaShare : null}
			bestLabel="PCA"
			higherIsBetter
			format={pct}
		/>
		{#if shownPcs > 0}
			<div class="bars">
				<p class="note">{L.bars}</p>
				{#each pca.explainedVarianceRatio as r, c (c)}
					<div class="barrow tabular" class:hidden={c >= shownPcs}>
						<span>PC{c + 1}</span>
						<div class="bar"><div class="fillbar" style:width="{r * 100}%"></div></div>
						<strong>{pct(r)}</strong>
					</div>
				{/each}
				{#if shownPcs >= 3}<p class="note">{L.pcNote}</p>{/if}
			</div>
		{/if}
	</div>
</div>

<PythonPanel code={python3d({ points: X, sds, turn, tilt, angle })} label={L.pythonLabel} />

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
	.buttons.view {
		margin-top: 0.4rem;
	}
	.steps {
		display: grid;
		grid-template-columns: repeat(auto-fit, minmax(240px, 1fr));
		gap: 0.75rem 1.5rem;
	}
	fieldset {
		border: 1px solid var(--border);
		border-radius: 8px;
		padding: 0.5rem 0.8rem 0.7rem;
		margin: 0;
		display: grid;
		gap: 0.5rem;
		align-content: start;
	}
	legend {
		font-size: 0.9rem;
		color: var(--ink-2);
		padding: 0 0.3rem;
	}
	.maps {
		display: grid;
		grid-template-columns: minmax(0, 1fr) minmax(0, 1fr);
		gap: 1rem 1.5rem;
	}
	figure {
		margin: 0;
		min-width: 0;
	}
	figcaption {
		font-size: 0.9rem;
		color: var(--ink-2);
		margin-bottom: 0.25rem;
	}
	.plane {
		fill-opacity: 0.14;
		stroke-opacity: 0.6;
		stroke-width: 1;
		pointer-events: none;
	}
	.drop {
		stroke: var(--muted);
		stroke-width: 1;
		stroke-dasharray: 2 2;
		pointer-events: none;
	}
	.arrow {
		pointer-events: none;
	}
	.arrow line,
	.arrow path {
		stroke: var(--c);
		stroke-width: 2.5;
		fill: none;
		stroke-linecap: round;
		stroke-linejoin: round;
	}
	.arrow text {
		fill: var(--ink);
		font-size: 0.8rem;
		font-weight: 700;
		paint-order: stroke;
		stroke: var(--surface);
		stroke-width: 3px;
	}
	.arrow.faded {
		opacity: 0.4;
	}
	.arrow.hot line,
	.arrow.hot path {
		stroke-width: 4;
	}
	.frame {
		fill: none;
		stroke: var(--border);
	}
	.flataxis {
		stroke-width: 1.5;
		opacity: 0.7;
	}
	.flatlabel {
		font-size: 0.75rem;
		fill: var(--ink-2);
	}
	.pt {
		fill: var(--series-1);
		stroke: var(--surface);
		stroke-width: 0.75;
	}
	.hint {
		margin: 0;
		font-size: 0.85rem;
		color: var(--ink-2);
	}
	.readout {
		background: var(--surface-2);
		border-radius: 8px;
		padding: 0.8rem 1rem;
		display: grid;
		grid-template-columns: repeat(auto-fit, minmax(240px, 1fr));
		gap: 0.75rem 1.5rem;
		align-items: start;
	}
	.bars {
		display: grid;
		gap: 0.3rem;
	}
	.barrow {
		display: grid;
		grid-template-columns: 2.5rem 1fr 4rem;
		gap: 0.5rem;
		align-items: center;
		font-size: 0.85rem;
	}
	.barrow strong {
		text-align: right;
	}
	.barrow.hidden {
		visibility: hidden;
	}
	.bar {
		height: 8px;
		border-radius: 4px;
		background: var(--grid);
		overflow: hidden;
	}
	.fillbar {
		height: 100%;
		background: var(--series-2);
	}
	.note {
		font-size: 0.85rem;
		color: var(--ink-2);
		margin: 0;
	}
	@media (max-width: 720px) {
		.maps {
			grid-template-columns: minmax(0, 1fr);
		}
	}
</style>

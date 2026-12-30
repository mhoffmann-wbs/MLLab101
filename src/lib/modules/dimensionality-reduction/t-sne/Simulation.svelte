<script lang="ts">
	import { onMount, untrack } from 'svelte';
	import { scaleLinear } from 'd3';
	import { currentLang, fmt, t } from '#lib/i18n/index.ts';
	import { loadDigits, DIGIT_SIDE, type Digit } from '#lib/data/digits.ts';
	import {
		affinities,
		bestMapScale,
		flatMap,
		forces,
		klDivergence,
		mapNeighbourProbabilities,
		randomStart,
		tsnePath,
		type Affinities
	} from '#lib/ml/tsne.ts';
	import { createRng } from '#lib/ml/rng.ts';
	import Chart from '#lib/viz/Chart.svelte';
	import AxisX from '#lib/viz/AxisX.svelte';
	import AxisY from '#lib/viz/AxisY.svelte';
	import Line from '#lib/viz/Line.svelte';
	import RuleX from '#lib/viz/RuleX.svelte';
	import Legend from '#lib/viz/Legend.svelte';
	import DraggablePoints, { type Point } from '#lib/viz/DraggablePoints.svelte';
	import Slider from '#lib/ui/Slider.svelte';
	import Button from '#lib/ui/Button.svelte';
	import SegmentedControl from '#lib/ui/SegmentedControl.svelte';
	import Scoreboard from '#lib/ui/Scoreboard.svelte';
	import PlayControls from '#lib/ui/PlayControls.svelte';
	import { Stepper } from '#lib/ui/stepper.svelte.ts';
	import PythonPanel from '#lib/python/PythonPanel.svelte';
	import { python } from './python.ts';
	import ColourWheel from './ColourWheel.svelte';
	import {
		handDigits,
		nearestSizeIndex,
		round2,
		SIZES,
		startLayout,
		hueName,
		swatchColours,
		type Example,
		type HueName
	} from './setup.ts';

	const TOP = 5;
	/** Iteration limits on offer; 1000 is scikit-learn's default `max_iter`. */
	const MAX_ITERS = [1000, 2000, 5000];
	const RUNS = 5;
	const THUMB = 24;
	const CLASS_COLOR: Record<number, string> = {
		0: 'var(--series-1)',
		1: 'var(--series-4)',
		7: 'var(--series-7)'
	};

	const text = {
		en: {
			exColours: 'Colours',
			exDigits: 'Digits',
			scenarioColours:
				'24 colour swatches. Each is a point in 3-D: how much red, green and blue it has (0–255).',
			scenarioDigits:
				'24 handwritten digits of 14×14 pixels. Each is a point in 196-D: one dimension per pixel.',
			hue: {
				red: 'red',
				orange: 'orange',
				yellow: 'yellow',
				lime: 'yellow-green',
				green: 'green',
				turquoise: 'turquoise',
				blue: 'blue',
				violet: 'violet',
				purple: 'purple',
				pink: 'pink'
			} as Record<HueName, string>,
			grouping: 'Grouping (0 = even colour circle, 1 = four groups)',
			wheel:
				'Colour wheel of the 24 swatches: the angle is the hue, darker swatches sit nearer the centre.',
			wheelCaption:
				'The 24 colours on the colour wheel. The angle is the hue (red at the top), the distance from the centre the lightness: darker inside, lighter outside. The rim shows every hue. Move the Grouping slider to see the colours spread around the wheel or gather into groups, or drag a swatch on the wheel to change its colour.',
			ownColours:
				'These are your own colours now: the Grouping slider or Reset brings back the generated ones.',
			swatchName: 'Swatch {n} of 24, {f}, RGB {r}, {g}, {b}',
			wheelSwatch:
				'{name}. Drag around the wheel to change the hue, in or out to change the lightness.',
			swatch: 'Swatch {n} of 24, {f}, RGB {r}, {g}, {b}, at {x}, {y}',
			selectedSwatch: 'Selected: swatch {n}, {f}, RGB {r}, {g}, {b}',
			chartColours: 'Map of 24 colour swatches, each drawn as a small square at its position.',
			hintColours: 'Drag the swatches. Click one to see its neighbours.',
			hintModelColours: 'Click a swatch to see its neighbours.',
			legPullColours: 'neighbours in RGB of the selected swatch (thicker = closer)',
			inRgb: 'Closest in RGB (p)',
			pythonLabelColours: 'Python code: your map and t-SNE on 24 colours',
			loading: 'Loading the digits …',
			perplexity: 'Perplexity (about how many neighbours count)',
			size: 'Map size (half-width)',
			bestSize: 'Best size for your layout',
			forces: 'Forces',
			on: 'show',
			off: 'hide',
			hint: 'Drag the digits. Click one to see its neighbours.',
			hintModel: 'Click a digit to see its neighbours.',
			chart:
				'Map of 24 handwritten digits (zeros, ones and sevens), each drawn as a small image at its position.',
			digit: 'Digit {d} (image {n} of 24) at {x}, {y}',
			legPull: 'neighbours in pixels of the selected digit (thicker = closer)',
			legForce: 'where t-SNE would push each digit',
			selected: 'Selected: image {n}, a {d}',
			inPixels: 'Closest in pixels (p)',
			onMap: 'Closest on the map (q)',
			shared: '{k} of {n} neighbours shared',
			sharedNote: 'Outlined: in both lists.',
			metric: 'KL(P ‖ Q)',
			bestLabel: 't-SNE, best of 5 runs',
			bestSoFar: 't-SNE, best run so far',
			fromYours: 'Start from your map',
			random: 'Random start',
			iterStart: 'Start: {what}. Press play or step through the iterations.',
			yourMap: 'your map',
			randomMap: 'tiny random coordinates, as in scikit-learn',
			iterEarly:
				'Iteration {i} of {n}: early exaggeration. Every pull is 12 times stronger, so groups form first.',
			iterLate: 'Iteration {i} of {n}: fine-tuning with the true neighbourhoods.',
			maxIter: 'Max. iterations',
			iterLimitFalling:
				'Reached the limit of {i} iterations without converging: the KL was still falling ({d} % over the last 100 iterations). Allow more iterations.',
			iterLimitFlat:
				'Reached the limit of {i} iterations without converging. The KL barely changed over the last 100, but the run never met scikit-learn’s stopping rule, so it may still find a better map: allow more iterations.',
			iterStalled:
				'Stopped after {i} iterations: the KL has not beaten its best for 300 iterations, so scikit-learn stops here.',
			iterBlewUp:
				'Stopped after {i} iterations without converging. This run was best at iteration {b} (KL {k}); after that its steps grew too large and the map came apart. scikit-learn does the same at low perplexity: try another random start.',
			iterFlat: 'Converged after {i} iterations: the forces are almost zero.',
			yoursNote: 'Your map: KL = {k}.',
			klChart:
				'Line chart of the KL divergence over the iterations so far, with the end of early exaggeration marked at iteration 250.',
			klAxis: 'iteration',
			klLabel: 'KL(P ‖ Q) over the iterations',
			exaggerationEnd: 'end of exaggeration',
			pythonLabel: 'Python code: your map and t-SNE on 24 digits'
		},
		de: {
			exColours: 'Farben',
			exDigits: 'Ziffern',
			scenarioColours:
				'24 Farbfelder. Jedes ist ein Punkt in 3-D: wie viel Rot, Grün und Blau es enthält (0–255).',
			scenarioDigits:
				'24 handgeschriebene Ziffern aus 14×14 Pixeln. Jede ist ein Punkt in 196-D: eine Dimension pro Pixel.',
			hue: {
				red: 'Rot',
				orange: 'Orange',
				yellow: 'Gelb',
				lime: 'Gelbgrün',
				green: 'Grün',
				turquoise: 'Türkis',
				blue: 'Blau',
				violet: 'Violett',
				purple: 'Lila',
				pink: 'Pink'
			} as Record<HueName, string>,
			grouping: 'Gruppierung (0 = gleichmäßiger Farbkreis, 1 = vier Gruppen)',
			wheel:
				'Farbkreis der 24 Farbfelder: Der Winkel ist der Farbton, dunklere Farbfelder liegen näher an der Mitte.',
			wheelCaption:
				'Die 24 Farben auf dem Farbkreis. Der Winkel ist der Farbton (Rot oben), der Abstand von der Mitte die Helligkeit: dunkler innen, heller außen. Der Rand zeigt alle Farbtöne. Beweg den Regler Gruppierung, und die Farben verteilen sich rund um den Kreis oder sammeln sich in Gruppen, oder zieh ein Farbfeld auf dem Kreis, um seine Farbe zu ändern.',
			ownColours:
				'Das sind jetzt deine eigenen Farben: Der Regler Gruppierung oder Zurücksetzen holt die erzeugten zurück.',
			swatchName: 'Farbfeld {n} von 24, {f}, RGB {r}, {g}, {b}',
			wheelSwatch:
				'{name}. Zieh es um den Kreis, um den Farbton zu ändern, nach innen oder außen für die Helligkeit.',
			swatch: 'Farbfeld {n} von 24, {f}, RGB {r}, {g}, {b}, bei {x}, {y}',
			selectedSwatch: 'Gewählt: Farbfeld {n}, {f}, RGB {r}, {g}, {b}',
			chartColours: 'Karte mit 24 Farbfeldern, jedes als kleines Quadrat an seiner Position.',
			hintColours: 'Zieh die Farbfelder. Klick eins an, um seine Nachbarn zu sehen.',
			hintModelColours: 'Klick ein Farbfeld an, um seine Nachbarn zu sehen.',
			legPullColours: 'Nachbarn des gewählten Farbfelds in RGB (dicker = näher)',
			inRgb: 'Am nächsten in RGB (p)',
			pythonLabelColours: 'Python-Code: deine Karte und t-SNE auf 24 Farben',
			loading: 'Die Ziffern werden geladen …',
			perplexity: 'Perplexität (ungefähr: wie viele Nachbarn zählen)',
			size: 'Kartengröße (halbe Breite)',
			bestSize: 'Beste Größe für deine Anordnung',
			forces: 'Kräfte',
			on: 'zeigen',
			off: 'verbergen',
			hint: 'Zieh die Ziffern. Klick eine an, um ihre Nachbarn zu sehen.',
			hintModel: 'Klick eine Ziffer an, um ihre Nachbarn zu sehen.',
			chart:
				'Karte mit 24 handgeschriebenen Ziffern (Nullen, Einsen und Siebenen), jede als kleines Bild an ihrer Position.',
			digit: 'Ziffer {d} (Bild {n} von 24) bei {x}, {y}',
			legPull: 'Nachbarn der gewählten Ziffer in Pixeln (dicker = näher)',
			legForce: 'wohin t-SNE jede Ziffer schieben würde',
			selected: 'Gewählt: Bild {n}, eine {d}',
			inPixels: 'Am nächsten in Pixeln (p)',
			onMap: 'Am nächsten auf der Karte (q)',
			shared: '{k} von {n} Nachbarn gemeinsam',
			sharedNote: 'Umrandet: in beiden Listen.',
			metric: 'KL(P ‖ Q)',
			bestLabel: 't-SNE, bester von 5 Läufen',
			bestSoFar: 't-SNE, bester Lauf bisher',
			fromYours: 'Von deiner Karte starten',
			random: 'Zufälliger Start',
			iterStart: 'Start: {what}. Drück Play oder geh die Iterationen einzeln durch.',
			yourMap: 'deine Karte',
			randomMap: 'winzige zufällige Koordinaten, wie in scikit-learn',
			iterEarly:
				'Iteration {i} von {n}: Early Exaggeration. Jeder Zug ist 12-mal stärker, damit sich zuerst Gruppen bilden.',
			iterLate: 'Iteration {i} von {n}: Feinschliff mit den echten Nachbarschaften.',
			maxIter: 'Max. Iterationen',
			iterLimitFalling:
				'Grenze von {i} Iterationen erreicht, ohne zu konvergieren: Die KL fiel noch ({d} % in den letzten 100 Iterationen). Erlaub mehr Iterationen.',
			iterLimitFlat:
				'Grenze von {i} Iterationen erreicht, ohne zu konvergieren. Die KL hat sich in den letzten 100 kaum verändert, aber der Lauf hat die Abbruchregel von scikit-learn nie erfüllt, kann also noch eine bessere Karte finden: Erlaub mehr Iterationen.',
			iterStalled:
				'Abgebrochen nach {i} Iterationen: Die KL hat ihren besten Wert seit 300 Iterationen nicht unterboten, also hört scikit-learn hier auf.',
			iterBlewUp:
				'Abgebrochen nach {i} Iterationen, ohne zu konvergieren. Am besten war dieser Lauf bei Iteration {b} (KL {k}); danach wurden seine Schritte zu groß, und die Karte ist auseinandergeflogen. scikit-learn macht bei kleiner Perplexität dasselbe: Versuch einen anderen zufälligen Start.',
			iterFlat: 'Konvergiert nach {i} Iterationen: Die Kräfte sind fast null.',
			yoursNote: 'Deine Karte: KL = {k}.',
			klChart:
				'Liniendiagramm der KL-Divergenz über die bisherigen Iterationen, das Ende der Early Exaggeration ist bei Iteration 250 markiert.',
			klAxis: 'Iteration',
			klLabel: 'KL(P ‖ Q) über die Iterationen',
			exaggerationEnd: 'Ende der Exaggeration',
			pythonLabel: 'Python-Code: deine Karte und t-SNE auf 24 Ziffern'
		}
	};
	const lang = $derived(currentLang());
	const L = $derived(text[lang]);
	const fmtKl = (v: number) => fmt(lang, v, 3);
	const fill = (s: string, vars: Record<string, string | number>) =>
		s.replace(/\{(\w+)\}/g, (_, key) => String(vars[key]));

	let example = $state<Example>('colours');
	const colours = $derived(example === 'colours');
	let digits = $state.raw<Digit[]>([]);
	onMount(async () => {
		digits = handDigits(await loadDigits());
	});
	/** The points t-SNE sees: RGB values or pixels. */
	/** Colours example: 1 = four families and a purple, 0 = evenly around the colour circle. */
	let grouping = $state(1);
	/** Your own colours, made by dragging on the colour wheel; the slider goes back to generated ones. */
	let custom = $state.raw<[number, number, number][] | null>(null);
	const rgbs = $derived(custom ?? swatchColours(grouping));
	function setGrouping(v: number) {
		grouping = v;
		custom = null;
	}
	function moveColour(i: number, rgb: [number, number, number]) {
		const next = (custom ?? rgbs).slice();
		next[i] = rgb;
		custom = next;
		start = null;
	}
	const vectors = $derived(colours ? rgbs : digits.map((d) => d.pixels));
	const n = $derived(vectors.length);
	const ids = $derived(Array.from({ length: n }, (_, i) => i));
	/** Non-zero pixels of every digit, for drawing: column, row, darkness 0–1. */
	const inks = $derived(
		digits.map((d) =>
			d.pixels.flatMap((v, k) =>
				v > 0 ? [{ c: k % DIGIT_SIDE, r: Math.floor(k / DIGIT_SIDE), o: v / 16 }] : []
			)
		)
	);

	let mode = $state<'manual' | 'model'>('manual');
	let perplexity = $state(5);
	let size = $state(20);
	let showForces = $state<'on' | 'off'>('off');
	let maxIter = $state(1000);
	/** Keep about 200 frames per run, whatever the limit. */
	const every = $derived(maxIter / 200);
	let selected = $state(0);
	/** Your layout as fractions of the half-width; the map is layout × size. */
	let layout = $state.raw<[number, number][]>(startLayout(24));

	// Plain caches (not state): filled on demand inside the derived values below
	const affCache: Record<string, Affinities> = {};
	const aff = $derived.by(() => {
		if (!n) return null;
		if (colours && custom) return affinities(vectors, perplexity);
		return (affCache[`${example}-${grouping}-${perplexity}`] ??= affinities(vectors, perplexity));
	});

	const yourMap = $derived(layout.map(([x, y]) => [round2(x * size), round2(y * size)]));
	const yourY = $derived(flatMap(yourMap));
	const yourKl = $derived(aff ? klDivergence(aff, yourY) : NaN);

	/** The algorithm's reference: the lowest KL of 5 runs from sklearn-style random starts. */
	const bestCache: Record<string, number> = {};
	const bestKl = $derived.by(() => {
		if (!aff) return null;
		const key = colours && custom ? null : `${example}-${grouping}-${perplexity}-${maxIter}`;
		const cached = key === null ? undefined : bestCache[key];
		if (cached !== undefined) return cached;
		const best = Math.min(
			...Array.from({ length: RUNS }, (_, k) => {
				const rng = createRng(k + 1);
				return tsnePath(
					aff,
					randomStart(n, () => rng.normal()),
					{ every: maxIter, maxIter }
				).at(-1)!.kl;
			})
		);
		if (key !== null) bestCache[key] = best;
		return best;
	});

	// Algorithm mode: a run from your map or from a random start
	let source = $state<'yours' | 'random'>('yours');
	let start = $state.raw<Float64Array | null>(null);
	let seed = 100;
	const stepper = new Stepper({ interval: 60 });
	const path = $derived(aff && start ? tsnePath(aff, start, { every, maxIter }) : []);
	/** Set by the start buttons: the new run plays as soon as it is computed. */
	let autoplay = false;
	$effect(() => {
		const len = path.length;
		untrack(() => {
			stepper.load(len, { play: autoplay });
			autoplay = false;
		});
	});
	$effect(() => {
		if (mode === 'model' && !start) useYours(false);
	});
	$effect(() => () => stepper.pause());
	const index = $derived(Math.min(stepper.index, Math.max(0, path.length - 1)));
	const step = $derived(mode === 'model' && path.length ? path[index] : null);

	function useYours(play = true) {
		source = 'yours';
		autoplay = play;
		start = Float64Array.from(yourY);
	}
	function useRandom() {
		source = 'random';
		const rng = createRng(seed++);
		autoplay = true;
		start = randomStart(n, () => rng.normal());
	}
	// Changing your map (or the perplexity) makes the next run start from the new map
	$effect(() => {
		void yourY;
		if (mode === 'manual') start = null;
	});

	const shownY = $derived(step ? step.Y : yourY);
	/**
	 * The square on view. Your map: centred on 0 with your map size. A run's map: centred on its own
	 * bounding box, because sklearn's per-coordinate gains let the whole map drift (the forces sum
	 * to zero, the scaled steps do not), and a shift changes no distance and no KL.
	 */
	const view = $derived.by(() => {
		if (!step) return { cx: 0, cy: 0, half: size };
		let [x0, x1, y0, y1] = [Infinity, -Infinity, Infinity, -Infinity];
		for (let i = 0; i < step.Y.length; i += 2) {
			x0 = Math.min(x0, step.Y[i]);
			x1 = Math.max(x1, step.Y[i]);
			y0 = Math.min(y0, step.Y[i + 1]);
			y1 = Math.max(y1, step.Y[i + 1]);
		}
		const half = Math.max((Math.max(x1 - x0, y1 - y0) / 2) * 1.15, 1e-6);
		return { cx: (x0 + x1) / 2, cy: (y0 + y1) / 2, half };
	});

	// The selected digit: its neighbours in pixel space and on the map
	const sel = $derived(Math.min(selected, Math.max(0, n - 1)));
	const pRow = $derived(
		aff ? Array.from({ length: n }, (_, j) => aff.conditional[sel * n + j]) : []
	);
	const qRow = $derived(n ? mapNeighbourProbabilities(shownY, sel) : []);
	const top = (row: number[]) =>
		row
			.map((v, j) => ({ j, v }))
			.filter((e) => e.j !== sel)
			.sort((a, b) => b.v - a.v)
			.slice(0, TOP);
	const topP = $derived(top(pRow));
	const topQ = $derived(top(qRow));
	const sharedSet = $derived(
		new Set(topP.map((e) => e.j).filter((j) => topQ.some((e) => e.j === j)))
	);
	const maxP = $derived(Math.max(...pRow, 1e-12));

	/** Net force on every digit (the negative gradient with the true P), for the arrows. */
	const netForces = $derived.by(() => {
		if (showForces === 'off' || !aff) return [];
		const { attract, repel } = forces(aff, shownY);
		return Array.from({ length: n }, (_, i) => [
			attract[2 * i] + repel[2 * i],
			attract[2 * i + 1] + repel[2 * i + 1]
		]);
	});
	const maxForce = $derived(Math.max(...netForces.map(([x, y]) => Math.hypot(x, y)), 1e-12));

	const finished = $derived(step !== null && index >= path.length - 1);

	/**
	 * Your finished Algorithm runs count too: the t-SNE bar shows the lowest final KL of the five
	 * reference runs and of every run you finished with the same data, perplexity and limit.
	 */
	const settingsKey = $derived(`${colours ? rgbs.join(';') : 'digits'}|${perplexity}|${maxIter}`);
	let ownBest = $state.raw<Record<string, number>>({});
	$effect(() => {
		if (!finished || !step) return;
		const kl = step.kl;
		const key = settingsKey;
		untrack(() => {
			if (!(ownBest[key] <= kl)) ownBest = { ...ownBest, [key]: kl };
		});
	});
	const shownBest = $derived(
		bestKl === null ? null : Math.min(bestKl, ownBest[settingsKey] ?? Infinity)
	);
	/** Only relabel when the improvement shows at the scoreboard's three decimals. */
	const ownBeatsFive = $derived(
		bestKl !== null && shownBest !== null && fmtKl(shownBest) !== fmtKl(bestKl)
	);
	const phaseText = $derived.by(() => {
		if (!step) return '';
		if (finished) {
			if (step.stopped === 'small-gradient') return fill(L.iterFlat, { i: step.iter });
			if (step.stopped === 'max-iter') {
				const before = path.find((st) => st.iter === step.iter - 100);
				const drop = before ? (before.kl - step.kl) / before.kl : 0;
				return drop > 0.005
					? fill(L.iterLimitFalling, { i: step.iter, d: fmt(lang, drop * 100, 1) })
					: fill(L.iterLimitFlat, { i: step.iter });
			}
			// The best map after the exaggeration: much better than the end means the run came apart
			const best = path
				.filter((st) => !st.exaggerated)
				.reduce((a, b) => (b.kl < a.kl ? b : a), step);
			return best.kl < 0.85 * step.kl
				? fill(L.iterBlewUp, { i: step.iter, b: best.iter, k: fmtKl(best.kl) })
				: fill(L.iterStalled, { i: step.iter });
		}
		if (step.iter === 0)
			return fill(L.iterStart, { what: source === 'yours' ? L.yourMap : L.randomMap });
		return fill(step.exaggerated ? L.iterEarly : L.iterLate, { i: step.iter, n: maxIter });
	});
	const klSoFar = $derived(path.slice(0, index + 1).map((s) => ({ x: s.iter, y: s.kl })));
	const klMax = $derived(Math.max(...path.map((s) => s.kl), 0.1));

	function setHandles(next: Point[]) {
		if (mode !== 'manual') return;
		layout = next.map((p) => [
			Math.round((p.x / size) * 1000) / 1000,
			Math.round((p.y / size) * 1000) / 1000
		]);
	}
	const handles = $derived(
		Array.from({ length: n }, (_, i) => ({ x: shownY[2 * i], y: shownY[2 * i + 1] }))
	);

	function fitSize() {
		if (!aff) return;
		const unit = flatMap(layout);
		const s = bestMapScale(aff, unit, 0.5, 400);
		size = Number(s.toPrecision(2));
	}
	function setExample(next: Example) {
		if (next === example) return;
		example = next;
		reset();
	}
	function reset() {
		stepper.pause();
		layout = startLayout(24);
		maxIter = 1000;
		size = 20;
		grouping = 1;
		custom = null;
		perplexity = 5;
		selected = 0;
		start = null;
	}

	let boxWidth = $state(0);
	const MARGIN = { top: 12, right: 14, bottom: 40, left: 52 };
	const side = $derived(Math.max(0, Math.min(boxWidth - MARGIN.left - MARGIN.right, 460)));

	const exampleOptions = $derived([
		{ value: 'colours' as const, label: L.exColours },
		{ value: 'digits' as const, label: L.exDigits }
	]);
	const modeOptions = $derived([
		{ value: 'manual' as const, label: t(lang, 'fit.manual') },
		{ value: 'model' as const, label: t(lang, 'fit.model') }
	]);
	const maxIterOptions = MAX_ITERS.map((v) => ({ value: v, label: v.toLocaleString(lang) }));
	const forceOptions = $derived([
		{ value: 'off' as const, label: L.off },
		{ value: 'on' as const, label: L.on }
	]);
	const legendItems = $derived([
		{ label: colours ? L.legPullColours : L.legPull, color: 'var(--muted)' },
		...(showForces === 'on' ? [{ label: L.legForce, color: 'var(--series-2)' }] : [])
	]);
	const tick = (v: number) => v.toLocaleString(lang, { maximumSignificantDigits: 3 });
	const pct = (v: number) => `${fmt(lang, v * 100, v < 0.1 ? 1 : 0)} %`;
	const algo = $derived(mode === 'model' && step !== null);
	/** Accessible name of item i: swatch with family and RGB, or digit with its label. */
	function itemName(i: number) {
		if (colours) {
			const [r, g, b] = rgbs[i];
			return fill(L.selectedSwatch, { n: i + 1, f: L.hue[hueName(rgbs[i])], r, g, b });
		}
		return fill(L.selected, { n: i + 1, d: digits[i].label });
	}
</script>

{#snippet thumb(i: number, px: number)}
	{#if colours}
		<svg class="thumb" viewBox="0 0 14 14" width={px} height={px} aria-hidden="true">
			<rect
				class="swatch"
				x="0.5"
				y="0.5"
				width="13"
				height="13"
				rx="2"
				style:fill="rgb({rgbs[i].join(',')})"
			/>
		</svg>
	{:else}
		{@render digitThumb(i, px)}
	{/if}
{/snippet}

{#snippet digitThumb(i: number, px: number)}
	<svg
		class="thumb"
		viewBox="0 0 {DIGIT_SIDE} {DIGIT_SIDE}"
		width={px}
		height={px}
		shape-rendering="crispEdges"
		style="--c: {CLASS_COLOR[digits[i].label]}"
		aria-hidden="true"
	>
		<rect class="bg" width={DIGIT_SIDE} height={DIGIT_SIDE} />
		{#each inks[i] as p, k (k)}
			<rect class="ink" x={p.c} y={p.r} width="1" height="1" fill-opacity={p.o} />
		{/each}
		<rect class="frame" x="0.4" y="0.4" width={DIGIT_SIDE - 0.8} height={DIGIT_SIDE - 0.8} />
	</svg>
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
		<p class="note scenario">{colours ? L.scenarioColours : L.scenarioDigits}</p>
	</div>
	{#if !n || !aff}
		<p class="note">{L.loading}</p>
	{:else}
		<div class="controls">
			<div class="field">
				<span class="label">{t(lang, 'fit.mode')}</span>
				<SegmentedControl label={t(lang, 'fit.mode')} options={modeOptions} bind:value={mode} />
			</div>
			{#if colours}
				<Slider
					label={L.grouping}
					bind:value={() => grouping, setGrouping}
					min={0}
					max={1}
					step={0.1}
					format={(v) => fmt(lang, v, 1)}
				/>
			{/if}
			<Slider
				label={L.perplexity}
				bind:value={perplexity}
				min={2}
				max={15}
				step={1}
				format={(v) => String(v)}
			/>
			{#if mode === 'manual'}
				<Slider
					label={L.size}
					bind:value={() => nearestSizeIndex(size), (i) => (size = SIZES[i])}
					min={0}
					max={SIZES.length - 1}
					step={1}
					format={() => tick(size)}
				/>
			{/if}
			<div class="field">
				<span class="label">{L.forces}</span>
				<SegmentedControl label={L.forces} options={forceOptions} bind:value={showForces} />
			</div>
			<div class="field">
				<span class="label">{L.maxIter}</span>
				<SegmentedControl label={L.maxIter} options={maxIterOptions} bind:value={maxIter} />
			</div>
		</div>

		{#if mode === 'model'}
			<div class="buttons">
				<Button onclick={() => useYours()}>{L.fromYours}</Button>
				<Button onclick={useRandom}>{L.random}</Button>
			</div>
			<PlayControls {stepper} />
			<p class="phase" role="status">{phaseText}</p>
		{/if}
		<div class="buttons">
			{#if mode === 'manual'}<Button onclick={fitSize}>{L.bestSize}</Button>{/if}
			<Button onclick={reset}>{t(lang, 'controls.reset')}</Button>
		</div>

		<div class="main">
			<div class="plot" bind:clientWidth={boxWidth}>
				{#if colours}
					<ColourWheel
						{rgbs}
						selected={sel}
						label={L.wheel}
						caption={custom ? `${L.wheelCaption} ${L.ownColours}` : L.wheelCaption}
						describe={(i) => {
							const rgb = rgbs[i] ?? [0, 0, 0];
							const [r, g, b] = rgb;
							const f = L.hue[hueName(rgb)];
							return fill(L.wheelSwatch, { name: fill(L.swatchName, { n: i + 1, f, r, g, b }) });
						}}
						onmove={moveColour}
						onselect={(i) => (selected = i)}
					/>
				{/if}
				<div class="square" style:width="{side + MARGIN.left + MARGIN.right}px">
					<Chart
						label={colours ? L.chartColours : L.chart}
						height={side + MARGIN.top + MARGIN.bottom}
						margin={MARGIN}
					>
						{#snippet children({ innerWidth, innerHeight })}
							{@const x = scaleLinear()
								.domain([view.cx - view.half, view.cx + view.half])
								.range([0, innerWidth])}
							{@const y = scaleLinear()
								.domain([view.cy - view.half, view.cy + view.half])
								.range([innerHeight, 0])}
							{@const px = (i: number) => x(shownY[2 * i])}
							{@const py = (i: number) => y(shownY[2 * i + 1])}
							<AxisY scale={y} {innerWidth} ticks={5} grid format={tick} />
							<AxisX scale={x} {innerHeight} ticks={5} format={tick} />
							{#each pRow as p, j (j)}
								{#if j !== sel && p / maxP > 0.04}
									<line
										class="pull"
										x1={px(sel)}
										y1={py(sel)}
										x2={px(j)}
										y2={py(j)}
										stroke-width={0.8 + (5 * p) / maxP}
									/>
								{/if}
							{/each}
							{#each ids as i (i)}
								<g
									class="digit"
									class:sel={i === sel}
									transform="translate({px(i) - THUMB / 2},{py(i) - THUMB / 2})"
								>
									{@render thumb(i, THUMB)}
								</g>
							{/each}
							{#each netForces as [fx, fy], i (i)}
								{@const len = (34 * Math.hypot(fx, fy)) / maxForce}
								{#if len > 2}
									{@const ux = fx / Math.hypot(fx, fy)}
									{@const uy = -fy / Math.hypot(fx, fy)}
									{@const x2 = px(i) + ux * len}
									{@const y2 = py(i) + uy * len}
									<path
										class="force"
										d="M{px(i)},{py(i)}L{x2},{y2}M{x2},{y2}l{-ux * 6 - uy * 4},{-uy * 6 +
											ux * 4}M{x2},{y2}l{-ux * 6 + uy * 4},{-uy * 6 - ux * 4}"
									/>
								{/if}
							{/each}
							<DraggablePoints
								bind:points={() => handles, setHandles}
								xScale={x}
								yScale={y}
								{innerWidth}
								{innerHeight}
								radius={THUMB / 2 + 2}
								color="transparent"
								onactivate={(i) => (selected = i)}
								describe={(p) => {
									const i = handles.indexOf(p);
									if (colours) {
										const rgb = rgbs[i] ?? [0, 0, 0];
										const [r, g, b] = rgb;
										return fill(L.swatch, {
											n: i + 1,
											f: L.hue[hueName(rgb)],
											r,
											g,
											b,
											x: tick(p.x),
											y: tick(p.y)
										});
									}
									return fill(L.digit, {
										d: digits[i]?.label ?? '',
										n: i + 1,
										x: tick(p.x),
										y: tick(p.y)
									});
								}}
							/>
						{/snippet}
					</Chart>
				</div>
				<p class="hint">
					{mode === 'manual'
						? colours
							? L.hintColours
							: L.hint
						: colours
							? L.hintModelColours
							: L.hintModel}
				</p>
				<Legend items={legendItems} />
			</div>

			<div class="readout">
				<Scoreboard
					metric={L.metric}
					yoursLabel={algo ? t(lang, 'fit.current') : undefined}
					yoursColor={algo ? 'var(--series-2)' : undefined}
					yours={algo ? step!.kl : yourKl}
					best={shownBest}
					bestLabel={ownBeatsFive ? L.bestSoFar : L.bestLabel}
					matchedText={algo ? '' : undefined}
					format={fmtKl}
				/>
				{#if algo}
					<p class="note">{fill(L.yoursNote, { k: fmtKl(yourKl) })}</p>
					<Chart
						label={L.klChart}
						height={150}
						margin={{ top: 10, right: 12, bottom: 32, left: 46 }}
					>
						{#snippet children({ innerWidth, innerHeight })}
							{@const sx = scaleLinear().domain([0, maxIter]).range([0, innerWidth])}
							{@const sy = scaleLinear().domain([0, klMax]).nice().range([innerHeight, 0])}
							<AxisY scale={sy} {innerWidth} ticks={3} grid format={(v) => fmt(lang, v, 1)} />
							<AxisX scale={sx} {innerHeight} ticks={4} label={L.klAxis} format={tick} />
							<RuleX value={250} xScale={sx} {innerHeight} label={L.exaggerationEnd} />
							<Line points={klSoFar} xScale={sx} yScale={sy} color="var(--series-2)" />
						{/snippet}
					</Chart>
					<p class="note">{L.klLabel}</p>
				{/if}
				<div class="selected">
					<div class="big">{@render thumb(sel, 48)}</div>
					<p class="note strong">{itemName(sel)}</p>
				</div>
				{#each [{ title: colours ? L.inRgb : L.inPixels, list: topP }, { title: L.onMap, list: topQ }] as group (group.title)}
					<div class="nb">
						<p class="note">{group.title}</p>
						<ul>
							{#each group.list as e (e.j)}
								<li class:shared={sharedSet.has(e.j)}>
									<button type="button" onclick={() => (selected = e.j)} aria-label={itemName(e.j)}>
										{@render thumb(e.j, 30)}
									</button>
									<span class="tabular">{pct(e.v)}</span>
								</li>
							{/each}
						</ul>
					</div>
				{/each}
				<p class="note">
					{fill(L.shared, { k: sharedSet.size, n: TOP })}. {L.sharedNote}
				</p>
			</div>
		</div>
	{/if}
</div>

<PythonPanel
	code={python({
		example,
		colours: rgbs,
		grouping: custom ? null : grouping,
		perplexity,
		maxIter,
		map: yourMap,
		start: mode === 'model' && source === 'random' ? 'random' : 'yours'
	})}
	label={colours ? L.pythonLabelColours : L.pythonLabel}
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
	.phase {
		margin: 0;
		font-weight: 600;
		min-height: 1.5em;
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
	.square {
		max-width: 100%;
	}
	/* The hit circles of the digits only show a ring on hover and focus, so they do not cut the frames */
	.square :global(circle[role='button']) {
		stroke: transparent;
	}
	.square :global(circle[role='button']:is(:hover, :focus-visible, .dragging)) {
		stroke: var(--ink);
	}
	.hint {
		margin: 0.25rem 0 0.5rem;
		font-size: 0.85rem;
		color: var(--ink-2);
	}
	.pull {
		stroke: var(--muted);
		stroke-opacity: 0.7;
		stroke-linecap: round;
		pointer-events: none;
	}
	.digit {
		pointer-events: none;
	}
	.thumb {
		display: block;
		overflow: visible;
	}
	.thumb .swatch {
		stroke: var(--ink-2);
		stroke-width: 0.6;
	}
	.digit.sel .thumb .swatch {
		stroke: var(--ink);
		stroke-width: 1.4;
	}
	.thumb .bg {
		fill: var(--surface);
	}
	.thumb .frame {
		fill: none;
		stroke: var(--c);
		stroke-width: 0.8;
	}
	.digit.sel .thumb .frame {
		stroke: var(--ink);
		stroke-width: 1.4;
	}
	.thumb .ink {
		fill: var(--ink);
	}
	.force {
		fill: none;
		stroke: var(--series-2);
		stroke-width: 2;
		stroke-linecap: round;
		pointer-events: none;
	}
	.readout {
		background: var(--surface-2);
		border-radius: 8px;
		padding: 0.8rem 1rem;
		display: grid;
		gap: 0.5rem;
		min-width: 0;
	}
	.selected {
		display: flex;
		align-items: center;
		gap: 0.75rem;
	}
	.nb ul {
		list-style: none;
		margin: 0.2rem 0 0;
		padding: 0;
		display: flex;
		flex-wrap: wrap;
		gap: 0.4rem;
	}
	.nb li {
		display: grid;
		justify-items: center;
		gap: 0.1rem;
		font-size: 0.75rem;
		color: var(--ink-2);
		padding: 2px;
		border: 2px solid transparent;
		border-radius: 4px;
	}
	.nb li.shared {
		border-color: var(--ink);
	}
	.nb button {
		padding: 0;
		border: 0;
		background: none;
		cursor: pointer;
		display: block;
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

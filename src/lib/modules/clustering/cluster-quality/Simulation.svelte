<script lang="ts">
	import { scaleLinear } from 'd3';
	import { currentLang, fmt, t } from '#lib/i18n/index.ts';
	import { fitKMeans, silhouette } from '#lib/ml/kmeans.ts';
	import {
		calinskiHarabasz,
		calinskiHarabaszParts,
		clusterIds,
		clusterMeans,
		daviesBouldin,
		daviesBouldinParts,
		matchLabels,
		silhouetteParts,
		withinSS
	} from '#lib/ml/clusterScores.ts';
	import { scoreLayouts, STOP_BOUNDS, type ScoreLayoutId } from '#lib/data/clusters.ts';
	import Chart from '#lib/viz/Chart.svelte';
	import AxisX from '#lib/viz/AxisX.svelte';
	import AxisY from '#lib/viz/AxisY.svelte';
	import DraggablePoints, { type Point } from '#lib/viz/DraggablePoints.svelte';
	import Legend from '#lib/viz/Legend.svelte';
	import Slider from '#lib/ui/Slider.svelte';
	import Button from '#lib/ui/Button.svelte';
	import SegmentedControl from '#lib/ui/SegmentedControl.svelte';
	import Scoreboard from '#lib/ui/Scoreboard.svelte';
	import PythonPanel from '#lib/python/PythonPanel.svelte';
	import SilhouettePlot from './SilhouettePlot.svelte';
	import KScores, { type KScore } from './KScores.svelte';
	import { python } from './python.ts';

	const K_MAX = 10;
	const [XB, YB] = STOP_BOUNDS;
	const color = (c: number) => `var(--series-${(c % 10) + 1})`;
	/** Same K-Means settings as the Python snippet's n_init (more starts: fewer local optima). */
	const FIT = { seed: 0, nInit: 50 };

	const text = {
		en: {
			exClear: 'Clear groups',
			exClose: 'Close together',
			exOutlier: 'One far point',
			exNested: 'Groups of groups',
			exMoons: 'Two moons',
			scClear:
				'Three round groups, far apart. Here every score agrees. Paint one point into another group and watch its bar in the silhouette diagram.',
			scClose:
				'Two groups that touch. Pick Move points and drag the centre of one group (the ringed circle) to pull the whole group away: which score notices?',
			scOutlier:
				'Two groups and one point far away in the north-east, which belongs to the eastern group. Look at how much of the inertia that single point causes.',
			scNested:
				'Four groups that form two pairs. Your grouping has four; set your groups to 2 and paint one colour per pair. Which scores like that better?',
			scMoons:
				'Two interleaving moons; your grouping is the two moons. Compare it with the straight cut K-Means makes, or paint that cut yourself.',
			unit: 'Unit',
			k: 'Clusters',
			xAxis: 'east',
			yAxis: 'north',
			chart:
				'Scatter plot of the points, coloured by group, with a faint line from each point to the mean of its group.',
			point: 'Point {n}, group {g}, at {x} east, {y} north',
			centre: 'Centre of group {g} at {x} east, {y} north: drag to move the whole group',
			hintYou: 'Drag a point, or drag a ringed group centre to move the whole group.',
			hintPaint:
				'Pick a colour, then click points or drag across them to paint them into that group.',
			tool: 'Tool',
			toolPaint: 'Paint groups',
			toolMove: 'Move points',
			brush: 'Paint with',
			brushBtn: 'Paint with group {g}',
			pointPaint: 'Point {n}, group {g}: press Enter to paint it with group {b}',
			beat: 'You beat K-Means on this score!',
			needsTwo: '{s}: needs at least two clusters.',
			kTitleYou:
				'The four scores for K-Means with k = 1…10; the green diamond is your grouping at its number of groups',
			kTitleOneYou:
				'This score for K-Means with k = 1…10; the green diamond is your grouping at its number of groups',
			hintAlgo: 'Drag a point: K-Means is refitted after every move.',
			hintSil: 'Click a point to see its silhouette.',
			hintW: 'Click a point to see its share of the inertia.',
			legPoints: 'points (colour = group)',
			legCentre: 'group centre (drag to move the group)',
			legOwn: 'to its own group (a)',
			legOther: 'to the nearest other group (b)',
			yours: 'Your grouping',
			kmeans: 'K-Means, k = {k}',
			silhouette: 'Silhouette (higher is better)',
			inertia: 'Inertia ({u}², lower is better)',
			show: 'Score',
			all: 'All four',
			ch: 'Calinski–Harabasz',
			db: 'Davies–Bouldin',
			chBoard: 'Calinski–Harabasz (higher is better)',
			dbBoard: 'Davies–Bouldin (lower is better)',
			legLink: 'distance to the group centre',
			legMean: 'overall mean',
			legBetween: 'group centre to overall mean (B)',
			legSpread: 'spread σ around the centre',
			legWorst: 'to the worst neighbour',
			pickW: 'Click a point to see its share of the inertia.',
			chDetail:
				'Between the groups: B = {b} {u}², the squared distance of every group centre to the overall mean, times the size of the group. Within the groups: W = {w} {u}², the inertia.',
			chFormula: 'CH = (B / (k − 1)) / (W / (n − k)) = ({b} / {k1}) / ({w} / {nk}) = {s}',
			dbIntro:
				'For every group: its spread σ (mean distance of its points to its centre) and its worst neighbour, the group with the largest (σ + σ′) / distance between the centres.',
			dbRow: 'Group {g}: ({s} + {sh}) / {d} = {r} with group {h}',
			dbFormula: 'DB = mean of the {k} worst ratios = {s}',
			silChart:
				'Silhouette diagram: one horizontal bar per point, grouped by cluster and sorted; the dashed line is the mean.',
			silTitle: 'Silhouette of every point ({who})',
			mean: 'mean {s}',
			pick: 'Click a point (or a bar) to see how its silhouette is made.',
			detail:
				'Point {n} is in group {g}. Its mean distance to the {na} other points of its group is a = {a} {u}; to the points of group {h}, the nearest other group, it is b = {b} {u}.',
			detailS: 's = (b − a) / max(a, b) = ({b} − {a}) / {m} = {s}',
			detailAlone: 'Point {n} is alone in group {g}, so its silhouette is 0 by definition.',
			detailW:
				'Its squared distance to the centre of its group adds {d} {u}² to the inertia of {w} {u}² ({p}).',
			moveTo: 'Move point {n} to group',
			moveBtn: 'Move point {n} to group {g}',
			nones: 'needs two groups',
			kTitle: 'The four scores for K-Means with k = 1…10',
			kTitleOne: 'This score for K-Means with k = 1…10',
			kInertia: 'Inertia ↓',
			kSil: 'Silhouette ↑',
			kCh: 'Calinski–Harabasz ↑',
			kDb: 'Davies–Bouldin ↓',
			kBend: 'Always falls: look for the bend',
			kBest: 'Prefers k = {k}',
			kLabel: '{s} of the best K-Means fit for k from {lo} to 10; the current k is ringed.'
		},
		de: {
			exClear: 'Klare Gruppen',
			exClose: 'Dicht beieinander',
			exOutlier: 'Ein ferner Punkt',
			exNested: 'Gruppen aus Gruppen',
			exMoons: 'Zwei Monde',
			scClear:
				'Drei runde Gruppen, weit voneinander entfernt. Hier sind sich alle Maße einig. Mal einen Punkt in eine andere Gruppe und beobachte seinen Balken im Silhouettendiagramm.',
			scClose:
				'Zwei Gruppen, die sich berühren. Wähl Punkte verschieben und zieh die Mitte einer Gruppe (den umringten Kreis), um die ganze Gruppe wegzuziehen: Welches Maß merkt es?',
			scOutlier:
				'Zwei Gruppen und ein Punkt weit weg im Nordosten, der zur östlichen Gruppe gehört. Sieh dir an, wie viel der Inertia dieser eine Punkt verursacht.',
			scNested:
				'Vier Gruppen, die zwei Paare bilden. Deine Gruppierung hat vier; stell deine Gruppen auf 2 und mal jedes Paar in einer Farbe. Welche Maße mögen das lieber?',
			scMoons:
				'Zwei ineinandergreifende Monde; deine Gruppierung sind die beiden Monde. Vergleiche sie mit dem geraden Schnitt von K-Means, oder mal diesen Schnitt selbst.',
			unit: 'Einheit',
			k: 'Cluster',
			xAxis: 'Ost',
			yAxis: 'Nord',
			chart:
				'Streudiagramm der Punkte, eingefärbt nach Gruppe, mit einer feinen Linie von jedem Punkt zum Mittelwert seiner Gruppe.',
			point: 'Punkt {n}, Gruppe {g}, bei {x} Ost, {y} Nord',
			centre: 'Mitte von Gruppe {g} bei {x} Ost, {y} Nord: ziehen verschiebt die ganze Gruppe',
			hintYou:
				'Zieh einen Punkt, oder zieh eine umringte Gruppenmitte, um die ganze Gruppe zu verschieben.',
			hintPaint:
				'Wähl eine Farbe, dann klick Punkte an oder fahr mit gedrückter Maustaste über sie, um sie in diese Gruppe zu malen.',
			tool: 'Werkzeug',
			toolPaint: 'Gruppen malen',
			toolMove: 'Punkte verschieben',
			brush: 'Malen mit',
			brushBtn: 'Mit Gruppe {g} malen',
			pointPaint: 'Punkt {n}, Gruppe {g}: Enter malt ihn mit Gruppe {b}',
			beat: 'Du schlägst K-Means bei diesem Maß!',
			needsTwo: '{s}: braucht mindestens zwei Cluster.',
			kTitleYou:
				'Die vier Maße für K-Means mit k = 1…10; die grüne Raute ist deine Gruppierung bei ihrer Gruppenzahl',
			kTitleOneYou:
				'Dieses Maß für K-Means mit k = 1…10; die grüne Raute ist deine Gruppierung bei ihrer Gruppenzahl',
			hintAlgo: 'Zieh einen Punkt: K-Means wird nach jeder Bewegung neu angepasst.',
			hintSil: 'Klick einen Punkt an, um seine Silhouette zu sehen.',
			hintW: 'Klick einen Punkt an, um seinen Anteil an der Inertia zu sehen.',
			legPoints: 'Punkte (Farbe = Gruppe)',
			legCentre: 'Gruppenmitte (ziehen verschiebt die Gruppe)',
			legOwn: 'zur eigenen Gruppe (a)',
			legOther: 'zur nächsten anderen Gruppe (b)',
			yours: 'Deine Gruppierung',
			kmeans: 'K-Means, k = {k}',
			silhouette: 'Silhouette (höher ist besser)',
			inertia: 'Inertia ({u}², niedriger ist besser)',
			show: 'Maß',
			all: 'Alle vier',
			ch: 'Calinski-Harabasz',
			db: 'Davies-Bouldin',
			chBoard: 'Calinski-Harabasz (höher ist besser)',
			dbBoard: 'Davies-Bouldin (niedriger ist besser)',
			legLink: 'Abstand zur Gruppenmitte',
			legMean: 'Gesamtmittel',
			legBetween: 'Gruppenmitte zum Gesamtmittel (B)',
			legSpread: 'Streuung σ um die Mitte',
			legWorst: 'zum schlimmsten Nachbarn',
			pickW: 'Klick einen Punkt an, um seinen Anteil an der Inertia zu sehen.',
			chDetail:
				'Zwischen den Gruppen: B = {b} {u}², der quadrierte Abstand jeder Gruppenmitte zum Gesamtmittel, mal die Größe der Gruppe. Innerhalb der Gruppen: W = {w} {u}², die Inertia.',
			chFormula: 'CH = (B / (k − 1)) / (W / (n − k)) = ({b} / {k1}) / ({w} / {nk}) = {s}',
			dbIntro:
				'Für jede Gruppe: ihre Streuung σ (mittlerer Abstand ihrer Punkte zur Mitte) und ihr schlimmster Nachbar, die Gruppe mit dem größten (σ + σ′) / Abstand der Mitten.',
			dbRow: 'Gruppe {g}: ({s} + {sh}) / {d} = {r} mit Gruppe {h}',
			dbFormula: 'DB = Mittel der {k} schlechtesten Verhältnisse = {s}',
			silChart:
				'Silhouettendiagramm: ein waagrechter Balken pro Punkt, nach Cluster gruppiert und sortiert; die gestrichelte Linie ist der Mittelwert.',
			silTitle: 'Silhouette jedes Punkts ({who})',
			mean: 'Mittel {s}',
			pick: 'Klick einen Punkt (oder einen Balken) an, um zu sehen, wie seine Silhouette entsteht.',
			detail:
				'Punkt {n} ist in Gruppe {g}. Sein mittlerer Abstand zu den {na} anderen Punkten seiner Gruppe ist a = {a} {u}; zu den Punkten von Gruppe {h}, der nächsten anderen Gruppe, ist er b = {b} {u}.',
			detailS: 's = (b − a) / max(a, b) = ({b} − {a}) / {m} = {s}',
			detailAlone:
				'Punkt {n} ist allein in Gruppe {g}, seine Silhouette ist deshalb per Definition 0.',
			detailW:
				'Sein quadrierter Abstand zur Mitte seiner Gruppe trägt {d} {u}² zur Inertia von {w} {u}² bei ({p}).',
			moveTo: 'Punkt {n} in Gruppe',
			moveBtn: 'Punkt {n} in Gruppe {g} verschieben',
			nones: 'braucht zwei Gruppen',
			kTitle: 'Die vier Maße für K-Means mit k = 1…10',
			kTitleOne: 'Dieses Maß für K-Means mit k = 1…10',
			kInertia: 'Inertia ↓',
			kSil: 'Silhouette ↑',
			kCh: 'Calinski-Harabasz ↑',
			kDb: 'Davies-Bouldin ↓',
			kBend: 'Sinkt immer: such den Knick',
			kBest: 'Bevorzugt k = {k}',
			kLabel: '{s} der besten K-Means-Lösung für k von {lo} bis 10; das aktuelle k ist umringt.'
		}
	};

	const lang = $derived(currentLang());
	const L = $derived(text[lang]);
	const fill = (s: string, vars: Record<string, string | number>) =>
		s.replace(/\{(\w+)\}/g, (_, key) => String(vars[key]));

	let example = $state<ScoreLayoutId>('clear');
	const layout = $derived(scoreLayouts[example]);
	/** Number of groups in the preset. */
	const G = $derived(Math.max(...layout.groups) + 1);
	let points = $state<Point[]>(scoreLayouts.clear.points.map((p) => ({ ...p })));
	let groups = $state<number[]>(scoreLayouts.clear.groups.slice());
	let tool = $state<'paint' | 'move'>('paint');
	let brush = $state(0);
	let mode = $state<'manual' | 'model'>('manual');
	let k = $state(3);
	let unit = $state<'km' | 'm'>('km');
	let selected = $state<number | null>(null);
	type Score = 'all' | 'inertia' | 'sil' | 'ch' | 'db';
	let score = $state<Score>('all');
	const has = (s: Score) => score === 'all' || score === s;

	function reset() {
		points = layout.points.map((p) => ({ ...p }));
		groups = layout.groups.slice();
		brush = 0;
		k = G;
		selected = null;
	}
	function setExample(next: ScoreLayoutId) {
		if (next === example) return;
		example = next;
		reset();
	}

	const f = $derived(unit === 'm' ? 1000 : 1);
	const X = $derived(points.map((p) => [p.x * f, p.y * f]));
	const XKm = $derived(points.map((p) => [p.x, p.y]));

	/** Best K-Means fit for k = 1…10, with the four scores. */
	const fits = $derived(
		Array.from({ length: K_MAX }, (_, i) => {
			const fit = fitKMeans(X, i + 1, FIT);
			const one = i === 0;
			return {
				k: i + 1,
				labels: fit.labels,
				inertia: fit.inertia,
				sil: one ? NaN : silhouette(X, fit.labels),
				ch: one ? NaN : calinskiHarabasz(X, fit.labels),
				db: one ? NaN : daviesBouldin(X, fit.labels)
			};
		})
	);
	/** Groups that hold at least one point: the k of your grouping. */
	const yourK = $derived(clusterIds(groups).length);
	/** One number of clusters for both: the colours you paint with and K-Means' k. */
	const kmK = $derived(k);
	const nGroups = $derived(k);
	const km = $derived(fits[kmK - 1]);
	/** K-Means labels renumbered to agree with your groups, so the colours stay put. */
	const kmLabels = $derived.by(() => {
		const matched = matchLabels(groups, km.labels);
		// Number the clusters 1…k in the order of the matched groups (no gaps such as 1 and 3)
		const used = clusterIds(matched).sort((a, b) => a - b);
		return matched.map((l) => used.indexOf(l));
	});

	/** Your groups numbered 0…k−1 without gaps (for Python). */
	const compactGroups = $derived.by(() => {
		const ids = clusterIds(groups).sort((a, b) => a - b);
		return groups.map((g) => ids.indexOf(g));
	});
	const finite = (v: number) => (Number.isFinite(v) ? v : 0);
	const yours = $derived({
		inertia: withinSS(X, groups),
		sil: yourK < 2 ? NaN : silhouette(X, groups),
		ch: yourK < 2 ? NaN : calinskiHarabasz(X, groups),
		db: yourK < 2 ? NaN : daviesBouldin(X, groups)
	});
	/** Strictly better than K-Means (beyond rounding): possible for the silhouette and Davies–Bouldin. */
	/** Silhouette, CH and DB need two clusters on both sides. */
	const two = $derived(yourK >= 2 && k >= 2);
	const beats = $derived({
		sil: two && yours.sil > km.sil + 0.005,
		db: two && yours.db < km.db - 0.005
	});

	const shown = $derived(mode === 'manual' ? groups : kmLabels);
	const parts = $derived(silhouetteParts(X, shown));
	const centres = $derived(clusterMeans(XKm, shown));
	const shownInertia = $derived(mode === 'manual' ? yours.inertia : km.inertia);
	const chParts = $derived(calinskiHarabaszParts(X, shown));
	const dbParts = $derived(daviesBouldinParts(X, shown));

	/** Your group centres as handles (manual mode): dragging one moves its whole group. */
	const handleIds = $derived(clusterIds(groups).sort((a, b) => a - b));
	const handles = $derived(
		handleIds.map((g) => {
			const [x, y] = centres.get(g)!;
			return { x, y };
		})
	);
	function setHandles(next: Point[]) {
		const j = next.findIndex((p, i) => p.x !== handles[i].x || p.y !== handles[i].y);
		if (j < 0) return;
		const g = handleIds[j];
		const members = points.filter((_, i) => groups[i] === g);
		const xs = members.map((p) => p.x);
		const ys = members.map((p) => p.y);
		// Move the group rigidly, but keep every member inside the map
		const clamp = (d: number, lo: number, hi: number) => Math.min(Math.max(d, lo), hi);
		const dx = clamp(
			Number((next[j].x - handles[j].x).toFixed(2)),
			XB[0] - Math.min(...xs),
			XB[1] - Math.max(...xs)
		);
		const dy = clamp(
			Number((next[j].y - handles[j].y).toFixed(2)),
			YB[0] - Math.min(...ys),
			YB[1] - Math.max(...ys)
		);
		points = points.map((p, i) =>
			groups[i] === g ? { x: Number((p.x + dx).toFixed(2)), y: Number((p.y + dy).toFixed(2)) } : p
		);
	}
	function setPoints(next: Point[]) {
		points = next.map((p) => ({ x: Number(p.x.toFixed(2)), y: Number(p.y.toFixed(2)) }));
	}
	function moveTo(g: number) {
		if (selected === null) return;
		paint(selected, g);
	}
	function paint(i: number, g = brush) {
		if (groups[i] !== g) groups = groups.map((old, j) => (j === i ? g : old));
	}
	/** Fewer clusters: the points of a removed colour join the nearest remaining group centre. */
	function setK(n: number) {
		if (n === k) return;
		if (n < k) {
			const cs = clusterMeans(XKm, groups);
			const keep = [...cs.keys()].filter((g) => g < n);
			groups = groups.map((g, i) => {
				if (g < n) return g;
				if (!keep.length) return 0;
				const d = (c: number) => {
					const [cx, cy] = cs.get(c)!;
					return (XKm[i][0] - cx) ** 2 + (XKm[i][1] - cy) ** 2;
				};
				return keep.reduce((b, c) => (d(c) < d(b) ? c : b));
			});
		}
		brush = n > k ? n - 1 : Math.min(brush, n - 1);
		k = n;
	}

	/** Paint tool: pressing and dragging paints every point the pointer passes within a few pixels. */
	let paintArea = $state<SVGRectElement>();
	let painting = false;
	type Scale = (v: number) => number;
	function paintAt(e: PointerEvent, x: Scale, y: Scale, w: number, h: number) {
		const box = paintArea!.getBoundingClientRect();
		const px = ((e.clientX - box.left) / box.width) * w;
		const py = ((e.clientY - box.top) / box.height) * h;
		let best = -1;
		let bestD = 12 ** 2;
		points.forEach((p, i) => {
			const d = (x(p.x) - px) ** 2 + (y(p.y) - py) ** 2;
			if (d < bestD) [best, bestD] = [i, d];
		});
		if (best < 0) return;
		paint(best);
		selected = best;
	}

	const toolOptions = $derived([
		{ value: 'paint' as const, label: L.toolPaint },
		{ value: 'move' as const, label: L.toolMove }
	]);
	const modeOptions = $derived([
		{ value: 'manual' as const, label: t(lang, 'fit.manual') },
		{ value: 'model' as const, label: t(lang, 'fit.model') }
	]);
	const exampleOptions = $derived([
		{ value: 'clear' as const, label: L.exClear },
		{ value: 'close' as const, label: L.exClose },
		{ value: 'outlier' as const, label: L.exOutlier },
		{ value: 'nested' as const, label: L.exNested },
		{ value: 'moons' as const, label: L.exMoons }
	]);
	const scenario = $derived(
		{
			clear: L.scClear,
			close: L.scClose,
			outlier: L.scOutlier,
			nested: L.scNested,
			moons: L.scMoons
		}[example]
	);
	const scoreOptions = $derived([
		{ value: 'all' as const, label: L.all },
		{ value: 'inertia' as const, label: 'Inertia' },
		{ value: 'sil' as const, label: 'Silhouette' },
		{ value: 'ch' as const, label: L.ch },
		{ value: 'db' as const, label: L.db }
	]);
	const unitOptions = [
		{ value: 'km' as const, label: 'km' },
		{ value: 'm' as const, label: 'm' }
	];

	const num = (v: number, d = 2) => (Number.isFinite(v) ? fmt(lang, v, d) : '–');
	/** Distances in metres get no decimals, km two. */
	const dd = $derived(unit === 'm' ? 0 : 2);
	const fmtW = (v: number) => fmt(lang, v, unit === 'm' ? 0 : 1);
	const kmLabel = $derived(fill(L.kmeans, { k: kmK }));

	const sel = $derived(selected !== null && selected < points.length ? selected : null);
	const detail = $derived.by(() => {
		if (sel === null) return null;
		const p = parts[sel];
		const g = shown[sel];
		const own = shown.filter((l) => l === g).length - 1;
		const c = clusterMeans(X, shown).get(g)!;
		const d2 = (X[sel][0] - c[0]) ** 2 + (X[sel][1] - c[1]) ** 2;
		const vars = {
			n: sel + 1,
			g: g + 1,
			na: own,
			a: num(p.a, dd),
			b: num(p.b, dd),
			m: num(Math.max(p.a, p.b), dd),
			s: num(p.s),
			h: p.nearest + 1,
			u: unit
		};
		return {
			text: own === 0 ? fill(L.detailAlone, vars) : fill(L.detail, vars),
			formula: own === 0 ? '' : fill(L.detailS, vars),
			inertia: fill(L.detailW, {
				d: fmtW(d2),
				w: fmtW(shownInertia),
				u: unit,
				p: new Intl.NumberFormat(lang, { style: 'percent', maximumFractionDigits: 0 }).format(
					shownInertia > 0 ? d2 / shownInertia : 0
				)
			})
		};
	});

	const kScoresAll = $derived<KScore[]>([
		{
			title: `${L.kInertia} (${unit}²)`,
			label: fill(L.kLabel, { s: 'Inertia', lo: 1 }),
			yours: yours.inertia,
			values: fits.map((r) => ({ k: r.k, v: r.inertia })),
			best: null,
			note: () => L.kBend,
			digits: unit === 'm' ? 0 : 0
		},
		{
			title: L.kSil,
			label: fill(L.kLabel, { s: 'Silhouette', lo: 2 }),
			yours: yours.sil,
			values: fits.map((r) => ({ k: r.k, v: r.sil })),
			best: 'max',
			note: (b) => fill(L.kBest, { k: b ?? '–' }),
			digits: 1
		},
		{
			title: L.kCh,
			label: fill(L.kLabel, { s: L.ch, lo: 2 }),
			yours: yours.ch,
			values: fits.map((r) => ({ k: r.k, v: r.ch })),
			best: 'max',
			note: (b) => fill(L.kBest, { k: b ?? '–' }),
			digits: 0
		},
		{
			title: L.kDb,
			label: fill(L.kLabel, { s: L.db, lo: 2 }),
			yours: yours.db,
			values: fits.map((r) => ({ k: r.k, v: r.db })),
			best: 'min',
			note: (b) => fill(L.kBest, { k: b ?? '–' }),
			digits: 1
		}
	]);
	const kScores = $derived(
		score === 'all'
			? kScoresAll
			: kScoresAll.filter((_, i) => ['inertia', 'sil', 'ch', 'db'][i] === score)
	);

	const chText = $derived({
		text: fill(L.chDetail, { b: fmtW(chParts.between), w: fmtW(chParts.within), u: unit }),
		formula: fill(L.chFormula, {
			b: fmtW(chParts.between),
			w: fmtW(chParts.within),
			k1: chParts.k - 1,
			nk: chParts.n - chParts.k,
			s: num(chParts.score, 1)
		})
	});
	const dbRows = $derived(
		dbParts.clusters
			.filter((c) => c.worst >= 0)
			.sort((a, b) => a.id - b.id)
			.map((c) => {
				const o = dbParts.clusters.find((d) => d.id === c.worst)!;
				const [a, b] = [clusterMeans(X, shown).get(c.id)!, clusterMeans(X, shown).get(c.worst)!];
				return {
					id: c.id,
					text: fill(L.dbRow, {
						g: c.id + 1,
						h: c.worst + 1,
						s: num(c.spread, dd),
						sh: num(o.spread, dd),
						d: num(Math.hypot(a[0] - b[0], a[1] - b[1]), dd),
						r: num(c.ratio)
					})
				};
			})
	);

	const showLinks = $derived(has('inertia') || score === 'ch');
	const showSpokes = $derived(sel !== null && has('sil'));
	const legendItems = $derived([
		{ label: L.legPoints, color: 'var(--series-1)', kind: 'dot' as const },
		...(mode === 'manual' && tool === 'move'
			? [{ label: L.legCentre, color: 'var(--ink)', kind: 'ring' as const }]
			: []),
		...(showLinks ? [{ label: L.legLink, color: 'var(--ink-2)' }] : []),
		...(showSpokes
			? [
					{ label: L.legOwn, color: 'var(--ink-2)' },
					{ label: L.legOther, color: 'var(--ink-2)', dashed: true }
				]
			: []),
		...(score === 'ch'
			? [
					{ label: L.legBetween, color: 'var(--ink)' },
					{ label: L.legMean, color: 'var(--ink)', kind: 'swatch' as const }
				]
			: []),
		...(score === 'db'
			? [
					{ label: L.legSpread, color: 'var(--ink-2)', kind: 'ring' as const },
					{ label: L.legWorst, color: 'var(--ink)', dashed: true }
				]
			: [])
	]);
	const tickFmt = $derived((v: number) => (v * f).toLocaleString(lang));

	let boxWidth = $state(0);
	/** Margins of the map; its plotting area is a square of side `side`, so a km is as long on both axes. */
	const MAP_MARGIN = { top: 16, right: 16, bottom: 44, left: 52 };
	const side = $derived(Math.max(0, Math.min(boxWidth - MAP_MARGIN.left - MAP_MARGIN.right, 420)));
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
		<p class="note scenario">{scenario}</p>
	</div>
	<div class="field">
		<span class="label">{L.show}</span>
		<SegmentedControl label={L.show} options={scoreOptions} bind:value={score} />
	</div>
	<div class="controls">
		<div class="field">
			<span class="label">{t(lang, 'fit.mode')}</span>
			<SegmentedControl label={t(lang, 'fit.mode')} options={modeOptions} bind:value={mode} />
		</div>
		<Slider
			label={L.k}
			bind:value={() => k, setK}
			min={1}
			max={K_MAX}
			step={1}
			format={(v) => String(v)}
		/>
		<div class="field">
			<span class="label">{L.unit}</span>
			<SegmentedControl label={L.unit} options={unitOptions} bind:value={unit} />
		</div>
	</div>
	<div class="buttons">
		{#if mode === 'manual'}
			<div class="field inline">
				<span class="label">{L.tool}</span>
				<SegmentedControl label={L.tool} options={toolOptions} bind:value={tool} />
			</div>
		{/if}
		{#if mode === 'manual' && tool === 'paint'}
			<div class="move" role="group" aria-label={L.brush}>
				<span class="label">{L.brush}</span>
				{#each Array.from({ length: nGroups }, (_, g) => g) as g (g)}
					<button
						type="button"
						class="swatch"
						aria-pressed={brush === g}
						aria-label={fill(L.brushBtn, { g: g + 1 })}
						style="--c: {color(g)}"
						onclick={() => (brush = g)}>{g + 1}</button
					>
				{/each}
			</div>
		{/if}
		<Button onclick={reset}>{t(lang, 'controls.reset')}</Button>
	</div>

	<div class="main">
		<div class="plot" bind:clientWidth={boxWidth}>
			<div class="square" style:width="{side + MAP_MARGIN.left + MAP_MARGIN.right}px">
				<Chart
					label={L.chart}
					height={side + MAP_MARGIN.top + MAP_MARGIN.bottom}
					margin={MAP_MARGIN}
				>
					{#snippet children({ innerWidth, innerHeight })}
						{@const x = scaleLinear().domain(XB).range([0, innerWidth])}
						{@const y = scaleLinear().domain(YB).range([innerHeight, 0])}
						<AxisY scale={y} {innerWidth} label="{unit} {L.yAxis}" grid format={tickFmt} />
						<AxisX scale={x} {innerHeight} label="{unit} {L.xAxis}" ticks={5} format={tickFmt} />
						{#if score === 'db'}
							{#each dbParts.clusters as c (c.id)}
								{@const m = centres.get(c.id)!}
								<ellipse
									class="spread"
									cx={x(m[0])}
									cy={y(m[1])}
									rx={Math.abs(x(c.spread / f) - x(0))}
									ry={Math.abs(y(c.spread / f) - y(0))}
									style="--c: {color(c.id)}"
								/>
								{#if c.worst >= 0}
									{@const o = centres.get(c.worst)!}
									<line class="worst" x1={x(m[0])} y1={y(m[1])} x2={x(o[0])} y2={y(o[1])} />
								{/if}
							{/each}
						{/if}
						{#if score === 'ch'}
							{@const mu = chParts.mean.map((v) => v / f)}
							{#each [...centres] as [g, c] (g)}
								<line
									class="between"
									x1={x(c[0])}
									y1={y(c[1])}
									x2={x(mu[0])}
									y2={y(mu[1])}
									stroke-width={1 + Math.sqrt(shown.filter((l) => l === g).length)}
									style="--c: {color(g)}"
								/>
							{/each}
							<rect class="overall" x={x(mu[0]) - 6} y={y(mu[1]) - 6} width="12" height="12" />
						{/if}
						{#each showLinks ? points : [] as p, i (i)}
							{@const c = centres.get(shown[i])!}
							<line
								class="link"
								class:sel={i === sel && score === 'inertia'}
								x1={x(p.x)}
								y1={y(p.y)}
								x2={x(c[0])}
								y2={y(c[1])}
								style="--c: {color(shown[i])}"
							/>
						{/each}
						{#if showSpokes && sel !== null}
							{@const s = points[sel]}
							{#each points as p, i (i)}
								{#if i !== sel && (shown[i] === shown[sel] || shown[i] === parts[sel].nearest)}
									<line
										class="spoke"
										class:other={shown[i] !== shown[sel]}
										x1={x(s.x)}
										y1={y(s.y)}
										x2={x(p.x)}
										y2={y(p.y)}
										style="--c: {color(shown[i])}"
									/>
								{/if}
							{/each}
						{/if}
						{#each points as p, i (i)}
							<circle class="pt" cx={x(p.x)} cy={y(p.y)} r="5.5" style="--c: {color(shown[i])}" />
						{/each}
						{#if sel !== null}
							<circle class="selring" cx={x(points[sel].x)} cy={y(points[sel].y)} r="10" />
						{/if}
						{#if mode === 'manual' && tool === 'paint'}
							<!-- no centres while painting: the group centres move as you paint -->
						{:else if mode === 'manual'}
							{#each handles as h, j (handleIds[j])}
								<circle
									class="centre"
									cx={x(h.x)}
									cy={y(h.y)}
									r="11"
									style="--c: {color(handleIds[j])}"
								/>
							{/each}
						{:else}
							{#each [...centres] as [g, c] (g)}
								<path
									class="cross"
									d="M{x(c[0]) - 6},{y(c[1])}h12M{x(c[0])},{y(c[1]) - 6}v12"
									style="--c: {color(g)}"
								/>
							{/each}
						{/if}
						{#if mode === 'manual' && tool === 'paint'}
							<g class="hits">
								{#each points as p, i (i)}
									<circle
										cx={x(p.x)}
										cy={y(p.y)}
										r="7"
										fill="transparent"
										tabindex="0"
										role="button"
										aria-label={fill(L.pointPaint, {
											n: i + 1,
											g: groups[i] + 1,
											b: brush + 1
										})}
										onfocus={() => (selected = i)}
										onkeydown={(e) => {
											if (e.key !== 'Enter' && e.key !== ' ') return;
											e.preventDefault();
											paint(i);
										}}
									/>
								{/each}
							</g>
							<rect
								bind:this={paintArea}
								class="brush"
								width={innerWidth}
								height={innerHeight}
								fill="transparent"
								role="presentation"
								onpointerdown={(e) => {
									try {
										paintArea?.setPointerCapture(e.pointerId);
									} catch {
										// Synthetic pointers can't be captured; painting still works.
									}
									painting = true;
									paintAt(e, x, y, innerWidth, innerHeight);
								}}
								onpointermove={(e) => {
									if (painting) paintAt(e, x, y, innerWidth, innerHeight);
								}}
								onpointerup={() => (painting = false)}
								onpointercancel={() => (painting = false)}
							/>
						{:else}
							<g class="hits">
								<DraggablePoints
									bind:points={() => points, setPoints}
									xScale={x}
									yScale={y}
									{innerWidth}
									{innerHeight}
									stepX={0.05}
									stepY={0.05}
									radius={7}
									color="transparent"
									onactivate={(i) => (selected = i)}
									describe={(p) => {
										const i = points.indexOf(p);
										return fill(L.point, {
											n: i + 1,
											g: shown[i] + 1,
											x: fmt(lang, p.x * f, dd),
											y: fmt(lang, p.y * f, dd)
										});
									}}
								/>
							</g>
						{/if}
						{#if mode === 'manual' && tool === 'move'}
							<DraggablePoints
								bind:points={() => handles, setHandles}
								xScale={x}
								yScale={y}
								{innerWidth}
								{innerHeight}
								radius={6}
								color="var(--ink)"
								describe={(p) =>
									fill(L.centre, {
										g: handleIds[handles.indexOf(p)] + 1,
										x: fmt(lang, p.x * f, dd),
										y: fmt(lang, p.y * f, dd)
									})}
							/>
						{/if}
					{/snippet}
				</Chart>
			</div>
			<p class="hint">
				{mode === 'model' ? L.hintAlgo : tool === 'paint' ? L.hintPaint : L.hintYou}
				{has('sil') ? L.hintSil : score === 'inertia' ? L.hintW : ''}
			</p>
			<Legend items={legendItems} />
		</div>

		<div class="readout">
			{#if has('inertia')}
				<Scoreboard
					metric={fill(L.inertia, { u: unit })}
					yoursLabel={L.yours}
					yours={yours.inertia}
					best={km.inertia}
					bestLabel={kmLabel}
					matchedText=""
					showGap={false}
					format={fmtW}
				/>
			{/if}
			{#if !two && score !== 'inertia'}
				<p class="note">
					{fill(L.needsTwo, {
						s:
							score === 'all'
								? `Silhouette, ${L.ch}, ${L.db}`
								: scoreOptions.find((o) => o.value === score)!.label
					})}
				</p>
			{/if}
			{#if has('sil') && two}
				<Scoreboard
					metric={L.silhouette}
					yoursLabel={L.yours}
					yours={finite(yours.sil)}
					best={finite(km.sil)}
					bestLabel={kmLabel}
					higherIsBetter
					matchedText={beats.sil ? L.beat : ''}
					showGap={false}
					format={(v) => fmt(lang, v, 2)}
				/>
			{/if}
			{#if has('ch') && two}
				<Scoreboard
					metric={L.chBoard}
					yoursLabel={L.yours}
					yours={finite(yours.ch)}
					best={finite(km.ch)}
					bestLabel={kmLabel}
					higherIsBetter
					matchedText=""
					showGap={false}
					format={(v) => fmt(lang, v, 1)}
				/>
			{/if}
			{#if has('db') && two}
				<Scoreboard
					metric={L.dbBoard}
					yoursLabel={L.yours}
					yours={finite(yours.db)}
					best={finite(km.db)}
					bestLabel={kmLabel}
					matchedText={beats.db ? L.beat : ''}
					showGap={false}
					format={(v) => fmt(lang, v, 2)}
				/>
			{/if}
		</div>
	</div>

	<div class="lower" class:single={!has('sil')}>
		{#if has('sil')}
			<div class="silbox">
				<p class="sub">{fill(L.silTitle, { who: mode === 'manual' ? L.yours : kmLabel })}</p>
				{#if parts.every((p) => Number.isFinite(p.s))}
					<SilhouettePlot
						values={parts.map((p) => p.s)}
						labels={shown}
						{color}
						selected={sel}
						onselect={(i) => (selected = i)}
						label={L.silChart}
						meanLabel={fill(L.mean, {
							s: fmt(lang, parts.reduce((t, p) => t + p.s, 0) / parts.length, 2)
						})}
					/>
				{:else}
					<p class="note">{L.nones}</p>
				{/if}
			</div>
		{/if}
		<div class="detail" role="status">
			{#if score === 'ch'}
				{#if Number.isFinite(chParts.score)}
					<p>{chText.text}</p>
					<p class="formula tabular">{chText.formula}</p>
				{:else}
					<p class="note">{L.nones}</p>
				{/if}
			{:else if score === 'db'}
				{#if Number.isFinite(dbParts.score)}
					<p>{L.dbIntro}</p>
					<ul class="rows tabular">
						{#each dbRows as r (r.id)}
							<li style="--c: {color(r.id)}">{r.text}</li>
						{/each}
					</ul>
					<p class="formula tabular">
						{fill(L.dbFormula, { k: dbRows.length, s: num(dbParts.score) })}
					</p>
				{:else}
					<p class="note">{L.nones}</p>
				{/if}
			{:else if detail}
				{#if has('sil')}
					<p>{detail.text}</p>
					{#if detail.formula}<p class="formula tabular">{detail.formula}</p>{/if}
				{/if}
				<p class={has('sil') ? 'note' : ''}>{detail.inertia}</p>
			{:else}
				<p class="note">{score === 'inertia' ? L.pickW : L.pick}</p>
			{/if}
			{#if mode === 'manual' && sel !== null}
				<div class="move" role="group" aria-label={fill(L.moveTo, { n: sel + 1 })}>
					<span class="label">{fill(L.moveTo, { n: sel + 1 })}</span>
					{#each Array.from({ length: nGroups }, (_, g) => g) as g (g)}
						<button
							type="button"
							class="swatch"
							aria-pressed={groups[sel] === g}
							aria-label={fill(L.moveBtn, { n: sel + 1, g: g + 1 })}
							style="--c: {color(g)}"
							onclick={() => moveTo(g)}>{g + 1}</button
						>
					{/each}
				</div>
			{/if}
		</div>
	</div>

	<div class="kscores">
		<p class="sub">
			{mode === 'manual'
				? score === 'all'
					? L.kTitleYou
					: L.kTitleOneYou
				: score === 'all'
					? L.kTitle
					: L.kTitleOne}
		</p>
		<KScores scores={kScores} k={kmK} yoursK={mode === 'manual' ? yourK : null} />
	</div>
</div>

<PythonPanel code={python({ points, groups: compactGroups, k: kmK, unit })} />

<style>
	.sim {
		container-type: inline-size;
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
		grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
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
	.field.inline {
		display: flex;
		align-items: center;
		gap: 0.5rem;
	}
	.buttons {
		display: flex;
		flex-wrap: wrap;
		align-items: center;
		gap: 0.4rem 1.25rem;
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
	.hint {
		margin: 0.25rem 0 0.5rem;
		font-size: 0.85rem;
		color: var(--ink-2);
	}
	.link {
		stroke: var(--c);
		stroke-opacity: 0.25;
		stroke-width: 1;
	}
	.link.sel {
		stroke-opacity: 1;
		stroke-width: 3;
	}
	.spoke {
		stroke: var(--c);
		stroke-opacity: 0.8;
		stroke-width: 1.2;
	}
	.spoke.other {
		stroke-dasharray: 4 3;
	}
	.pt {
		fill: var(--c);
		stroke: var(--surface);
		stroke-width: 1.2;
	}
	/* The draggable points are invisible hit areas over the coloured dots: outline only on focus */
	.hits :global(circle) {
		stroke: transparent;
	}
	.hits :global(circle:is(:hover, :focus-visible, .dragging)) {
		stroke: var(--ink);
	}
	.brush {
		cursor: crosshair;
		touch-action: none;
	}
	.selring {
		fill: none;
		stroke: var(--ink);
		stroke-width: 2;
		pointer-events: none;
	}
	.centre {
		fill: none;
		stroke: var(--c);
		stroke-width: 4;
		pointer-events: none;
	}
	.cross {
		stroke: var(--ink);
		stroke-width: 3;
		pointer-events: none;
	}
	.readout {
		background: var(--surface-2);
		border-radius: 8px;
		padding: 0.8rem 1rem;
		display: grid;
		gap: 0.75rem;
	}
	.lower {
		display: grid;
		grid-template-columns: minmax(0, 1.5fr) minmax(220px, 1fr);
		gap: 1rem 1.5rem;
		align-items: start;
	}
	.lower.single {
		grid-template-columns: minmax(0, 1fr);
	}
	.spread {
		fill: color-mix(in srgb, var(--c) 12%, transparent);
		stroke: var(--c);
		stroke-width: 1.5;
		stroke-dasharray: 5 3;
	}
	.worst {
		stroke: var(--ink);
		stroke-width: 1.5;
		stroke-dasharray: 6 4;
	}
	.between {
		stroke: var(--c);
		stroke-opacity: 0.8;
	}
	.overall {
		fill: var(--ink);
		stroke: var(--surface);
		stroke-width: 1.5;
	}
	.rows {
		margin: 0;
		padding: 0;
		list-style: none;
		display: grid;
		gap: 0.2rem;
	}
	.rows li {
		border-left: 4px solid var(--c);
		padding-left: 0.5rem;
	}
	.silbox {
		min-width: 0;
	}
	.sub {
		margin: 0 0 0.25rem;
		font-weight: 600;
		font-size: 0.9rem;
	}
	.detail {
		background: var(--surface-2);
		border-radius: 8px;
		padding: 0.8rem 1rem;
		display: grid;
		gap: 0.5rem;
		font-size: 0.9rem;
	}
	.detail p {
		margin: 0;
	}
	.formula {
		font-weight: 600;
	}
	.move {
		display: flex;
		flex-wrap: wrap;
		align-items: center;
		gap: 0.35rem;
	}
	.swatch {
		min-width: 2rem;
		height: 2rem;
		border-radius: 999px;
		border: 3px solid var(--c);
		background: var(--surface);
		color: var(--ink);
		font-weight: 700;
		cursor: pointer;
	}
	.swatch[aria-pressed='true'] {
		background: color-mix(in srgb, var(--c) 30%, var(--surface));
		outline: 2px solid var(--ink);
	}
	.note {
		font-size: 0.85rem;
		color: var(--ink-2);
		margin: 0;
	}
	/* Stack when the panel (not the window) is too narrow for a usable square map beside the scores */
	@container (max-width: 680px) {
		.main,
		.lower {
			grid-template-columns: minmax(0, 1fr);
		}
	}
</style>

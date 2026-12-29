/**
 * Histogram gradient boosting for regression (squared error), as in scikit-learn's
 * `HistGradientBoostingRegressor`, including its native categorical splits.
 *
 * What is reproduced:
 * - binning: a numerical feature with at most `maxBins` distinct values gets one bin per value
 *   (thresholds at the midpoints); a categorical feature gets one bin per known category;
 * - gradients `raw − y` rounded to float32, constant hessians 1, start at the mean of y;
 * - leaf-wise growth: the leaf with the largest gain is split next, until `maxLeafNodes`
 *   leaves exist or no split is left; children with fewer than 2 · `minSamplesLeaf` samples
 *   become leaves; leaf value −G / (H + λ) times the learning rate;
 * - numerical splits scan the bins left to right; categorical splits sort the categories by
 *   G / (H + 10), drop categories with fewer than 10 samples (they always go right), and scan
 *   the sorted list from both ends up to its middle.
 *
 * Not reproduced: missing values, quantile binning (more than `maxBins` distinct values),
 * sample weights, early stopping (scikit-learn turns it off below 10 000 samples).
 */

export interface HgbOptions {
	maxIter?: number;
	learningRate?: number;
	maxLeafNodes?: number;
	minSamplesLeaf?: number;
	l2Regularization?: number;
	maxBins?: number;
	/** One flag per column. A categorical column holds non-negative integer codes. */
	categorical?: boolean[];
}

export interface HgbNode {
	n: number;
	/** Leaf value (already multiplied by the learning rate). */
	value: number;
	gain?: number;
	feature?: number;
	/** Numerical split: raw value ≤ threshold goes left. */
	threshold?: number;
	/** Categorical split: these raw categories go left, all others right. */
	leftCats?: number[];
	left?: HgbNode;
	right?: HgbNode;
}

export interface HgbModel {
	baseline: number;
	learningRate: number;
	trees: HgbNode[];
}

/** Below this support a category takes no part in the sort and always goes right (scikit-learn's MIN_CAT_SUPPORT). */
export const MIN_CAT_SUPPORT = 10;

interface Binned {
	/** bins[j][i]: bin of sample i in column j. */
	bins: Uint16Array[];
	/** Numerical: midpoints between distinct values. Categorical: raw category of each bin. */
	edges: number[][];
	nBins: number[];
}

function binColumns(X: ArrayLike<number>[], categorical: boolean[], maxBins: number): Binned {
	const n = X.length;
	const p = X[0].length;
	const bins: Uint16Array[] = [];
	const edges: number[][] = [];
	const nBins: number[] = [];
	for (let j = 0; j < p; j++) {
		const distinct = [...new Set(Array.from({ length: n }, (_, i) => X[i][j]))].sort(
			(a, b) => a - b
		);
		const col = new Uint16Array(n);
		if (categorical[j]) {
			const index = new Map(distinct.map((c, b) => [c, b]));
			for (let i = 0; i < n; i++) col[i] = index.get(X[i][j])!;
			edges.push(distinct);
		} else {
			if (distinct.length > maxBins)
				throw new Error(`hgb: column ${j} has more than ${maxBins} distinct values`);
			const mids = distinct.slice(1).map((v, b) => (distinct[b] + v) / 2);
			for (let i = 0; i < n; i++) {
				const x = X[i][j];
				let b = 0;
				while (b < mids.length && x > mids[b]) b++;
				col[i] = b;
			}
			edges.push(mids);
		}
		bins.push(col);
		nBins.push(distinct.length);
	}
	return { bins, edges, nBins };
}

interface Hist {
	g: Float64Array;
	count: Uint32Array;
}

function histogram(bins: Uint16Array, nBins: number, idx: number[], grad: Float32Array): Hist {
	const g = new Float64Array(nBins);
	const count = new Uint32Array(nBins);
	for (const i of idx) {
		g[bins[i]] += grad[i];
		count[bins[i]]++;
	}
	return { g, count };
}

const nodeValue = (G: number, H: number, l2: number) => -G / (H + l2);

interface Split {
	gain: number;
	feature: number;
	/** Numerical: last bin that goes left. */
	bin?: number;
	/** Categorical: bins that go left. */
	leftBins?: number[];
	gLeft: number;
	nLeft: number;
}

/** One cut position of a categorical scan, for the animation. */
export interface CategoryCut {
	direction: 1 | -1;
	/** Bins (= category indices in `edges`) that go left at this cut. */
	left: number[];
	/** Gain, or null if a side has fewer than `minSamplesLeaf` samples. */
	gain: number | null;
}

export interface CategoryScan {
	/** Categories that take part, sorted by G / (H + 10), each with its sums. */
	sorted: { bin: number; value: number; g: number; n: number }[];
	/** Categories with too little support; they always go right. */
	lowSupport: number[];
	cuts: CategoryCut[];
	/** Index into `cuts` of the best one, or -1. */
	best: number;
}

/**
 * The categorical split search of one node, cut by cut. `g` and `count` are the node's sums
 * per category bin; `value` is the node's current value (0 at the root, as in scikit-learn).
 */
export function scanCategories(
	g: ArrayLike<number>,
	count: ArrayLike<number>,
	{
		minSamplesLeaf = 20,
		l2Regularization = 0,
		value
	}: { minSamplesLeaf?: number; l2Regularization?: number; value?: number } = {}
): CategoryScan {
	const l2 = l2Regularization;
	let G = 0;
	let N = 0;
	for (let b = 0; b < g.length; b++) {
		G += g[b];
		N += count[b];
	}
	const nodeVal = value ?? nodeValue(G, N, l2);
	const lossNode = G * nodeVal;
	const sorted: CategoryScan['sorted'] = [];
	const lowSupport: number[] = [];
	for (let b = 0; b < g.length; b++) {
		if (count[b] >= MIN_CAT_SUPPORT)
			sorted.push({ bin: b, value: g[b] / (count[b] + MIN_CAT_SUPPORT), g: g[b], n: count[b] });
		else if (count[b] > 0) lowSupport.push(b);
	}
	// qsort with a comparator that never returns 0; ties do not occur with real-valued targets
	sorted.sort((a, b) => a.value - b.value);
	const cuts: CategoryCut[] = [];
	let best = -1;
	let bestGain = -1;
	const m = sorted.length;
	if (m <= 1) return { sorted, lowSupport, cuts, best };
	for (const direction of [1, -1] as const) {
		const middle = direction === 1 ? Math.floor((m + 1) / 2) : Math.floor((m + 1) / 2) - 1;
		let gL = 0;
		let nL = 0;
		const left: number[] = [];
		for (let i = 0; i < middle; i++) {
			const c = sorted[direction === 1 ? i : m - 1 - i];
			gL += c.g;
			nL += c.n;
			left.push(c.bin);
			const nR = N - nL;
			if (nL < minSamplesLeaf) {
				cuts.push({ direction, left: [...left], gain: null });
				continue;
			}
			if (nR < minSamplesLeaf) {
				cuts.push({ direction, left: [...left], gain: null });
				break;
			}
			const gR = G - gL;
			const gain = lossNode - gL * nodeValue(gL, nL, l2) - gR * nodeValue(gR, nR, l2);
			cuts.push({ direction, left: [...left], gain });
			if (gain > bestGain && gain > 0) {
				bestGain = gain;
				best = cuts.length - 1;
			}
		}
	}
	return { sorted, lowSupport, cuts, best };
}

function bestSplit(
	data: Binned,
	categorical: boolean[],
	hists: Hist[],
	G: number,
	N: number,
	value: number,
	minSamplesLeaf: number,
	l2: number
): Split {
	const lossNode = G * value;
	let best: Split = { gain: -1, feature: 0, gLeft: 0, nLeft: 0 };
	for (let j = 0; j < hists.length; j++) {
		const { g, count } = hists[j];
		let cand: Split = { gain: -1, feature: j, gLeft: 0, nLeft: 0 };
		if (categorical[j]) {
			const scan = scanCategories(g, count, { minSamplesLeaf, l2Regularization: l2, value });
			if (scan.best >= 0) {
				const cut = scan.cuts[scan.best];
				let gL = 0;
				let nL = 0;
				for (const b of cut.left) {
					gL += g[b];
					nL += count[b];
				}
				cand = { gain: cut.gain!, feature: j, leftBins: cut.left, gLeft: gL, nLeft: nL };
			}
		} else {
			let gL = 0;
			let nL = 0;
			for (let b = 0; b < data.nBins[j] - 1; b++) {
				gL += g[b];
				nL += count[b];
				const nR = N - nL;
				if (nL < minSamplesLeaf) continue;
				if (nR < minSamplesLeaf) break;
				const gR = G - gL;
				const gain = lossNode - gL * nodeValue(gL, nL, l2) - gR * nodeValue(gR, nR, l2);
				if (gain > cand.gain && gain > 0) cand = { gain, feature: j, bin: b, gLeft: gL, nLeft: nL };
			}
		}
		if (cand.gain > best.gain) best = cand;
	}
	return best;
}

interface Growing {
	node: HgbNode;
	idx: number[];
	G: number;
	value: number;
	split?: Split;
}

function growTree(
	data: Binned,
	categorical: boolean[],
	grad: Float32Array,
	o: Required<Omit<HgbOptions, 'categorical' | 'maxIter'>>
): HgbNode {
	const n = grad.length;
	const all = Array.from({ length: n }, (_, i) => i);
	const leaves: Growing[] = [];
	const splittable: Growing[] = [];
	const l2 = o.l2Regularization;

	const consider = (item: Growing) => {
		const hists = data.bins.map((col, j) => histogram(col, data.nBins[j], item.idx, grad));
		const s = bestSplit(
			data,
			categorical,
			hists,
			item.G,
			item.idx.length,
			item.value,
			o.minSamplesLeaf,
			l2
		);
		if (s.gain <= 0) leaves.push(item);
		else {
			item.split = s;
			splittable.push(item);
		}
	};

	let G0 = 0;
	for (let i = 0; i < n; i++) G0 += grad[i];
	const root: Growing = { node: { n, value: 0 }, idx: all, G: G0, value: 0 };
	if (n < 2 * o.minSamplesLeaf) leaves.push(root);
	else consider(root);

	while (splittable.length) {
		// the node with the largest gain (scikit-learn's heap; the first one on a tie)
		let k = 0;
		for (let i = 1; i < splittable.length; i++)
			if (splittable[i].split!.gain > splittable[k].split!.gain) k = i;
		const item = splittable.splice(k, 1)[0];
		const s = item.split!;
		const j = s.feature;
		const col = data.bins[j];
		let goesLeft: (b: number) => boolean;
		if (s.leftBins) {
			const set = new Set(s.leftBins);
			goesLeft = (b) => set.has(b);
			item.node.leftCats = s.leftBins.map((b) => data.edges[j][b]).sort((a, b) => a - b);
		} else {
			goesLeft = (b) => b <= s.bin!;
			item.node.threshold = data.edges[j][s.bin!];
		}
		item.node.feature = j;
		item.node.gain = s.gain;
		const li: number[] = [];
		const ri: number[] = [];
		for (const i of item.idx) (goesLeft(col[i]) ? li : ri).push(i);
		const gR = item.G - s.gLeft;
		const left: Growing = {
			node: { n: li.length, value: 0 },
			idx: li,
			G: s.gLeft,
			value: nodeValue(s.gLeft, li.length, l2)
		};
		const right: Growing = {
			node: { n: ri.length, value: 0 },
			idx: ri,
			G: gR,
			value: nodeValue(gR, ri.length, l2)
		};
		item.node.left = left.node;
		item.node.right = right.node;
		const nLeaves = leaves.length + splittable.length + 2;
		if (nLeaves === o.maxLeafNodes) {
			leaves.push(left, right, ...splittable.splice(0));
			break;
		}
		for (const child of [left, right]) {
			if (child.idx.length < 2 * o.minSamplesLeaf) leaves.push(child);
			else consider(child);
		}
	}
	for (const leaf of leaves) leaf.node.value = leaf.value * o.learningRate;
	return root.node;
}

/** Fit a histogram gradient-boosting regressor (squared error). */
export function fitHgb(
	X: ArrayLike<number>[],
	y: ArrayLike<number>,
	{
		maxIter = 100,
		learningRate = 0.1,
		maxLeafNodes = 31,
		minSamplesLeaf = 20,
		l2Regularization = 0,
		maxBins = 255,
		categorical
	}: HgbOptions = {}
): HgbModel {
	const n = X.length;
	const cat = categorical ?? Array(X[0].length).fill(false);
	const data = binColumns(X, cat, maxBins);
	let baseline = 0;
	for (let i = 0; i < n; i++) baseline += y[i];
	baseline /= n;
	const raw = new Float64Array(n).fill(baseline);
	const grad = new Float32Array(n);
	const trees: HgbNode[] = [];
	const o = { learningRate, maxLeafNodes, minSamplesLeaf, l2Regularization, maxBins };
	for (let it = 0; it < maxIter; it++) {
		for (let i = 0; i < n; i++) grad[i] = raw[i] - y[i];
		const tree = growTree(data, cat, grad, o);
		trees.push(tree);
		for (let i = 0; i < n; i++) raw[i] += treeValue(tree, X[i]);
	}
	return { baseline, learningRate, trees };
}

/** The leaf value of one tree for a raw row. Unknown categories go right. */
export function treeValue(node: HgbNode, row: ArrayLike<number>): number {
	while (node.left) {
		const x = row[node.feature!];
		const left = node.leftCats ? node.leftCats.includes(x) : x <= node.threshold!;
		node = left ? node.left : node.right!;
	}
	return node.value;
}

/** Prediction after the first `nIter` trees (all by default). */
export function hgbPredict(m: HgbModel, row: ArrayLike<number>, nIter = m.trees.length): number {
	let s = m.baseline;
	for (let t = 0; t < nIter; t++) s += treeValue(m.trees[t], row);
	return s;
}

/** Predictions of every stage for many rows: out[t][i] after t trees (t = 0 … nIter). */
export function hgbStaged(m: HgbModel, X: ArrayLike<number>[]): number[][] {
	const cur = X.map(() => m.baseline);
	const out = [cur.slice()];
	for (const tree of m.trees) {
		for (let i = 0; i < X.length; i++) cur[i] += treeValue(tree, X[i]);
		out.push(cur.slice());
	}
	return out;
}

/** Number of splits on each column, over all trees. */
export function splitCounts(m: HgbModel, nColumns: number): number[] {
	const counts = Array(nColumns).fill(0);
	const walk = (node: HgbNode) => {
		if (!node.left) return;
		counts[node.feature!]++;
		walk(node.left);
		walk(node.right!);
	};
	m.trees.forEach(walk);
	return counts;
}

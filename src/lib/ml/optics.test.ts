import { describe, expect, it } from 'vitest';
import { densityFixes } from '#lib/data/clusters.ts';
import { dbscan } from './dbscan.ts';
import { optics, opticsCut, opticsXi } from './optics.ts';
import { expectClose, fx } from './testing.ts';

describe('OPTICS', () => {
	fx.optics.forEach((set, s) => {
		for (const c of set.cases) {
			const r = optics(set.X, c.minSamples);
			it(`set ${s}, min_samples ${c.minSamples}: ordering, reachability and predecessors match sklearn`, () => {
				expect(r.ordering).toEqual(c.ordering);
				expect(r.predecessor).toEqual(c.predecessor);
				r.reachability.forEach((v, i) => expectClose(v, c.reachability[i] as number, 1e-12));
				r.coreDistances.forEach((v, i) => expectClose(v, c.core[i] as number, 1e-12));
			});
			for (const x of c.xi)
				it(`set ${s}, min_samples ${c.minSamples}, xi ${x.xi}: labels and hierarchy match sklearn`, () => {
					const { labels, clusters } = opticsXi(r, c.minSamples, x.xi);
					expect(labels).toEqual(x.labels);
					expect(clusters).toEqual(x.clusters);
				});
			for (const x of c.cut)
				it(`set ${s}, min_samples ${c.minSamples}: cut at eps ${x.eps} matches cluster_optics_dbscan`, () => {
					expect(opticsCut(r, x.eps)).toEqual(x.labels);
				});
		}
	});

	it('a cut at ε finds the same core clusters as DBSCAN with that ε', () => {
		const X = densityFixes.map((p) => [p.x, p.y]);
		const r = optics(X, 5);
		for (const eps of [0.08, 0.2, 0.3]) {
			const cut = opticsCut(r, eps);
			const db = dbscan(X, eps, 5);
			// every pair of core points is together in one result exactly when it is in the other
			const core = db.kinds.flatMap((k, i) => (k === 'core' ? [i] : []));
			for (const a of core)
				for (const b of core) expect(cut[a] === cut[b]).toBe(db.labels[a] === db.labels[b]);
		}
	});
});

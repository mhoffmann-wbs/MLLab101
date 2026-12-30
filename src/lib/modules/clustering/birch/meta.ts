import type { ModuleMetaInput } from '#lib/modules/registry.ts';

export default {
	order: 35,
	title: { en: 'BIRCH', de: 'BIRCH' },
	summary: {
		en: 'Lightning strikes arrive one at a time and you may keep only small summaries. Sort 40 by hand, watch the CF tree grow and split, then squeeze 2,000 strikes into a couple of dozen summaries in one pass.',
		de: 'Blitzeinschläge kommen einer nach dem anderen, und du darfst nur kleine Zusammenfassungen behalten. Sortiere 40 von Hand, sieh zu, wie der CF-Baum wächst und sich teilt, und presse dann 2.000 Einschläge in einem Durchgang in zwei Dutzend Zusammenfassungen.'
	},
	related: ['clustering/hierarchical', 'clustering/k-means', 'clustering/dbscan']
} satisfies ModuleMetaInput;

import type { ModuleMetaInput } from '#lib/modules/registry.ts';

export default {
	order: 30,
	title: { en: 'Hierarchical clustering', de: 'Hierarchisches Clustering' },
	summary: {
		en: 'Merge twelve villages into groups by hand, always joining the two closest, then watch the algorithm grow the dendrogram and cut it wherever you like. Or grow the tree from the top, by splitting.',
		de: 'Fasse zwölf Dörfer von Hand zu Gruppen zusammen, immer die zwei nächsten, sieh dann zu, wie der Algorithmus das Dendrogramm wachsen lässt, und schneide es, wo du willst. Oder lass den Baum von oben wachsen, durch Teilen.'
	},
	related: ['clustering/k-means', 'clustering/dbscan', 'dimensionality-reduction/pca']
} satisfies ModuleMetaInput;

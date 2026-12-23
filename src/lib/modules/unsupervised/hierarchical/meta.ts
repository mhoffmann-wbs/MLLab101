import type { ModuleMetaInput } from '#lib/modules/registry.ts';

export default {
	order: 30,
	title: { en: 'Hierarchical clustering', de: 'Hierarchisches Clustering' },
	summary: {
		en: 'Merge twelve villages into groups by hand, always joining the two closest, then watch the algorithm grow the dendrogram and cut it wherever you like.',
		de: 'Fasse zwölf Dörfer von Hand zu Gruppen zusammen, immer die zwei nächsten, sieh dann zu, wie der Algorithmus das Dendrogramm wachsen lässt, und schneide es, wo du willst.'
	},
	related: ['unsupervised/k-means', 'unsupervised/dbscan', 'unsupervised/pca']
} satisfies ModuleMetaInput;

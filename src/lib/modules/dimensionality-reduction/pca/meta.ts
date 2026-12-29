import type { ModuleMetaInput } from '#lib/modules/registry.ts';

export default {
	order: 50,
	title: { en: 'PCA', de: 'PCA' },
	summary: {
		en: 'Principal component analysis: rotate an axis through body sizes to catch as much variance as you can, then watch PCA find the best direction and compress handwritten digits.',
		de: 'Hauptkomponentenanalyse (PCA): Dreh eine Achse durch Körpergrößen, um möglichst viel Varianz einzufangen, und sieh dann, wie PCA die beste Richtung findet und handgeschriebene Ziffern komprimiert.'
	},
	related: [
		'regression/multiple-regression',
		'clustering/k-means',
		'dimensionality-reduction/t-sne',
		'features/feature-selection',
		'deep-learning/embeddings'
	]
} satisfies ModuleMetaInput;

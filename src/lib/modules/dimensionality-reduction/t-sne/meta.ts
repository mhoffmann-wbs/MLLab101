import type { ModuleMetaInput } from '#lib/modules/registry.ts';

export default {
	order: 55,
	title: { en: 't-SNE', de: 't-SNE' },
	summary: {
		en: 'Arrange colours and handwritten digits on a map so that look-alikes end up side by side, then watch t-SNE do it with springs, and see what its maps of all 600 digits do and do not tell you.',
		de: 'Ordne Farben und handgeschriebene Ziffern auf einer Karte so an, dass ähnliche nebeneinander landen, sieh dann zu, wie t-SNE das mit Federn macht, und finde heraus, was seine Karten aller 600 Ziffern verraten und was nicht.'
	},
	related: [
		'dimensionality-reduction/pca',
		'dimensionality-reduction/umap',
		'deep-learning/autoencoder',
		'deep-learning/embeddings',
		'features/distance-measures'
	]
} satisfies ModuleMetaInput;

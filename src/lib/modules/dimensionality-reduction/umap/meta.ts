import type { ModuleMetaInput } from '#lib/modules/registry.ts';

export default {
	order: 60,
	title: { en: 'UMAP', de: 'UMAP' },
	summary: {
		en: 'Untangle a graph of handwritten digits: every digit is tied to its nearest neighbours, and you lay out the ties so that tied digits sit close. Then watch UMAP pull and push, and race it against t-SNE on all 600 digits.',
		de: 'Entwirr einen Graphen aus handgeschriebenen Ziffern: Jede Ziffer ist mit ihren nächsten Nachbarn verbunden, und du legst die Verbindungen so aus, dass verbundene Ziffern nah beieinander liegen. Sieh dann zu, wie UMAP zieht und stößt, und lass es auf allen 600 Ziffern gegen t-SNE antreten.'
	},
	related: [
		'dimensionality-reduction/t-sne',
		'dimensionality-reduction/pca',
		'features/distance-measures',
		'deep-learning/embeddings'
	]
} satisfies ModuleMetaInput;

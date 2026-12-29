import type { ModuleMetaInput } from '#lib/modules/registry.ts';

export default {
	order: 20,
	title: { en: 'K-nearest neighbours', de: 'K-nächste Nachbarn' },
	summary: {
		en: 'Name a new bird by counting its closest neighbours yourself, then let the algorithm vote and see how the choice of k bends the decision regions.',
		de: 'Bestimme einen neuen Vogel, indem du seine nächsten Nachbarn selbst abzählst, und sieh dann, wie der Algorithmus abstimmt und wie k die Entscheidungsgebiete verformt.'
	},
	related: [
		'features/feature-scaling',
		'features/distance-measures',
		'evaluation/cross-validation',
		'unsupervised/k-means'
	]
} satisfies ModuleMetaInput;

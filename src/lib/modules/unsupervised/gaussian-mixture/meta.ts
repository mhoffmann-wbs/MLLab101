import type { ModuleMetaInput } from '#lib/modules/registry.ts';

export default {
	order: 40,
	title: { en: 'Gaussian mixtures', de: 'Gaußsche Mischmodelle' },
	summary: {
		en: 'Place three tilted ellipses over a catch of fish, then watch the EM algorithm turn them into soft clusters, with a probability for every fish.',
		de: 'Leg drei geneigte Ellipsen über einen Fischfang und sieh, wie der EM-Algorithmus daraus weiche Cluster macht, mit einer Wahrscheinlichkeit für jeden Fisch.'
	},
	related: ['unsupervised/k-means', 'classification/naive-bayes', 'unsupervised/dbscan']
} satisfies ModuleMetaInput;

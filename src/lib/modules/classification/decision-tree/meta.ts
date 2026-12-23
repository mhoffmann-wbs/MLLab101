import type { ModuleMetaInput } from '#lib/modules/registry.ts';

export default {
	order: 30,
	title: { en: 'Decision tree', de: 'Entscheidungsbaum' },
	summary: {
		en: 'You ask the questions. Pick a feature and a threshold for every split, watch the impurity drop, then see which questions CART would ask.',
		de: 'Du stellst die Fragen. Wähle für jede Teilung ein Merkmal und einen Schwellenwert, sieh die Unreinheit sinken und vergleiche mit den Fragen von CART.'
	},
	related: ['classification/forest-boosting', 'classification/knn', 'evaluation/bias-variance']
} satisfies ModuleMetaInput;

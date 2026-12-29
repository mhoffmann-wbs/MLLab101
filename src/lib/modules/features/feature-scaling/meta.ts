import type { ModuleMetaInput } from '#lib/modules/registry.ts';

export default {
	order: 10,
	title: { en: 'Feature scaling', de: 'Feature-Skalierung' },
	summary: {
		en: 'Decide how much one kilometre counts against one square metre in a nearest-neighbour rent prediction, then let StandardScaler choose and see why gradient descent needs scaled features too.',
		de: 'Lege fest, wie viel ein Kilometer gegen einen Quadratmeter zählt, wenn die Miete per nächste Nachbarn vorhergesagt wird. Dann wählt der StandardScaler, und du siehst, warum auch der Gradientenabstieg skalierte Merkmale braucht.'
	},
	related: [
		'classification/knn',
		'features/distance-measures',
		'regression/loss-surface',
		'features/polynomial-features'
	]
} satisfies ModuleMetaInput;

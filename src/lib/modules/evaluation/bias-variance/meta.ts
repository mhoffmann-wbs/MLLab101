import type { ModuleMetaInput } from '#lib/modules/registry.ts';

export default {
	order: 30,
	title: { en: 'Bias–variance trade-off', de: 'Bias-Varianz-Kompromiss' },
	summary: {
		en: 'Train the same model on twenty different training sets and watch the curves: too simple and they all miss the truth, too flexible and they wiggle wildly. Split the expected error into bias², variance and noise.',
		de: 'Trainiere dasselbe Modell auf zwanzig verschiedenen Trainingssets und beobachte die Kurven: zu einfach, und alle verfehlen die Wahrheit, zu flexibel, und sie schlagen wild aus. Zerlege den erwarteten Fehler in Bias², Varianz und Rauschen.'
	},
	related: [
		'regression/polynomial-regression',
		'evaluation/cross-validation',
		'classification/forest-boosting'
	]
} satisfies ModuleMetaInput;

import type { ModuleMetaInput } from '#lib/modules/registry.ts';

export default {
	order: 40,
	title: { en: 'Hyperparameter search', de: 'Hyperparametersuche' },
	summary: {
		en: 'Pick grid cells of C and γ yourself, with only five tries, to find the best support vector machine before the grid search fills the heatmap.',
		de: 'Wähle mit nur fünf Versuchen selbst Rasterzellen aus C und γ, um die beste Support Vector Machine zu finden, bevor die Rastersuche die Heatmap füllt.'
	},
	related: ['classification/svm', 'evaluation/cross-validation', 'regression/ridge-lasso']
} satisfies ModuleMetaInput;

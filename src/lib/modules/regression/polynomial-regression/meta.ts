import type { ModuleMetaInput } from '#lib/modules/registry.ts';

export default {
	order: 40,
	title: {
		en: 'Polynomial regression & overfitting',
		de: 'Polynomiale Regression & Überanpassung'
	},
	summary: {
		en: 'Bend a curve through a car’s fuel consumption with a few coefficients, then raise the degree and watch the training error shrink while the error on new data explodes.',
		de: 'Biege mit ein paar Koeffizienten eine Kurve durch den Spritverbrauch eines Autos, erhöhe dann den Grad und sieh, wie der Trainingsfehler schrumpft, während der Fehler auf neuen Daten explodiert.'
	},
	related: ['features/polynomial-features', 'evaluation/bias-variance', 'regression/ridge-lasso']
} satisfies ModuleMetaInput;

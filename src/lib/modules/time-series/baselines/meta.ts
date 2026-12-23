import type { ModuleMetaInput } from '#lib/modules/registry.ts';

export default {
	order: 20,
	title: { en: 'Forecast baselines', de: 'Einfache Prognosen' },
	summary: {
		en: 'Draw your own forecast for a year of bike rentals, then see how four one-line rules score. Any model has to beat them.',
		de: 'Zeichne deine eigene Prognose für ein Jahr Fahrradausleihen und sieh, wie vier Ein-Zeilen-Regeln abschneiden. Jedes Modell muss sie schlagen.'
	},
	related: [
		'time-series/cross-validation',
		'time-series/exponential-smoothing',
		'evaluation/cross-validation'
	]
} satisfies ModuleMetaInput;

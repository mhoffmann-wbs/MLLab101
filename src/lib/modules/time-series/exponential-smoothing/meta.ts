import type { ModuleMetaInput } from '#lib/modules/registry.ts';

export default {
	order: 30,
	title: { en: 'Exponential smoothing', de: 'Exponentielle Glättung' },
	summary: {
		en: 'Forecast monthly bike rentals with a weighted average that forgets the past: set the smoothing weights yourself, then let the algorithm sweep for the best ones, from a flat level to trend and season.',
		de: 'Prognostiziere monatliche Fahrradausleihen mit einem gewichteten Mittel, das die Vergangenheit vergisst: Stell die Glättungsgewichte selbst ein und lass dann den Algorithmus nach den besten suchen, vom flachen Niveau bis zu Trend und Saison.'
	},
	related: ['time-series/baselines', 'time-series/decomposition', 'regression/loss-surface']
} satisfies ModuleMetaInput;

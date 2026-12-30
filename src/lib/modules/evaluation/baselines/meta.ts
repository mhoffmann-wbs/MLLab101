import type { ModuleMetaInput } from '#lib/modules/registry.ts';

export default {
	order: 5,
	title: {
		en: 'Baselines: what any model must beat',
		de: 'Baselines: was jedes Modell schlagen muss'
	},
	summary: {
		en: 'Predict one rent for every apartment and one answer for every part, without looking at them. These blind rules score more than you think, and a real model is only as good as its margin over them.',
		de: 'Sag für jede Wohnung dieselbe Miete und für jedes Teil dieselbe Antwort voraus, ohne hinzusehen. Diese blinden Regeln erreichen mehr, als du denkst, und ein echtes Modell ist nur so gut wie sein Vorsprung vor ihnen.'
	},
	related: ['evaluation/threshold', 'regression/linear-regression', 'time-series/baselines']
} satisfies ModuleMetaInput;

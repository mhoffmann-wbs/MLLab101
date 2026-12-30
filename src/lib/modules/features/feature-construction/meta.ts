import type { ModuleMetaInput } from '#lib/modules/registry.ts';

export default {
	order: 35,
	title: {
		en: 'Building new features',
		de: 'Neue Features bauen'
	},
	summary: {
		en: 'Sometimes income and costs matter less than what is left: income − costs. Build columns like A − B, A / B or A · B by hand, watch a tree and a linear model react very differently, then let the algorithm try every pair.',
		de: 'Manchmal zählen Einkommen und Kosten weniger als das, was übrig bleibt: Einkommen − Kosten. Baue Spalten wie A − B, A / B oder A · B von Hand, sieh zu, wie unterschiedlich ein Baum und ein lineares Modell reagieren, und lass dann den Algorithmus jedes Paar ausprobieren.'
	},
	related: [
		'features/polynomial-features',
		'classification/decision-tree',
		'regression/multiple-regression',
		'features/feature-selection'
	]
} satisfies ModuleMetaInput;

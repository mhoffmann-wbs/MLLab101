import type { ModuleMetaInput } from '#lib/modules/registry.ts';

export default {
	order: 40,
	title: { en: 'Coefficients that mislead', de: 'Koeffizienten, die täuschen' },
	summary: {
		en: 'Read the coefficients of a loan model as reasons, then change the units, standardise them and add a correlated twin: the bars move, the predictions do not.',
		de: 'Lies die Koeffizienten eines Kreditmodells als Gründe, ändere dann die Einheiten, standardisiere sie und füge einen korrelierten Zwilling hinzu: Die Balken wandern, die Vorhersagen nicht.'
	},
	related: [
		'explainability/permutation-importance',
		'explainability/shapley-values',
		'regression/multiple-regression',
		'features/feature-scaling'
	]
} satisfies ModuleMetaInput;

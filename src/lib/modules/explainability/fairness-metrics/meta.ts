import type { ModuleMetaInput } from '#lib/modules/registry.ts';

export default {
	order: 50,
	title: { en: 'Fairness metrics', de: 'Fairness-Metriken' },
	summary: {
		en: 'The model never sees the group, yet approval rates differ. Set one threshold per group, compare three fairness definitions and see why they cannot all hold at once.',
		de: 'Das Modell sieht die Gruppe nie, trotzdem unterscheiden sich die Zusagequoten. Setze einen Schwellenwert pro Gruppe, vergleiche drei Fairness-Definitionen und sieh, warum sie nicht alle zugleich gelten.'
	},
	related: [
		'explainability/permutation-importance',
		'explainability/shapley-values',
		'evaluation/threshold',
		'features/data-leakage'
	]
} satisfies ModuleMetaInput;

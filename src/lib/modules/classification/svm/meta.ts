import type { ModuleMetaInput } from '#lib/modules/registry.ts';

export default {
	order: 50,
	title: { en: 'Support vector machine', de: 'Support Vector Machine' },
	summary: {
		en: 'Lay the widest possible street between two coffee blends, then add an outlier and let C decide how many mistakes the street may tolerate.',
		de: 'Leg die breitestmögliche Straße zwischen zwei Kaffeesorten, füge dann einen Ausreißer hinzu und lass C entscheiden, wie viele Fehler die Straße dulden darf.'
	},
	related: [
		'classification/logistic-regression',
		'evaluation/hyperparameter-search',
		'features/feature-scaling'
	]
} satisfies ModuleMetaInput;

import type { ModuleMetaInput } from '#lib/modules/registry.ts';

export default {
	order: 10,
	title: { en: 'Logistic regression', de: 'Logistische Regression' },
	summary: {
		en: 'Drag a decision boundary between two plant varieties, set how steeply the probability changes across it, and compare your log loss with the fitted model.',
		de: 'Zieh eine Entscheidungsgrenze zwischen zwei Pflanzensorten, stell ein, wie steil die Wahrscheinlichkeit darüber wechselt, und vergleiche deinen Log-Loss mit dem angepassten Modell.'
	},
	related: ['regression/linear-regression', 'evaluation/threshold', 'neural-networks/perceptron']
} satisfies ModuleMetaInput;

import type { ModuleMetaInput } from '#lib/modules/registry.ts';

export default {
	order: 60,
	title: { en: 'Optimisers', de: 'Optimierer' },
	summary: {
		en: 'Walk downhill in the fog with nothing but the slope under your feet, then see how gradient descent, momentum, Nesterov and Adam turn slopes into steps.',
		de: 'Gehe im Nebel bergab, nur mit dem Gefälle unter deinen Füßen, und sieh dann, wie Gradientenabstieg, Momentum, Nesterov und Adam aus Gefällen Schritte machen.'
	},
	related: [
		'regression/loss-surface',
		'neural-networks/backpropagation',
		'neural-networks/mlp-digits'
	]
} satisfies ModuleMetaInput;

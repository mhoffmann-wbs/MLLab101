import type { ModuleMetaInput } from '#lib/modules/registry.ts';

export default {
	order: 10,
	title: { en: 'The perceptron', de: 'Das Perzeptron' },
	summary: {
		en: 'Set the weights of a single neuron so that it sorts limes from lemons, then watch the perceptron rule nudge the line sample by sample until no fruit is on the wrong side.',
		de: 'Stell die Gewichte eines einzelnen Neurons so ein, dass es Limetten von Zitronen trennt, und sieh zu, wie die Perzeptron-Regel die Gerade Probe für Probe verschiebt, bis keine Frucht mehr auf der falschen Seite liegt.'
	},
	related: [
		'neural-networks/activations-xor',
		'classification/logistic-regression',
		'classification/svm'
	]
} satisfies ModuleMetaInput;

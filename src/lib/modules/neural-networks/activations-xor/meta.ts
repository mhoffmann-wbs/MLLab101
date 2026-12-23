import type { ModuleMetaInput } from '#lib/modules/registry.ts';

export default {
	order: 20,
	title: { en: 'Activations & XOR', de: 'Aktivierungen & XOR' },
	summary: {
		en: 'A stairwell light no single line can separate: set the nine weights of a tiny network by hand, see how the activation function bends the boundary, and let gradient descent finish the job.',
		de: 'Ein Treppenhauslicht, das keine einzelne Gerade trennen kann: Stell die neun Gewichte eines winzigen Netzes von Hand ein, sieh, wie die Aktivierungsfunktion die Grenze biegt, und lass den Gradientenabstieg den Rest erledigen.'
	},
	related: [
		'neural-networks/perceptron',
		'neural-networks/backpropagation',
		'features/polynomial-features'
	]
} satisfies ModuleMetaInput;

import type { ModuleMetaInput } from '#lib/modules/registry.ts';

export default {
	order: 40,
	title: { en: 'An MLP on digits', de: 'Ein MLP für Ziffern' },
	summary: {
		en: 'Handwritten digits as 196 numbers: choose how a one-hidden-layer network trains, watch it learn live, look at what its hidden units see, and draw a digit to test it.',
		de: 'Handgeschriebene Ziffern als 196 Zahlen: Wähl, wie ein Netz mit einer versteckten Schicht trainiert, sieh ihm live beim Lernen zu, schau, worauf seine versteckten Neuronen achten, und zeichne eine Ziffer zum Testen.'
	},
	related: [
		'neural-networks/backpropagation',
		'neural-networks/convolution',
		'evaluation/bias-variance',
		'deep-learning/training-curves'
	]
} satisfies ModuleMetaInput;

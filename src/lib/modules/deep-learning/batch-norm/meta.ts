import type { ModuleMetaInput } from '#lib/modules/registry.ts';

export default {
	order: 30,
	title: { en: 'Batch normalisation', de: 'Batch-Normalisierung' },
	summary: {
		en: 'Standardise one unit over a batch by hand, then train a six-layer sigmoid network with and without batch norm, and watch the gradient reach the first layer only with it.',
		de: 'Standardisiere eine Einheit über einen Batch von Hand, trainiere dann ein Sigmoid-Netz mit sechs Schichten mit und ohne Batch-Norm und sieh zu, wie der Gradient nur mit ihr die erste Schicht erreicht.'
	},
	related: [
		'neural-networks/backpropagation',
		'features/feature-scaling',
		'deep-learning/training-curves'
	]
} satisfies ModuleMetaInput;

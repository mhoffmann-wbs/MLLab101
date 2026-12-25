import type { ModuleMetaInput } from '#lib/modules/registry.ts';

export default {
	order: 50,
	title: { en: 'Convolution by hand', de: 'Faltung von Hand' },
	summary: {
		en: 'Slide a 3×3 kernel over a handwritten digit, watch edges light up in the feature map, then find a hidden kernel by hand and let gradient descent learn it.',
		de: 'Schieb einen 3×3-Kernel über eine handgeschriebene Ziffer, sieh Kanten in der Merkmalskarte aufleuchten, finde dann einen versteckten Kernel von Hand und lass den Gradientenabstieg ihn lernen.'
	},
	related: [
		'neural-networks/mlp-digits',
		'regression/linear-regression',
		'deep-learning/cnn-digits'
	]
} satisfies ModuleMetaInput;

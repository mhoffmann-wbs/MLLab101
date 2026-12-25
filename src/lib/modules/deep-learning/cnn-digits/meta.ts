import type { ModuleMetaInput } from '#lib/modules/registry.ts';

export default {
	order: 40,
	title: { en: 'A deeper CNN on digits', de: 'Ein tieferes CNN für Ziffern' },
	summary: {
		en: 'Two convolution layers and a dense layer read handwritten digits. Design the four first-layer kernels yourself, let the rest of the network learn around them, and compare with a net that learns every layer.',
		de: 'Zwei Faltungsschichten und eine dichte Schicht lesen handgeschriebene Ziffern. Entwirf die vier Kernel der ersten Schicht selbst, lass den Rest des Netzes um sie herum lernen und vergleiche mit einem Netz, das jede Schicht lernt.'
	},
	related: ['neural-networks/convolution', 'neural-networks/mlp-digits', 'deep-learning/batch-norm']
} satisfies ModuleMetaInput;

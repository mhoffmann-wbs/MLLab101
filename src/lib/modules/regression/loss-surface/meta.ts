import type { ModuleMetaInput } from '#lib/modules/registry.ts';

export default {
	order: 20,
	title: { en: 'The loss surface', de: 'Die Verlustlandschaft' },
	summary: {
		en: 'Every line is a point on a map and its height is the error. Pick a spot yourself, then watch gradient descent roll downhill to the lowest point.',
		de: 'Jede Gerade ist ein Punkt auf einer Karte, ihre Höhe ist der Fehler. Wähle selbst eine Stelle und sieh dann zu, wie der Gradientenabstieg zum tiefsten Punkt hinabrollt.'
	},
	related: [
		'regression/linear-regression',
		'neural-networks/optimizers',
		'features/feature-scaling'
	]
} satisfies ModuleMetaInput;

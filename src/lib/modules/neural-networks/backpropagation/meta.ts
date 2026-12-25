import type { ModuleMetaInput } from '#lib/modules/registry.ts';

export default {
	order: 30,
	title: { en: 'Backpropagation step by step', de: 'Backpropagation Schritt für Schritt' },
	summary: {
		en: 'Be the gradient: nudge the weights of a tiny network one at a time and estimate how the loss reacts, then watch backpropagation get all nine answers from a single backward pass.',
		de: 'Sei der Gradient: Verschieb die Gewichte eines winzigen Netzes einzeln und schätze, wie der Loss reagiert, und sieh dann, wie Backpropagation alle neun Antworten mit einem einzigen Rückwärtsdurchlauf liefert.'
	},
	related: [
		'neural-networks/activations-xor',
		'neural-networks/optimizers',
		'regression/loss-surface',
		'deep-learning/batch-norm'
	]
} satisfies ModuleMetaInput;

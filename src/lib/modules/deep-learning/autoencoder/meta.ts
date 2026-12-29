import type { ModuleMetaInput } from '#lib/modules/registry.ts';

export default {
	order: 60,
	title: { en: 'Autoencoder', de: 'Autoencoder' },
	summary: {
		en: 'Squeeze 196 pixels through just two numbers and rebuild the digit from them. Be the encoder: drag a point on the 2-D map and watch the decoder draw. Then let the network learn the map and compare it with PCA.',
		de: 'Presse 196 Pixel durch nur zwei Zahlen und baue die Ziffer daraus wieder auf. Sei der Encoder: Zieh einen Punkt auf der 2-D-Karte und sieh dem Decoder beim Zeichnen zu. Lass das Netz dann die Karte lernen und vergleiche sie mit der PCA.'
	},
	related: ['dimensionality-reduction/pca', 'deep-learning/cnn-digits', 'deep-learning/embeddings']
} satisfies ModuleMetaInput;

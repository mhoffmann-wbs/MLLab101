import type { ModuleMetaInput } from '#lib/modules/registry.ts';

export default {
	order: 20,
	title: { en: 'Weight decay & dropout', de: 'Weight Decay & Dropout' },
	summary: {
		en: 'Train the overfitting tidal-flat network for a fixed 300 epochs, choose how strongly to penalise large weights and how many units to switch off, and let a grid search over all 20 pairs find the best.',
		de: 'Trainiere das überanpassende Watt-Netz feste 300 Epochen lang, wähle, wie stark große Gewichte bestraft und wie viele Einheiten abgeschaltet werden, und lass eine Rastersuche über alle 20 Paare das beste finden.'
	},
	related: ['deep-learning/training-curves', 'regression/ridge-lasso', 'evaluation/bias-variance']
} satisfies ModuleMetaInput;

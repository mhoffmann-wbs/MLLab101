import type { ModuleMetaInput } from '#lib/modules/registry.ts';

export default {
	order: 30,
	title: {
		en: 'Polynomial & interaction features',
		de: 'Polynom- & Interaktions-Features'
	},
	summary: {
		en: 'A linear model only draws straight lines in its columns. Add t² and the line bends, add t·weekend and weekends get their own slope: pick the columns for a bike station by hand, then let PolynomialFeatures generate them.',
		de: 'Ein lineares Modell zeichnet nur Geraden in seinen Spalten. Füge t² hinzu, und die Gerade biegt sich, füge t·Wochenende hinzu, und Wochenenden bekommen eine eigene Steigung: Wähle die Spalten für eine Leihradstation von Hand und lass sie dann von PolynomialFeatures erzeugen.'
	},
	related: [
		'regression/polynomial-regression',
		'regression/ridge-lasso',
		'evaluation/bias-variance'
	]
} satisfies ModuleMetaInput;

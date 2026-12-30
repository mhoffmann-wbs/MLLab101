import type { Localized } from '#lib/i18n/langs.ts';
import { getModule } from '#lib/modules/registry.ts';

export interface GlossaryTerm {
	/** Stable kebab-case id; used as the anchor (`/glossary/#p-value`). */
	id: string;
	term: Localized;
	definition: Localized;
	/** Modules that explain the term, as 'chapter/slug' (1–3). */
	modules: string[];
	/** Ids of related terms. */
	see?: string[];
}

export const terms: GlossaryTerm[] = [
	// Features
	{
		id: 'feature',
		term: { en: 'Feature', de: 'Feature (Merkmal)' },
		definition: {
			en: 'One input column of the data, such as the size of an apartment. The model turns the features of a row into a prediction.',
			de: 'Eine Eingabespalte der Daten, zum Beispiel die Größe einer Wohnung. Das Modell macht aus den Features einer Zeile eine Vorhersage.'
		},
		modules: ['regression/multiple-regression', 'features/feature-selection'],
		see: ['target', 'feature-selection']
	},
	{
		id: 'target',
		term: { en: 'Target', de: 'Zielvariable (Target)' },
		definition: {
			en: 'The value the model should predict, such as the rent. In supervised learning every training row comes with its target.',
			de: 'Der Wert, den das Modell vorhersagen soll, etwa die Miete. Beim überwachten Lernen hat jede Trainingszeile ihre Zielvariable.'
		},
		modules: ['regression/linear-regression', 'features/data-leakage'],
		see: ['feature', 'data-leakage']
	},
	{
		id: 'train-test-split',
		term: { en: 'Training and test set', de: 'Trainings- und Testdaten' },
		definition: {
			en: 'The training set is what the model learns from. The test set is held back and used once at the end to score the model on data it has never seen.',
			de: 'Die Trainingsdaten sind das, woraus das Modell lernt. Die Testdaten werden zurückgehalten und erst am Ende einmal genutzt, um das Modell auf nie gesehenen Daten zu bewerten.'
		},
		modules: ['evaluation/cross-validation', 'features/feature-selection'],
		see: ['validation-set', 'data-leakage', 'cross-validation']
	},
	{
		id: 'validation-set',
		term: { en: 'Validation set', de: 'Validierungsdaten' },
		definition: {
			en: 'A part of the training data that is not used for fitting but for comparing models or settings. It keeps the test set untouched until the end.',
			de: 'Ein Teil der Trainingsdaten, der nicht zum Anpassen dient, sondern um Modelle oder Einstellungen zu vergleichen. So bleibt der Testdatensatz bis zum Schluss unberührt.'
		},
		modules: [
			'evaluation/cross-validation',
			'evaluation/hyperparameter-search',
			'deep-learning/training-curves'
		],
		see: ['train-test-split', 'hyperparameter']
	},
	{
		id: 'standardisation',
		term: { en: 'Standardisation', de: 'Standardisierung' },
		definition: {
			en: 'Rescaling a feature to mean 0 and standard deviation 1, so that features in different units count comparably. Compute the mean and spread on the training data only.',
			de: 'Das Umskalieren eines Features auf Mittelwert 0 und Standardabweichung 1, damit Features in verschiedenen Einheiten vergleichbar zählen. Mittelwert und Streuung werden nur aus den Trainingsdaten berechnet.'
		},
		modules: [
			'features/feature-scaling',
			'dimensionality-reduction/pca',
			'neural-networks/perceptron'
		],
		see: ['min-max-scaling', 'knn', 'gradient-descent']
	},
	{
		id: 'min-max-scaling',
		term: { en: 'Min-max scaling', de: 'Min-Max-Skalierung' },
		definition: {
			en: 'Rescaling a feature linearly so that its smallest training value becomes 0 and its largest becomes 1. One extreme value squeezes all the others together.',
			de: 'Das lineare Umskalieren eines Features, sodass der kleinste Trainingswert 0 und der größte 1 wird. Ein einziger Extremwert drückt alle anderen Werte zusammen.'
		},
		modules: ['features/feature-scaling'],
		see: ['standardisation', 'robust-scaling']
	},
	{
		id: 'robust-scaling',
		term: { en: 'Robust scaling', de: 'Robuste Skalierung' },
		definition: {
			en: 'Rescaling a feature by subtracting its median and dividing by its interquartile range (RobustScaler). A few extreme values cannot move these statistics, so they do not set the scale for the other values; the extremes themselves stay extreme.',
			de: 'Das Umskalieren eines Features, indem man den Median abzieht und durch den Interquartilsabstand teilt (RobustScaler). Ein paar Extremwerte können diese Kennzahlen nicht verschieben und legen deshalb nicht den Maßstab für die übrigen Werte fest; die Extremwerte selbst bleiben extrem.'
		},
		modules: ['features/feature-scaling'],
		see: ['standardisation', 'outlier']
	},
	{
		id: 'quantile-transform',
		term: { en: 'Quantile transform', de: 'Quantil-Transformation' },
		definition: {
			en: 'Replacing each value of a feature by its rank among the training values (the empirical CDF), giving a uniform distribution on [0, 1], or, through the inverse normal CDF, a normal one. Outliers lose their weight, but distances between values are distorted.',
			de: 'Das Ersetzen jedes Werts eines Features durch seinen Rang unter den Trainingswerten (die empirische Verteilungsfunktion). Das ergibt eine Gleichverteilung auf [0, 1] oder, über die inverse Normalverteilungsfunktion, eine Normalverteilung. Ausreißer verlieren ihr Gewicht, aber die Abstände zwischen den Werten werden verzerrt.'
		},
		modules: ['features/feature-scaling'],
		see: ['power-transform', 'outlier']
	},
	{
		id: 'power-transform',
		term: {
			en: 'Power transform (Box–Cox, Yeo–Johnson)',
			de: 'Potenztransformation (Box–Cox, Yeo–Johnson)'
		},
		definition: {
			en: 'Applying a power function with exponent λ to a feature, with λ fitted by maximum likelihood so that the result is as close to normal as possible. For right-skewed data λ is below 1 and the transform compresses the long tail like a logarithm (λ = 0). Box–Cox needs positive values; Yeo–Johnson also handles zero and negative ones.',
			de: 'Das Anwenden einer Potenzfunktion mit Exponent λ auf ein Feature, wobei λ per Maximum-Likelihood so angepasst wird, dass das Ergebnis möglichst normalverteilt ist. Bei rechtsschiefen Daten liegt λ unter 1, und die Transformation staucht den langen Ausläufer wie ein Logarithmus (λ = 0). Box–Cox braucht positive Werte, Yeo–Johnson verträgt auch null und negative.'
		},
		modules: ['features/feature-scaling'],
		see: ['quantile-transform', 'standardisation']
	},
	{
		id: 'distance-measure',
		term: { en: 'Distance measure (metric)', de: 'Abstandsmaß (Metrik)' },
		definition: {
			en: 'The rule that turns two rows into one number for how far apart they are. Nearest neighbours and most clustering methods rank points by it, so it decides which points count as close. Minkowski distances (Manhattan, Euclidean, Chebyshev) and cosine distance are the common choices.',
			de: 'Die Regel, die aus zwei Zeilen eine Zahl dafür macht, wie weit sie auseinanderliegen. Nächste Nachbarn und die meisten Clusterverfahren ordnen Punkte danach, also entscheidet sie, welche Punkte als nah gelten. Übliche Wahlen sind Minkowski-Abstände (Manhattan, euklidisch, Tschebyschow) und der Kosinus-Abstand.'
		},
		modules: ['features/distance-measures', 'classification/knn'],
		see: ['euclidean-distance', 'manhattan-distance', 'cosine-distance', 'knn']
	},
	{
		id: 'euclidean-distance',
		term: { en: 'Euclidean distance', de: 'Euklidischer Abstand' },
		definition: {
			en: 'The straight-line distance: the square root of the summed squared differences per feature. Points at the same Euclidean distance from a point form a circle. It is the default in most libraries and the one k-means is built on.',
			de: 'Der Abstand per Luftlinie: die Wurzel aus der Summe der quadrierten Unterschiede je Merkmal. Punkte mit gleichem euklidischem Abstand zu einem Punkt bilden einen Kreis. Er ist in den meisten Bibliotheken der Standard, und k-Means baut auf ihm auf.'
		},
		modules: ['features/distance-measures', 'classification/knn', 'clustering/k-means'],
		see: ['distance-measure', 'manhattan-distance', 'standardisation']
	},
	{
		id: 'manhattan-distance',
		term: { en: 'Manhattan distance', de: 'Manhattan-Abstand' },
		definition: {
			en: 'The sum of the absolute differences per feature, like walking city blocks instead of the straight line. Points at the same Manhattan distance form a diamond, the same shape as the L1 budget of the lasso.',
			de: 'Die Summe der absoluten Unterschiede je Merkmal, wie zu Fuß durch Häuserblocks statt per Luftlinie. Punkte mit gleichem Manhattan-Abstand bilden eine Raute, dieselbe Form wie das L1-Budget des Lasso.'
		},
		modules: ['features/distance-measures', 'regression/ridge-lasso'],
		see: ['distance-measure', 'euclidean-distance', 'lasso']
	},
	{
		id: 'cosine-distance',
		term: { en: 'Cosine similarity and distance', de: 'Kosinus-Ähnlichkeit und -Abstand' },
		definition: {
			en: 'Cosine similarity is the cosine of the angle between two rows seen from the origin; cosine distance is 1 minus it. It ignores the length of the rows, which suits word counts and embeddings, where only the proportions matter.',
			de: 'Die Kosinus-Ähnlichkeit ist der Kosinus des Winkels zwischen zwei Zeilen, vom Ursprung aus gesehen; der Kosinus-Abstand ist 1 minus diesen Wert. Er ignoriert die Länge der Zeilen, was zu Wortzählungen und Embeddings passt, bei denen nur die Anteile zählen.'
		},
		modules: ['features/distance-measures'],
		see: ['distance-measure', 'euclidean-distance', 'embedding']
	},
	{
		id: 'ordinal-encoding',
		term: { en: 'Ordinal encoding', de: 'Ordinale Kodierung (Ordinal Encoding)' },
		definition: {
			en: 'Replacing each category by an integer code. A linear model then treats the codes as a scale with equal steps, which is only right if the categories really have that order.',
			de: 'Jede Kategorie wird durch eine ganze Zahl ersetzt. Ein lineares Modell behandelt die Codes dann wie eine Skala mit gleichen Abständen, was nur stimmt, wenn die Kategorien wirklich diese Ordnung haben.'
		},
		modules: ['features/encoding'],
		see: ['one-hot-encoding', 'target-encoding']
	},
	{
		id: 'one-hot-encoding',
		term: { en: 'One-hot encoding', de: 'One-Hot-Kodierung (One-Hot Encoding)' },
		definition: {
			en: 'Turning a category into one 0/1 column per value. The model can then learn a separate shift for every category, with no order implied.',
			de: 'Eine Kategorie wird in je eine 0/1-Spalte pro Wert umgewandelt. Das Modell kann so für jede Kategorie eine eigene Verschiebung lernen, ohne dass eine Reihenfolge unterstellt wird.'
		},
		modules: ['features/encoding'],
		see: ['ordinal-encoding', 'dummy-variable-trap', 'target-encoding']
	},
	{
		id: 'target-encoding',
		term: { en: 'Target encoding', de: 'Target Encoding (Zielwert-Kodierung)' },
		definition: {
			en: 'Replacing each category by the mean target of its rows, smoothed towards the overall mean for rare categories. It gives one column even for hundreds of categories, but the training rows must be encoded out-of-fold, or each row sees its own target.',
			de: 'Jede Kategorie wird durch den mittleren Zielwert ihrer Zeilen ersetzt, bei seltenen Kategorien zum Gesamtmittel hin geglättet. Das ergibt auch bei Hunderten Kategorien eine einzige Spalte, aber die Trainingszeilen müssen out-of-fold kodiert werden, sonst sieht jede Zeile ihren eigenen Zielwert.'
		},
		modules: ['features/encoding'],
		see: ['one-hot-encoding', 'data-leakage', 'cross-validation', 'feature-hashing']
	},
	{
		id: 'feature-hashing',
		term: { en: 'Feature hashing', de: 'Feature Hashing' },
		definition: {
			en: 'Encoding categories by a hash function: the column of a category is its hash modulo a fixed number of columns, optionally with a ±1 sign. It needs no vocabulary and handles new categories, at the price of collisions when categories share a column.',
			de: 'Kategorien über eine Hashfunktion kodieren: Die Spalte einer Kategorie ist ihr Hash modulo einer festen Spaltenzahl, wahlweise mit Vorzeichen ±1. Es braucht kein Vokabular und kommt mit neuen Kategorien zurecht, um den Preis von Kollisionen, wenn sich Kategorien eine Spalte teilen.'
		},
		modules: ['features/encoding'],
		see: ['one-hot-encoding', 'target-encoding']
	},
	{
		id: 'native-categorical-split',
		term: { en: 'Native categorical split', de: 'Native kategoriale Aufteilung' },
		definition: {
			en: 'A tree split that sends any group of categories left and the rest right, without encoding the category first. Gradient boosting finds it fast by sorting the categories by their mean gradient and trying only the cuts of that sorted list.',
			de: 'Eine Aufteilung im Baum, die eine beliebige Gruppe von Kategorien nach links und den Rest nach rechts schickt, ohne die Kategorie vorher zu kodieren. Gradient Boosting findet sie schnell, indem es die Kategorien nach ihrem mittleren Gradienten sortiert und nur die Schnitte dieser sortierten Liste ausprobiert.'
		},
		modules: ['features/encoding'],
		see: ['boosting', 'one-hot-encoding', 'ordinal-encoding']
	},
	{
		id: 'cyclical-encoding',
		term: { en: 'Cyclical encoding', de: 'Zyklische Kodierung (Cyclical Encoding)' },
		definition: {
			en: 'Encoding a value that goes round, such as the hour or the month, as the sine and cosine of its angle on a circle. The last value then sits next to the first, and two columns describe one smooth cycle.',
			de: 'Ein Wert, der im Kreis läuft, etwa die Stunde oder der Monat, wird als Sinus und Kosinus seines Winkels auf einem Kreis kodiert. Der letzte Wert liegt dann neben dem ersten, und zwei Spalten beschreiben einen glatten Zyklus.'
		},
		modules: ['features/encoding'],
		see: ['one-hot-encoding', 'fourier-terms', 'seasonality']
	},
	{
		id: 'dummy-variable-trap',
		term: { en: 'Dummy variable trap', de: 'Dummy-Variablen-Falle (Dummy Variable Trap)' },
		definition: {
			en: 'With an intercept, the one-hot columns of a feature add up to the constant column, so the weights are no longer unique. Dropping one category removes the redundancy.',
			de: 'Mit Achsenabschnitt ergeben die One-Hot-Spalten eines Features zusammen die konstante Spalte, die Gewichte sind dann nicht mehr eindeutig. Lässt du eine Kategorie weg, verschwindet die Redundanz.'
		},
		modules: ['features/encoding'],
		see: ['one-hot-encoding', 'multicollinearity']
	},
	{
		id: 'interaction-feature',
		term: { en: 'Interaction feature', de: 'Interaktionsfeature (Interaction Feature)' },
		definition: {
			en: 'A new column made by multiplying two features, such as time times weekend. It lets the effect of one feature depend on the value of the other.',
			de: 'Eine neue Spalte, die durch Multiplikation zweier Features entsteht, etwa Zeit mal Wochenende. So kann der Effekt des einen Features vom Wert des anderen abhängen.'
		},
		modules: ['features/polynomial-features'],
		see: ['polynomial-features']
	},
	{
		id: 'polynomial-features',
		term: { en: 'Polynomial features', de: 'Polynomiale Features (Polynomial Features)' },
		definition: {
			en: 'Powers of a feature (x², x³, …) added as extra columns. A linear model on these columns draws a curve in the original feature.',
			de: 'Potenzen eines Features (x², x³, …) als zusätzliche Spalten. Ein lineares Modell auf diesen Spalten zeichnet eine Kurve über dem ursprünglichen Feature.'
		},
		modules: ['features/polynomial-features', 'regression/polynomial-regression'],
		see: ['interaction-feature', 'overfitting']
	},
	{
		id: 'feature-construction',
		term: { en: 'Feature construction', de: 'Feature Construction (neue Features bauen)' },
		definition: {
			en: 'Building a new column from existing ones with domain knowledge, for example income − costs, distance / speed or length · width. A tree needs such combinations spelled out; a linear model already has sums and differences of its columns, but not products or ratios.',
			de: 'Eine neue Spalte aus vorhandenen bauen, mit Fachwissen, zum Beispiel Einkommen − Kosten, Strecke / Tempo oder Länge · Breite. Ein Baum braucht solche Kombinationen ausgeschrieben; ein lineares Modell hat Summen und Differenzen seiner Spalten schon, aber keine Produkte oder Verhältnisse.'
		},
		modules: ['features/feature-construction'],
		see: ['interaction-feature', 'polynomial-features', 'feature-selection']
	},
	{
		id: 'feature-selection',
		term: { en: 'Feature selection', de: 'Feature-Auswahl (Feature Selection)' },
		definition: {
			en: 'Choosing which columns the model may use. Fewer, useful features often generalise better than all of them.',
			de: 'Die Wahl, welche Spalten das Modell nutzen darf. Wenige nützliche Features verallgemeinern oft besser als alle zusammen.'
		},
		modules: ['features/feature-selection', 'regression/ridge-lasso'],
		see: ['forward-selection', 'lasso', 'overfitting']
	},
	{
		id: 'forward-selection',
		term: { en: 'Forward selection', de: 'Vorwärtsselektion (Forward Selection)' },
		definition: {
			en: 'Start with no features and add, one step at a time, the column that improves the cross-validation score most. Stop when nothing helps any more.',
			de: 'Beginne ohne Features und füge Schritt für Schritt die Spalte hinzu, die den Kreuzvalidierungs-Score am meisten verbessert. Stoppe, wenn nichts mehr hilft.'
		},
		modules: ['features/feature-selection'],
		see: ['feature-selection', 'cross-validation']
	},
	{
		id: 'data-leakage',
		term: { en: 'Data leakage', de: 'Data Leakage (Datenleck)' },
		definition: {
			en: 'Information in the training data that will not exist at prediction time, such as a column recorded after the outcome. Scores on the past look great and collapse in real use.',
			de: 'Information in den Trainingsdaten, die zum Vorhersagezeitpunkt nicht vorliegt, etwa eine Spalte, die erst nach dem Ergebnis erfasst wird. Auf der Vergangenheit sehen die Scores hervorragend aus, im echten Einsatz brechen sie ein.'
		},
		modules: ['features/data-leakage', 'time-series/lag-features', 'time-series/cross-validation'],
		see: ['train-test-split', 'backtest']
	},

	// Regression
	{
		id: 'loss-function',
		term: { en: 'Loss function', de: 'Verlustfunktion (Loss)' },
		definition: {
			en: 'A number that says how wrong the model’s predictions are for given parameters. Fitting means finding the parameters with the lowest loss.',
			de: 'Eine Zahl, die angibt, wie falsch die Vorhersagen des Modells bei gegebenen Parametern sind. Anpassen heißt, die Parameter mit dem kleinsten Verlust zu finden.'
		},
		modules: ['regression/linear-regression', 'regression/loss-surface'],
		see: ['mse', 'log-loss', 'gradient-descent']
	},
	{
		id: 'mse',
		term: { en: 'Mean squared error (MSE)', de: 'Mittlerer quadratischer Fehler (MSE)' },
		definition: {
			en: 'The average of the squared residuals. Squaring punishes large misses much more than small ones.',
			de: 'Der Mittelwert der quadrierten Residuen. Das Quadrieren bestraft große Abweichungen viel stärker als kleine.'
		},
		modules: ['regression/linear-regression', 'regression/loss-surface'],
		see: ['rmse', 'mae', 'residual']
	},
	{
		id: 'rmse',
		term: {
			en: 'Root mean squared error (RMSE)',
			de: 'Wurzel des mittleren quadratischen Fehlers (RMSE)'
		},
		definition: {
			en: 'The square root of the MSE. It is in the unit of the target, so it reads as a typical size of the error.',
			de: 'Die Quadratwurzel des MSE. Sie hat die Einheit der Zielvariable und lässt sich daher als typische Fehlergröße lesen.'
		},
		modules: ['regression/linear-regression', 'regression/multiple-regression'],
		see: ['mse', 'mae']
	},
	{
		id: 'mae',
		term: { en: 'Mean absolute error (MAE)', de: 'Mittlerer absoluter Fehler (MAE)' },
		definition: {
			en: 'The average of the absolute residuals. It treats all misses in proportion to their size and is less swayed by outliers than the MSE.',
			de: 'Der Mittelwert der absoluten Residuen. Alle Abweichungen zählen proportional zu ihrer Größe, Ausreißer wirken weniger stark als beim MSE.'
		},
		modules: ['time-series/baselines', 'time-series/exponential-smoothing'],
		see: ['mse', 'rmse', 'mase']
	},
	{
		id: 'outlier',
		term: { en: 'Outlier', de: 'Ausreißer' },
		definition: {
			en: 'A data point far from the pattern of the others, for example from a data error or an unusual case. Because the MSE squares the errors, one outlier can move a least-squares fit a lot.',
			de: 'Ein Datenpunkt weit weg vom Muster der übrigen, etwa durch einen Datenfehler oder einen ungewöhnlichen Fall. Weil der MSE die Fehler quadriert, kann ein einziger Ausreißer eine Anpassung nach kleinsten Quadraten stark verschieben.'
		},
		modules: ['regression/linear-regression', 'features/feature-scaling'],
		see: ['leverage', 'mse', 'mae', 'robust-scaling']
	},
	{
		id: 'leverage',
		term: { en: 'Leverage', de: 'Hebelwirkung (Leverage)' },
		definition: {
			en: 'How strongly a point can pull a regression line towards itself. Points far from the mean of the feature have high leverage: the line tilts towards them instead of shifting as a whole.',
			de: 'Wie stark ein Punkt eine Regressionsgerade zu sich ziehen kann. Punkte weit weg vom Mittelwert des Features haben hohe Hebelwirkung: Die Gerade kippt zu ihnen hin, statt sich als Ganzes zu verschieben.'
		},
		modules: ['regression/linear-regression'],
		see: ['outlier', 'residual']
	},
	{
		id: 'r-squared',
		term: { en: 'R² (coefficient of determination)', de: 'R² (Bestimmtheitsmaß)' },
		definition: {
			en: 'The share of the target’s variance that the model explains. 1 is a perfect fit, 0 is no better than always predicting the mean, and it can be negative on new data.',
			de: 'Der Anteil der Varianz der Zielvariable, den das Modell erklärt. 1 ist eine perfekte Anpassung, 0 nicht besser als immer den Mittelwert vorherzusagen, auf neuen Daten kann der Wert negativ sein.'
		},
		modules: [
			'regression/linear-regression',
			'regression/multiple-regression',
			'evaluation/baselines'
		],
		see: ['mse', 'residual', 'baseline']
	},
	{
		id: 'residual',
		term: { en: 'Residual', de: 'Residuum (Residual)' },
		definition: {
			en: 'The difference between an observed value and the model’s prediction for it. The residuals show what the model has not captured.',
			de: 'Die Differenz zwischen einem beobachteten Wert und der Vorhersage des Modells dafür. Die Residuen zeigen, was das Modell nicht erfasst hat.'
		},
		modules: ['regression/linear-regression', 'time-series/decomposition'],
		see: ['mse', 'ordinary-least-squares']
	},
	{
		id: 'coefficient',
		term: { en: 'Coefficient', de: 'Koeffizient' },
		definition: {
			en: 'The number that multiplies a feature in a linear model. It says how much the prediction changes when that feature rises by one unit and the others stay fixed.',
			de: 'Die Zahl, mit der ein Feature in einem linearen Modell multipliziert wird. Sie gibt an, wie stark sich die Vorhersage ändert, wenn das Feature um eine Einheit steigt und die anderen gleich bleiben.'
		},
		modules: [
			'regression/multiple-regression',
			'regression/ridge-lasso',
			'explainability/misleading-coefficients'
		],
		see: ['weight', 'ordinary-least-squares', 'standardised-coefficient']
	},
	{
		id: 'gradient-descent',
		term: { en: 'Gradient descent', de: 'Gradientenabstieg (Gradient Descent)' },
		definition: {
			en: 'Repeatedly step the parameters in the direction that lowers the loss fastest, which is against the gradient. It is how most models without a closed form are fitted.',
			de: 'Die Parameter werden immer wieder in die Richtung bewegt, in der der Verlust am schnellsten sinkt, also entgegen dem Gradienten. So werden die meisten Modelle ohne geschlossene Lösung angepasst.'
		},
		modules: [
			'regression/loss-surface',
			'regression/linear-regression',
			'neural-networks/optimizers'
		],
		see: ['learning-rate', 'loss-function', 'local-minimum']
	},
	{
		id: 'learning-rate',
		term: { en: 'Learning rate', de: 'Lernrate (Learning Rate)' },
		definition: {
			en: 'The step size of gradient descent. Too small and it crawls, too large and it overshoots and may diverge.',
			de: 'Die Schrittweite des Gradientenabstiegs. Ist sie zu klein, kriecht das Verfahren, ist sie zu groß, schießt es über das Ziel hinaus und kann divergieren.'
		},
		modules: ['regression/loss-surface', 'neural-networks/optimizers'],
		see: ['gradient-descent', 'standardisation']
	},
	{
		id: 'ordinary-least-squares',
		term: { en: 'Ordinary least squares (OLS)', de: 'Methode der kleinsten Quadrate (OLS)' },
		definition: {
			en: 'Fitting a linear model by minimising the sum of squared residuals. It has a closed-form solution, so no iteration is needed.',
			de: 'Das Anpassen eines linearen Modells durch Minimieren der Summe der quadrierten Residuen. Es gibt eine geschlossene Lösung, Iteration ist nicht nötig.'
		},
		modules: ['regression/linear-regression', 'regression/multiple-regression'],
		see: ['mse', 'residual', 'gradient-descent']
	},
	{
		id: 'loss-surface',
		term: { en: 'Loss surface', de: 'Verlustlandschaft (Loss Surface)' },
		definition: {
			en: 'The loss drawn as a height over the model’s parameters. Gradient descent is a walk downhill on this landscape.',
			de: 'Der Verlust als Höhe über den Parametern des Modells aufgetragen. Gradientenabstieg ist ein Weg bergab auf dieser Landschaft.'
		},
		modules: ['regression/loss-surface'],
		see: ['gradient-descent', 'local-minimum']
	},
	{
		id: 'multicollinearity',
		term: { en: 'Multicollinearity', de: 'Multikollinearität' },
		definition: {
			en: 'Two or more features that are strongly correlated with each other. Their individual coefficients become unstable and hard to interpret, even if predictions stay fine.',
			de: 'Zwei oder mehr Features, die stark miteinander korrelieren. Ihre einzelnen Koeffizienten werden instabil und schwer zu deuten, auch wenn die Vorhersagen gut bleiben.'
		},
		modules: [
			'regression/multiple-regression',
			'regression/ridge-lasso',
			'explainability/misleading-coefficients'
		],
		see: ['coefficient', 'ridge', 'dummy-variable-trap']
	},
	{
		id: 'partial-dependence',
		term: { en: 'Partial dependence', de: 'Partielle Abhängigkeit' },
		definition: {
			en: 'How a model’s average prediction changes with one feature while the other features keep their observed values. For a linear model it is a straight line with that feature’s weight as its slope.',
			de: 'Wie sich die mittlere Vorhersage eines Modells mit einem Feature ändert, während die übrigen Features ihre beobachteten Werte behalten. Bei einem linearen Modell ist das eine Gerade mit dem Gewicht dieses Features als Steigung.'
		},
		modules: ['explainability/partial-dependence', 'regression/multiple-regression'],
		see: ['ice-curve', 'ale-plot', 'coefficient', 'multicollinearity']
	},
	{
		id: 'regularisation',
		term: { en: 'Regularisation', de: 'Regularisierung' },
		definition: {
			en: 'A penalty on large weights added to the loss, so the model stays simpler. It trades a little training error for less overfitting.',
			de: 'Ein Strafterm für große Gewichte, der zum Verlust addiert wird und das Modell einfacher hält. Er tauscht etwas Trainingsfehler gegen weniger Überanpassung.'
		},
		modules: ['regression/ridge-lasso', 'deep-learning/regularization'],
		see: ['ridge', 'lasso', 'overfitting']
	},
	{
		id: 'ridge',
		term: { en: 'Ridge regression', de: 'Ridge-Regression' },
		definition: {
			en: 'Linear regression with a penalty on the sum of squared weights (L2). It shrinks all weights towards zero but rarely sets one exactly to zero.',
			de: 'Lineare Regression mit einem Strafterm auf die Summe der quadrierten Gewichte (L2). Alle Gewichte schrumpfen Richtung null, werden aber selten exakt null.'
		},
		modules: ['regression/ridge-lasso'],
		see: ['lasso', 'regularisation', 'multicollinearity']
	},
	{
		id: 'lasso',
		term: { en: 'Lasso regression', de: 'Lasso-Regression' },
		definition: {
			en: 'Linear regression with a penalty on the sum of absolute weights (L1). It can set weights exactly to zero, so it also selects features.',
			de: 'Lineare Regression mit einem Strafterm auf die Summe der Beträge der Gewichte (L1). Sie kann Gewichte exakt auf null setzen und wählt so auch Features aus.'
		},
		modules: ['regression/ridge-lasso'],
		see: ['ridge', 'regularisation', 'feature-selection']
	},
	{
		id: 'overfitting',
		term: { en: 'Overfitting', de: 'Überanpassung (Overfitting)' },
		definition: {
			en: 'A model that has learned the noise of its training data along with the pattern. Its training error is low, but it does worse on new data.',
			de: 'Ein Modell, das mit dem Muster auch das Rauschen seiner Trainingsdaten gelernt hat. Sein Trainingsfehler ist klein, auf neuen Daten schneidet es aber schlechter ab.'
		},
		modules: ['regression/polynomial-regression', 'evaluation/bias-variance'],
		see: ['underfitting', 'regularisation', 'cross-validation']
	},
	{
		id: 'underfitting',
		term: { en: 'Underfitting', de: 'Unteranpassung (Underfitting)' },
		definition: {
			en: 'A model that is too simple to capture the pattern, so its error is high on the training data and on new data alike.',
			de: 'Ein Modell, das zu einfach ist, um das Muster zu erfassen. Sein Fehler ist auf den Trainingsdaten wie auf neuen Daten hoch.'
		},
		modules: ['regression/polynomial-regression', 'evaluation/bias-variance'],
		see: ['overfitting', 'bias-error']
	},

	// Classification
	{
		id: 'logistic-regression',
		term: { en: 'Logistic regression', de: 'Logistische Regression' },
		definition: {
			en: 'A classifier that passes a linear score through the sigmoid to get a probability for a class. Despite the name, it is used for classification, not for predicting numbers.',
			de: 'Ein Klassifikator, der einen linearen Score durch die Sigmoid-Funktion schickt und so eine Wahrscheinlichkeit für eine Klasse erhält. Trotz des Namens dient er der Klassifikation, nicht der Vorhersage von Zahlen.'
		},
		modules: ['classification/logistic-regression'],
		see: ['sigmoid', 'log-loss', 'decision-boundary']
	},
	{
		id: 'sigmoid',
		term: { en: 'Sigmoid function', de: 'Sigmoid-Funktion' },
		definition: {
			en: 'An S-shaped function that squeezes any number into the range between 0 and 1. It turns a linear score into a probability.',
			de: 'Eine S-förmige Funktion, die jede Zahl in den Bereich zwischen 0 und 1 presst. Sie macht aus einem linearen Score eine Wahrscheinlichkeit.'
		},
		modules: ['classification/logistic-regression', 'neural-networks/activations-xor'],
		see: ['logistic-regression', 'activation-function', 'softmax']
	},
	{
		id: 'log-loss',
		term: { en: 'Log loss (cross-entropy)', de: 'Log-Loss (Kreuzentropie)' },
		definition: {
			en: 'The loss for predicted probabilities: it is small when the model gave a high probability to what happened, and grows steeply for confident wrong answers.',
			de: 'Der Verlust für vorhergesagte Wahrscheinlichkeiten: Er ist klein, wenn das Modell dem tatsächlichen Ergebnis eine hohe Wahrscheinlichkeit gab, und wächst steil bei selbstsicheren Fehlern.'
		},
		modules: ['classification/logistic-regression', 'neural-networks/mlp-digits'],
		see: ['logistic-regression', 'loss-function', 'softmax']
	},
	{
		id: 'decision-boundary',
		term: { en: 'Decision boundary', de: 'Entscheidungsgrenze (Decision Boundary)' },
		definition: {
			en: 'The line or surface in feature space where the predicted class changes. Different models draw it differently: straight, stepwise or curved.',
			de: 'Die Linie oder Fläche im Merkmalsraum, an der die vorhergesagte Klasse wechselt. Verschiedene Modelle zeichnen sie unterschiedlich: gerade, stufig oder gekrümmt.'
		},
		modules: [
			'classification/logistic-regression',
			'classification/knn',
			'neural-networks/activations-xor'
		],
		see: ['logistic-regression', 'knn', 'svm-margin']
	},
	{
		id: 'knn',
		term: { en: 'k-nearest neighbours (k-NN)', de: 'k-nächste Nachbarn (k-NN)' },
		definition: {
			en: 'Predict a new point from its k closest training points: the majority class, or the average for numbers. A small k gives a ragged boundary, a large k a smooth one.',
			de: 'Sage einen neuen Punkt anhand seiner k nächsten Trainingspunkte vorher: die Mehrheitsklasse oder bei Zahlen den Mittelwert. Ein kleines k ergibt eine zerklüftete Grenze, ein großes k eine glatte.'
		},
		modules: ['classification/knn', 'features/feature-scaling', 'features/distance-measures'],
		see: ['decision-boundary', 'standardisation', 'distance-measure']
	},
	{
		id: 'decision-tree',
		term: { en: 'Decision tree', de: 'Entscheidungsbaum (Decision Tree)' },
		definition: {
			en: 'A model built from a cascade of yes/no questions about single features. Each leaf gives the prediction for the rows that end up there.',
			de: 'Ein Modell aus einer Kaskade von Ja/Nein-Fragen zu einzelnen Features. Jedes Blatt liefert die Vorhersage für die Zeilen, die dort landen.'
		},
		modules: ['classification/decision-tree', 'classification/forest-boosting'],
		see: ['gini-impurity', 'information-gain', 'random-forest']
	},
	{
		id: 'gini-impurity',
		term: { en: 'Gini impurity', de: 'Gini-Unreinheit (Gini Impurity)' },
		definition: {
			en: 'How mixed the classes in a node are: 0 when all rows share one class, largest when the classes are evenly mixed. A tree picks the split that lowers it most.',
			de: 'Wie gemischt die Klassen in einem Knoten sind: 0, wenn alle Zeilen zur selben Klasse gehören, am größten bei gleichmäßiger Mischung. Der Baum wählt den Split, der sie am stärksten senkt.'
		},
		modules: ['classification/decision-tree'],
		see: ['entropy', 'information-gain', 'decision-tree']
	},
	{
		id: 'entropy',
		term: { en: 'Entropy', de: 'Entropie (Entropy)' },
		definition: {
			en: 'Another measure of how mixed the classes in a node are, based on the surprise of drawing a random row’s class. It is 0 for a pure node.',
			de: 'Ein weiteres Maß dafür, wie gemischt die Klassen in einem Knoten sind, basierend auf der Überraschung beim Ziehen der Klasse einer zufälligen Zeile. Für einen reinen Knoten ist sie 0.'
		},
		modules: ['classification/decision-tree'],
		see: ['gini-impurity', 'information-gain']
	},
	{
		id: 'information-gain',
		term: { en: 'Information gain', de: 'Informationsgewinn (Information Gain)' },
		definition: {
			en: 'The drop in impurity from a split: the parent node’s impurity minus the size-weighted impurity of its children. The best split has the largest gain.',
			de: 'Der Rückgang der Unreinheit durch einen Split: Unreinheit des Elternknotens minus die nach Größe gewichtete Unreinheit der Kinder. Der beste Split hat den größten Gewinn.'
		},
		modules: ['classification/decision-tree'],
		see: ['gini-impurity', 'entropy']
	},
	{
		id: 'bootstrap',
		term: { en: 'Bootstrap sample', de: 'Bootstrap-Stichprobe (Bootstrap Sample)' },
		definition: {
			en: 'A random sample drawn from the training rows with replacement, as large as the original. Some rows appear several times, others not at all.',
			de: 'Eine Zufallsstichprobe aus den Trainingszeilen mit Zurücklegen, so groß wie das Original. Manche Zeilen kommen mehrfach vor, andere gar nicht.'
		},
		modules: ['classification/forest-boosting'],
		see: ['bagging', 'random-forest']
	},
	{
		id: 'bagging',
		term: { en: 'Bagging', de: 'Bagging' },
		definition: {
			en: 'Train many models, each on its own bootstrap sample, and average their predictions or let them vote. It reduces variance.',
			de: 'Trainiere viele Modelle, jedes auf einer eigenen Bootstrap-Stichprobe, und mittle ihre Vorhersagen oder lass sie abstimmen. Das senkt die Varianz.'
		},
		modules: ['classification/forest-boosting'],
		see: ['bootstrap', 'random-forest', 'variance-model']
	},
	{
		id: 'random-forest',
		term: { en: 'Random forest', de: 'Random Forest' },
		definition: {
			en: 'Many deep decision trees, each grown on a bootstrap sample and with random feature choices at each split, whose votes are combined. Single trees overfit, their average much less.',
			de: 'Viele tiefe Entscheidungsbäume, jeder auf einer Bootstrap-Stichprobe und mit zufälliger Feature-Auswahl bei jedem Split gewachsen, deren Stimmen zusammengeführt werden. Einzelne Bäume überanpassen, ihr Durchschnitt viel weniger.'
		},
		modules: ['classification/forest-boosting'],
		see: ['bagging', 'decision-tree', 'boosting']
	},
	{
		id: 'boosting',
		term: { en: 'Boosting', de: 'Boosting' },
		definition: {
			en: 'Add small, simple models one after another, each one focusing on what the previous ones still get wrong. Together they form a strong model.',
			de: 'Kleine, einfache Modelle werden nacheinander hinzugefügt, jedes konzentriert sich auf das, was die vorherigen noch falsch machen. Zusammen ergeben sie ein starkes Modell.'
		},
		modules: ['classification/forest-boosting'],
		see: ['random-forest', 'decision-tree', 'learning-rate']
	},
	{
		id: 'support-vector',
		term: { en: 'Support vector', de: 'Stützvektor (Support Vector)' },
		definition: {
			en: 'A training point on or inside the margin. Only these points decide where the boundary of a support vector machine lies; the others could be removed without changing it.',
			de: 'Ein Trainingspunkt auf oder innerhalb des Rands. Nur diese Punkte bestimmen, wo die Grenze einer Support Vector Machine liegt; die übrigen könnten entfallen, ohne sie zu ändern.'
		},
		modules: ['classification/svm'],
		see: ['svm-margin', 'svm-c']
	},
	{
		id: 'svm-margin',
		term: { en: 'Margin', de: 'Rand (Margin)' },
		definition: {
			en: 'The width of the empty street between the decision boundary and the closest points of each class. A support vector machine looks for the widest one.',
			de: 'Die Breite der leeren Straße zwischen der Entscheidungsgrenze und den nächsten Punkten jeder Klasse. Eine Support Vector Machine sucht die breiteste.'
		},
		modules: ['classification/svm'],
		see: ['support-vector', 'svm-c', 'decision-boundary']
	},
	{
		id: 'kernel-trick',
		term: { en: 'Kernel (SVM)', de: 'Kernel (SVM)' },
		definition: {
			en: 'A function that measures similarity between points and lets a support vector machine draw curved boundaries, as if it had added many new features, without computing them.',
			de: 'Eine Funktion, die die Ähnlichkeit zwischen Punkten misst und einer Support Vector Machine gekrümmte Grenzen erlaubt, als hätte sie viele neue Features hinzugefügt, ohne sie auszurechnen.'
		},
		modules: ['classification/svm'],
		see: ['svm-gamma', 'svm-margin']
	},
	{
		id: 'svm-c',
		term: { en: 'C (SVM)', de: 'C (SVM)' },
		definition: {
			en: 'The hyperparameter that sets how costly a margin violation is. A small C allows a wide street with some mistakes, a large C insists on classifying every point right.',
			de: 'Der Hyperparameter, der festlegt, wie teuer eine Verletzung des Rands ist. Ein kleines C erlaubt eine breite Straße mit einigen Fehlern, ein großes C besteht darauf, jeden Punkt richtig zu klassifizieren.'
		},
		modules: ['classification/svm', 'evaluation/hyperparameter-search'],
		see: ['svm-margin', 'svm-gamma', 'hyperparameter']
	},
	{
		id: 'svm-gamma',
		term: { en: 'Gamma (γ)', de: 'Gamma (γ)' },
		definition: {
			en: 'The hyperparameter of the RBF kernel that sets how far a single point’s influence reaches. A large gamma gives tight, wiggly boundaries around single points.',
			de: 'Der Hyperparameter des RBF-Kernels, der festlegt, wie weit der Einfluss eines einzelnen Punkts reicht. Ein großes Gamma ergibt enge, wellige Grenzen um einzelne Punkte.'
		},
		modules: ['evaluation/hyperparameter-search', 'classification/svm'],
		see: ['svm-c', 'kernel-trick', 'overfitting']
	},
	{
		id: 'naive-bayes',
		term: { en: 'Naive Bayes', de: 'Naive Bayes' },
		definition: {
			en: 'A classifier that combines the prior of each class with per-feature probabilities, naively assuming the features are independent given the class. Fast and surprisingly good for text.',
			de: 'Ein Klassifikator, der die A-priori-Wahrscheinlichkeit jeder Klasse mit Wahrscheinlichkeiten pro Feature verbindet und dabei naiv annimmt, dass die Features bei gegebener Klasse unabhängig sind. Schnell und für Text erstaunlich gut.'
		},
		modules: ['classification/naive-bayes'],
		see: ['laplace-smoothing', 'gaussian-naive-bayes']
	},
	{
		id: 'laplace-smoothing',
		term: { en: 'Laplace smoothing', de: 'Laplace-Glättung (Laplace Smoothing)' },
		definition: {
			en: 'Add a small count to every word in every class so that no probability is exactly zero. Otherwise one unseen word would wipe out the whole product.',
			de: 'Zu jedem Wort in jeder Klasse wird eine kleine Zahl addiert, sodass keine Wahrscheinlichkeit exakt null ist. Sonst würde ein einziges ungesehenes Wort das ganze Produkt auslöschen.'
		},
		modules: ['classification/naive-bayes'],
		see: ['naive-bayes']
	},
	{
		id: 'gaussian-naive-bayes',
		term: { en: 'Gaussian naive Bayes', de: 'Gaußsches Naive Bayes (Gaussian Naive Bayes)' },
		definition: {
			en: 'Naive Bayes for continuous features: per class and feature a normal distribution (a bell curve) with the class mean and standard deviation. Multiplied, the bells give upright ellipses, so any correlation between features within a class is ignored.',
			de: 'Naive Bayes für stetige Features: je Klasse und Feature eine Normalverteilung (eine Glockenkurve) mit Mittelwert und Standardabweichung der Klasse. Multipliziert ergeben die Glocken aufrechte Ellipsen, eine Korrelation der Features innerhalb einer Klasse wird also ignoriert.'
		},
		modules: ['classification/naive-bayes'],
		see: ['naive-bayes', 'gaussian-mixture']
	},

	// Evaluation
	{
		id: 'confusion-matrix',
		term: { en: 'Confusion matrix', de: 'Konfusionsmatrix (Confusion Matrix)' },
		definition: {
			en: 'A table that counts predictions against reality: true positives, false positives, false negatives and true negatives. All the usual classification scores are computed from it.',
			de: 'Eine Tabelle, die Vorhersagen und Wirklichkeit gegenüberstellt: richtig positive, falsch positive, falsch negative und richtig negative. Alle üblichen Klassifikationsmaße lassen sich daraus berechnen.'
		},
		modules: ['evaluation/threshold'],
		see: ['precision', 'recall', 'accuracy']
	},
	{
		id: 'accuracy',
		term: { en: 'Accuracy', de: 'Genauigkeit (Accuracy)' },
		definition: {
			en: 'The share of all predictions that are correct. It misleads when one class is rare: always saying “no” can score 99%.',
			de: 'Der Anteil aller Vorhersagen, die richtig sind. Sie täuscht, wenn eine Klasse selten ist: Immer „nein“ zu sagen kann 99 % erreichen.'
		},
		modules: ['evaluation/threshold', 'evaluation/baselines', 'neural-networks/mlp-digits'],
		see: ['confusion-matrix', 'precision', 'recall', 'balanced-accuracy', 'baseline']
	},
	{
		id: 'balanced-accuracy',
		term: { en: 'Balanced accuracy', de: 'Balancierte Genauigkeit' },
		definition: {
			en: 'The mean of the recall of each class; for two classes, (recall + specificity) / 2. Every rule that ignores the features scores 0.5, however rare one class is, so it does not reward always predicting the majority.',
			de: 'Der Mittelwert des Recalls jeder Klasse, bei zwei Klassen (Recall + Spezifität) / 2. Jede Regel, die die Features ignoriert, erreicht 0,5, egal wie selten eine Klasse ist. Immer die Mehrheit vorherzusagen wird also nicht belohnt.'
		},
		modules: ['evaluation/baselines'],
		see: ['accuracy', 'recall', 'baseline']
	},
	{
		id: 'baseline',
		term: { en: 'Baseline (dummy model)', de: 'Baseline (Dummy-Modell)' },
		definition: {
			en: 'A model that ignores the features: it predicts the mean, the median or the majority class, or guesses with the class shares (scikit-learn’s DummyRegressor and DummyClassifier). A real model is only as good as its margin over the baseline.',
			de: 'Ein Modell, das die Features ignoriert: Es sagt den Mittelwert, den Median oder die häufigste Klasse voraus oder rät mit den Klassenanteilen (DummyRegressor und DummyClassifier in scikit-learn). Ein echtes Modell ist nur so gut wie sein Vorsprung vor der Baseline.'
		},
		modules: ['evaluation/baselines', 'time-series/baselines'],
		see: ['r-squared', 'accuracy', 'balanced-accuracy', 'naive-forecast']
	},
	{
		id: 'precision',
		term: { en: 'Precision', de: 'Präzision (Precision)' },
		definition: {
			en: 'Of everything the model flagged as positive, the share that really is positive. It falls when the model raises too many false alarms.',
			de: 'Von allem, was das Modell als positiv markiert hat, der Anteil, der wirklich positiv ist. Sie sinkt, wenn das Modell zu viele Fehlalarme auslöst.'
		},
		modules: ['evaluation/threshold'],
		see: ['recall', 'f1-score', 'threshold']
	},
	{
		id: 'recall',
		term: { en: 'Recall (sensitivity)', de: 'Trefferquote (Recall, Sensitivität)' },
		definition: {
			en: 'Of everything that really is positive, the share the model found. It falls when the model misses real cases.',
			de: 'Von allem, was wirklich positiv ist, der Anteil, den das Modell gefunden hat. Sie sinkt, wenn das Modell echte Fälle übersieht.'
		},
		modules: ['evaluation/threshold'],
		see: ['precision', 'f1-score', 'roc-curve']
	},
	{
		id: 'f1-score',
		term: { en: 'F1 score', de: 'F1-Score' },
		definition: {
			en: 'The harmonic mean of precision and recall. It is high only when both are high, so one cannot hide behind the other.',
			de: 'Das harmonische Mittel aus Präzision und Trefferquote. Er ist nur hoch, wenn beide hoch sind, sodass sich keine hinter der anderen verstecken kann.'
		},
		modules: ['evaluation/threshold'],
		see: ['precision', 'recall']
	},
	{
		id: 'threshold',
		term: { en: 'Decision threshold', de: 'Schwellenwert (Threshold)' },
		definition: {
			en: 'The score or probability above which the model says “positive”. Moving it trades false alarms against missed cases without retraining the model.',
			de: 'Der Score oder die Wahrscheinlichkeit, ab der das Modell „positiv“ sagt. Wer ihn verschiebt, tauscht Fehlalarme gegen übersehene Fälle, ohne das Modell neu zu trainieren.'
		},
		modules: ['evaluation/threshold'],
		see: ['precision', 'recall', 'roc-curve']
	},
	{
		id: 'roc-curve',
		term: { en: 'ROC curve', de: 'ROC-Kurve' },
		definition: {
			en: 'A curve of the true-positive rate against the false-positive rate for every possible threshold. The closer it hugs the top-left corner, the better the model separates the classes.',
			de: 'Eine Kurve der Richtig-positiv-Rate gegen die Falsch-positiv-Rate für jeden möglichen Schwellenwert. Je näher sie an der linken oberen Ecke verläuft, desto besser trennt das Modell die Klassen.'
		},
		modules: ['evaluation/threshold'],
		see: ['auc', 'threshold', 'recall']
	},
	{
		id: 'auc',
		term: { en: 'Area under the curve (AUC)', de: 'Fläche unter der Kurve (AUC)' },
		definition: {
			en: 'The area under the ROC curve. It equals the chance that a random positive row gets a higher score than a random negative one: 1 is perfect, 0.5 is guessing.',
			de: 'Die Fläche unter der ROC-Kurve. Sie entspricht der Wahrscheinlichkeit, dass eine zufällige positive Zeile einen höheren Score erhält als eine zufällige negative: 1 ist perfekt, 0,5 ist Raten.'
		},
		modules: ['evaluation/threshold'],
		see: ['roc-curve', 'precision-recall-curve']
	},
	{
		id: 'precision-recall-curve',
		term: {
			en: 'Precision–recall curve and average precision (AP)',
			de: 'Precision-Recall-Kurve und Average Precision (AP)'
		},
		definition: {
			en: 'Precision against recall for every possible threshold. It ignores the true negatives, so with a rare positive class it shows false alarms that the ROC curve hides. Its baseline is the share of positives; the average precision summarises it in one number.',
			de: 'Präzision gegen Recall für jeden möglichen Schwellenwert. Sie ignoriert die richtig Negativen und zeigt bei einer seltenen positiven Klasse daher Fehlalarme, die die ROC-Kurve verbirgt. Ihre Grundlinie ist der Anteil der Positiven; die Average Precision fasst sie in einer Zahl zusammen.'
		},
		modules: ['evaluation/threshold'],
		see: ['roc-curve', 'precision', 'recall']
	},
	{
		id: 'misclassification-cost',
		term: { en: 'Misclassification cost', de: 'Fehlklassifikationskosten' },
		definition: {
			en: 'A price for each kind of mistake, e.g. a missed defect worth ten false alarms. The best threshold is then the one with the lowest total cost, not the best accuracy or F1.',
			de: 'Ein Preis für jede Fehlerart, etwa ein übersehener Defekt, der zehn Fehlalarme wert ist. Der beste Schwellenwert ist dann der mit den geringsten Gesamtkosten, nicht der mit der besten Genauigkeit oder dem besten F1.'
		},
		modules: ['evaluation/threshold'],
		see: ['threshold', 'confusion-matrix']
	},
	{
		id: 'cross-validation',
		term: { en: 'Cross-validation', de: 'Kreuzvalidierung' },
		definition: {
			en: 'Split the training data into k folds, fit on k − 1 of them and score on the remaining one, k times over. The mean score estimates how the model does on data it has not seen.',
			de: 'Teile die Trainingsdaten in k Teile (Folds), passe das Modell auf k − 1 davon an und bewerte es auf dem übrigen, k-mal. Der mittlere Score schätzt, wie gut das Modell auf ungesehenen Daten ist.'
		},
		modules: ['evaluation/cross-validation', 'features/feature-selection'],
		see: ['overfitting', 'stratified-k-fold', 'time-series-split']
	},
	{
		id: 'stratified-k-fold',
		term: {
			en: 'Stratified k-fold',
			de: 'Stratifizierte k-fache Kreuzvalidierung (Stratified k-Fold)'
		},
		definition: {
			en: 'Cross-validation in which every fold keeps the same class proportions as the whole data. This matters when one class is rare.',
			de: 'Kreuzvalidierung, bei der jeder Fold dieselben Klassenanteile hat wie die gesamten Daten. Das ist wichtig, wenn eine Klasse selten ist.'
		},
		modules: ['evaluation/hyperparameter-search'],
		see: ['cross-validation']
	},
	{
		id: 'learning-curve',
		term: { en: 'Learning curve', de: 'Lernkurve (Learning Curve)' },
		definition: {
			en: 'Training and validation error plotted against the amount of training data. A big gap that stays open points to overfitting, two high curves close together to underfitting.',
			de: 'Trainings- und Validierungsfehler aufgetragen über der Menge an Trainingsdaten. Eine große, bleibende Lücke deutet auf Überanpassung, zwei hohe, eng beieinander liegende Kurven auf Unteranpassung.'
		},
		modules: ['evaluation/bias-variance'],
		see: ['overfitting', 'underfitting', 'validation-curve']
	},
	{
		id: 'validation-curve',
		term: { en: 'Validation curve', de: 'Validierungskurve' },
		definition: {
			en: 'Training and cross-validated error plotted against one hyperparameter, such as the degree of a polynomial. The training error keeps falling; the lowest point of the validation error is the setting to choose.',
			de: 'Trainings- und kreuzvalidierter Fehler aufgetragen über einem Hyperparameter, etwa dem Grad eines Polynoms. Der Trainingsfehler fällt immer weiter, der tiefste Punkt des Validierungsfehlers ist die Einstellung, die du wählst.'
		},
		modules: ['evaluation/cross-validation', 'classification/svm'],
		see: ['hyperparameter', 'cross-validation', 'learning-curve']
	},
	{
		id: 'hyperparameter',
		term: { en: 'Hyperparameter', de: 'Hyperparameter' },
		definition: {
			en: 'A setting you choose before training, such as k, the tree depth or C. Unlike the weights, the fit does not learn it; you compare values with cross-validation.',
			de: 'Eine Einstellung, die du vor dem Training wählst, etwa k, die Baumtiefe oder C. Anders als die Gewichte wird sie nicht beim Anpassen gelernt; du vergleichst Werte per Kreuzvalidierung.'
		},
		modules: ['evaluation/hyperparameter-search'],
		see: ['grid-search', 'cross-validation']
	},
	{
		id: 'grid-search',
		term: { en: 'Grid search', de: 'Rastersuche (Grid Search)' },
		definition: {
			en: 'Try every combination from a grid of hyperparameter values, score each by cross-validation and keep the best. It is thorough, but the cost multiplies with every added hyperparameter.',
			de: 'Probiere jede Kombination aus einem Raster von Hyperparameterwerten aus, bewerte sie per Kreuzvalidierung und behalte die beste. Das ist gründlich, doch der Aufwand vervielfacht sich mit jedem weiteren Hyperparameter.'
		},
		modules: ['evaluation/hyperparameter-search'],
		see: ['hyperparameter', 'cross-validation', 'random-search']
	},
	{
		id: 'random-search',
		term: { en: 'Random search', de: 'Zufallssuche (Random Search)' },
		definition: {
			en: 'Draw hyperparameter combinations at random, often log-uniform, and score each by cross-validation. With the same budget as a grid it tries many more values of each hyperparameter, and its chance of a good draw does not shrink as hyperparameters are added.',
			de: 'Ziehe Kombinationen von Hyperparametern zufällig, oft log-gleichverteilt, und bewerte jede per Kreuzvalidierung. Mit demselben Budget wie ein Raster probiert sie viel mehr Werte jedes Hyperparameters aus, und ihre Chance auf eine gute Ziehung sinkt nicht, wenn Hyperparameter hinzukommen.'
		},
		modules: ['evaluation/hyperparameter-search'],
		see: ['grid-search', 'hyperparameter']
	},
	{
		id: 'bias-error',
		term: { en: 'Bias (systematic error)', de: 'Bias (systematischer Fehler)' },
		definition: {
			en: 'The error that remains even when you average over many training sets, because the model is too simple for the true pattern. Not to be confused with a neuron’s bias term.',
			de: 'Der Fehler, der auch nach Mittelung über viele Trainingsdatensätze bleibt, weil das Modell für das wahre Muster zu einfach ist. Nicht zu verwechseln mit dem Bias-Term eines Neurons.'
		},
		modules: ['evaluation/bias-variance'],
		see: ['variance-model', 'underfitting', 'bias-neuron']
	},
	{
		id: 'variance-model',
		term: { en: 'Variance (of a model)', de: 'Varianz (eines Modells)' },
		definition: {
			en: 'How much a model’s predictions change when it is trained on a different sample of the data. Flexible models have high variance.',
			de: 'Wie stark sich die Vorhersagen eines Modells ändern, wenn es auf einer anderen Stichprobe der Daten trainiert wird. Flexible Modelle haben eine hohe Varianz.'
		},
		modules: ['evaluation/bias-variance'],
		see: ['bias-error', 'overfitting', 'bagging']
	},
	{
		id: 'bias-variance-tradeoff',
		term: {
			en: 'Bias–variance trade-off',
			de: 'Bias-Varianz-Kompromiss (Bias-Variance Trade-off)'
		},
		definition: {
			en: 'The expected error splits into bias squared, variance and noise. A more flexible model lowers bias but raises variance, so the best model sits in between.',
			de: 'Der erwartete Fehler setzt sich aus Bias zum Quadrat, Varianz und Rauschen zusammen. Ein flexibleres Modell senkt den Bias, erhöht aber die Varianz, das beste Modell liegt dazwischen.'
		},
		modules: ['evaluation/bias-variance'],
		see: ['bias-error', 'variance-model', 'irreducible-error']
	},
	{
		id: 'irreducible-error',
		term: { en: 'Irreducible error (noise)', de: 'Nicht reduzierbarer Fehler (Rauschen)' },
		definition: {
			en: 'The part of the error that comes from randomness in the data itself. No model, however good, can get below it.',
			de: 'Der Teil des Fehlers, der aus dem Zufall in den Daten selbst stammt. Kein Modell kann, so gut es auch ist, darunter kommen.'
		},
		modules: ['evaluation/bias-variance'],
		see: ['bias-variance-tradeoff']
	},

	// Unsupervised learning
	{
		id: 'unsupervised-learning',
		term: { en: 'Unsupervised learning', de: 'Unüberwachtes Lernen (Unsupervised Learning)' },
		definition: {
			en: 'Finding structure in data that has no target column, such as groups or the directions of greatest spread. There is no right answer to check against.',
			de: 'Das Finden von Struktur in Daten ohne Zielspalte, etwa Gruppen oder die Richtungen größter Streuung. Es gibt keine richtige Antwort, gegen die man prüfen könnte.'
		},
		modules: ['clustering/k-means', 'dimensionality-reduction/pca'],
		see: ['clustering', 'pca']
	},
	{
		id: 'clustering',
		term: { en: 'Clustering', de: 'Clustering' },
		definition: {
			en: 'Grouping rows so that those in the same group are similar and those in different groups are not. The groups are not given in advance.',
			de: 'Das Gruppieren von Zeilen, sodass Zeilen in derselben Gruppe ähnlich sind und solche in verschiedenen Gruppen nicht. Die Gruppen sind nicht vorgegeben.'
		},
		modules: ['clustering/k-means', 'clustering/dbscan', 'clustering/hierarchical'],
		see: ['k-means', 'dbscan', 'hierarchical-clustering']
	},
	{
		id: 'k-means',
		term: { en: 'K-Means', de: 'K-Means' },
		definition: {
			en: 'A clustering method that alternates between assigning each point to its nearest centroid and moving each centroid to the mean of its points, until nothing changes.',
			de: 'Ein Clustering-Verfahren, das abwechselnd jeden Punkt dem nächsten Zentroiden zuordnet und jeden Zentroiden auf den Mittelwert seiner Punkte setzt, bis sich nichts mehr ändert.'
		},
		modules: ['clustering/k-means'],
		see: ['centroid', 'inertia', 'elbow-method']
	},
	{
		id: 'centroid',
		term: { en: 'Centroid', de: 'Zentroid (Centroid)' },
		definition: {
			en: 'The centre of a cluster, the mean of all its points. K-Means describes each cluster by its centroid.',
			de: 'Der Mittelpunkt eines Clusters, also der Mittelwert all seiner Punkte. K-Means beschreibt jeden Cluster durch seinen Zentroiden.'
		},
		modules: ['clustering/k-means'],
		see: ['k-means', 'inertia']
	},
	{
		id: 'inertia',
		term: { en: 'Inertia', de: 'Inertia (Trägheit)' },
		definition: {
			en: 'The sum of squared distances from each point to its centroid. K-Means tries to make it small, but it always falls as k grows, so it cannot pick k alone.',
			de: 'Die Summe der quadrierten Abstände jedes Punkts zu seinem Zentroiden. K-Means will sie klein machen, doch sie sinkt mit wachsendem k immer, sie allein kann also k nicht wählen.'
		},
		modules: ['clustering/k-means', 'clustering/cluster-quality'],
		see: ['elbow-method', 'centroid']
	},
	{
		id: 'elbow-method',
		term: { en: 'Elbow method', de: 'Ellenbogenmethode (Elbow Method)' },
		definition: {
			en: 'Plot the inertia against k and look for the bend where adding another cluster stops paying off. It is a hint, and the bend is often not sharp.',
			de: 'Trage die Inertia über k auf und suche den Knick, ab dem ein weiterer Cluster sich nicht mehr lohnt. Das ist ein Hinweis, und der Knick ist oft nicht scharf.'
		},
		modules: ['clustering/k-means', 'clustering/cluster-quality'],
		see: ['inertia', 'silhouette', 'gap-statistic']
	},
	{
		id: 'silhouette',
		term: { en: 'Silhouette score', de: 'Silhouettenkoeffizient (Silhouette Score)' },
		definition: {
			en: 'For each point, how much closer it is to its own cluster than to the nearest other one, averaged over all points. It runs from −1 to 1; higher means better separated clusters.',
			de: 'Für jeden Punkt, wie viel näher er seinem eigenen Cluster ist als dem nächsten anderen, gemittelt über alle Punkte. Er reicht von −1 bis 1; höher heißt besser getrennte Cluster.'
		},
		modules: ['clustering/cluster-quality', 'clustering/k-means', 'clustering/hierarchical'],
		see: ['elbow-method', 'clustering', 'calinski-harabasz', 'davies-bouldin']
	},
	{
		id: 'gap-statistic',
		term: { en: 'Gap statistic', de: 'Gap-Statistik' },
		definition: {
			en: 'Compares the log inertia of K-Means on the data with its mean on uniform random reference data in the same box. It picks the smallest k whose gap is not clearly beaten by k + 1, and it can answer k = 1.',
			de: 'Vergleicht die logarithmierte Inertia von K-Means auf den Daten mit ihrem Mittel auf gleichverteilten zufälligen Referenzdaten im selben Kasten. Sie wählt das kleinste k, dessen Lücke von k + 1 nicht deutlich übertroffen wird, und kann auch k = 1 antworten.'
		},
		modules: ['clustering/cluster-quality'],
		see: ['elbow-method', 'inertia', 'silhouette']
	},
	{
		id: 'calinski-harabasz',
		term: { en: 'Calinski–Harabasz index', de: 'Calinski-Harabasz-Index' },
		definition: {
			en: 'The spread between the cluster centres divided by the spread within the clusters, each per degree of freedom. Higher means tighter, better separated clusters; it does not depend on the unit.',
			de: 'Die Streuung zwischen den Clustermitten geteilt durch die Streuung innerhalb der Cluster, jeweils pro Freiheitsgrad. Höher heißt engere, besser getrennte Cluster; er hängt nicht von der Einheit ab.'
		},
		modules: ['clustering/cluster-quality'],
		see: ['silhouette', 'davies-bouldin', 'inertia']
	},
	{
		id: 'davies-bouldin',
		term: { en: 'Davies–Bouldin index', de: 'Davies-Bouldin-Index' },
		definition: {
			en: 'For each cluster, the worst ratio of the two spreads to the distance between the centres, over all other clusters, averaged. Lower is better, 0 is the minimum.',
			de: 'Für jeden Cluster das schlechteste Verhältnis der beiden Streuungen zum Abstand der Mitten, über alle anderen Cluster, gemittelt. Niedriger ist besser, 0 ist das Minimum.'
		},
		modules: ['clustering/cluster-quality'],
		see: ['silhouette', 'calinski-harabasz']
	},
	{
		id: 'dbscan',
		term: { en: 'DBSCAN', de: 'DBSCAN' },
		definition: {
			en: 'A clustering method that grows clusters through dense regions: points within a radius of each other join up. It finds curved clusters and labels sparse points as noise.',
			de: 'Ein Clustering-Verfahren, das Cluster durch dichte Bereiche wachsen lässt: Punkte innerhalb eines Radius zueinander schließen sich an. Es findet gekrümmte Cluster und markiert dünn besiedelte Punkte als Rauschen.'
		},
		modules: ['clustering/dbscan'],
		see: ['core-point', 'k-means', 'optics', 'hdbscan']
	},
	{
		id: 'hdbscan',
		term: { en: 'HDBSCAN', de: 'HDBSCAN' },
		definition: {
			en: 'A hierarchical version of DBSCAN: it builds the clusters for every radius at once, as a tree, and keeps those that stay stable over the widest range of radii. So dense and sparse groups can both be found, and no ε has to be chosen.',
			de: 'Eine hierarchische Variante von DBSCAN: Sie baut die Cluster für alle Radien zugleich als Baum auf und behält die, die über den größten Bereich von Radien stabil bleiben. So werden dichte und dünne Gruppen gefunden, und kein ε muss gewählt werden.'
		},
		modules: ['clustering/dbscan'],
		see: ['dbscan', 'optics', 'mutual-reachability', 'condensed-tree', 'hierarchical-clustering']
	},
	{
		id: 'optics',
		term: { en: 'OPTICS', de: 'OPTICS' },
		definition: {
			en: 'A relative of DBSCAN that visits the points in a special order: always the unvisited point that is easiest to reach. Its reachability plot shows dense groups as valleys and gaps as peaks, so the DBSCAN clustering for every radius can be read off one plot.',
			de: 'Ein Verwandter von DBSCAN, der die Punkte in einer besonderen Reihenfolge besucht: immer den unbesuchten Punkt, der am leichtesten zu erreichen ist. Sein Erreichbarkeitsdiagramm zeigt dichte Gruppen als Täler und Lücken als Spitzen, sodass sich die DBSCAN-Clusterung für jeden Radius aus einem Diagramm ablesen lässt.'
		},
		modules: ['clustering/dbscan'],
		see: ['dbscan', 'hdbscan', 'core-point']
	},
	{
		id: 'mutual-reachability',
		term: { en: 'Mutual reachability distance', de: 'Gegenseitige Erreichbarkeitsdistanz' },
		definition: {
			en: 'The distance HDBSCAN uses: the largest of the two points’ core distances (distance to their minPts-th nearest neighbour) and the distance between them. Two points count as close only if both sit in a crowd, so isolated points are pushed away from everything.',
			de: 'Der Abstand, mit dem HDBSCAN rechnet: der größte Wert aus den Kerndistanzen der beiden Punkte (Abstand zum minPts-ten nächsten Nachbarn) und ihrem Abstand zueinander. Zwei Punkte gelten nur als nah, wenn beide in einer dichten Gruppe sitzen; vereinzelte Punkte rücken so von allem weg.'
		},
		modules: ['clustering/dbscan'],
		see: ['hdbscan', 'core-point']
	},
	{
		id: 'condensed-tree',
		term: { en: 'Condensed tree', de: 'Verdichteter Baum (Condensed Tree)' },
		definition: {
			en: 'HDBSCAN’s summary of the clusters for every ε: a split only counts if both parts have the minimum cluster size, smaller parts just lose points. Each cluster’s stability (how long its points stay, measured in 1/ε) decides which clusters are kept.',
			de: 'Die Zusammenfassung der Cluster für jedes ε bei HDBSCAN: Eine Teilung zählt nur, wenn beide Teile die Mindestgröße haben, kleinere Teile verlieren nur Punkte. Die Stabilität jedes Clusters (wie lange seine Punkte bleiben, gemessen in 1/ε) entscheidet, welche Cluster behalten werden.'
		},
		modules: ['clustering/dbscan'],
		see: ['hdbscan', 'dendrogram']
	},
	{
		id: 'core-point',
		term: { en: 'Core point', de: 'Kernpunkt (Core Point)' },
		definition: {
			en: 'In DBSCAN, a point with at least the minimum number of neighbours within the radius. Core points spread a cluster; points reached from a core point but not dense themselves sit on its border.',
			de: 'In DBSCAN ein Punkt, der innerhalb des Radius mindestens die Mindestanzahl an Nachbarn hat. Kernpunkte breiten einen Cluster aus; Punkte, die von einem Kernpunkt erreicht werden, selbst aber nicht dicht sind, liegen am Rand.'
		},
		modules: ['clustering/dbscan'],
		see: ['dbscan']
	},
	{
		id: 'hierarchical-clustering',
		term: { en: 'Hierarchical clustering', de: 'Hierarchisches Clustering' },
		definition: {
			en: 'Start with every point as its own cluster and repeatedly merge the two closest ones. The whole merging history is kept, so you can choose the number of groups afterwards.',
			de: 'Beginne mit jedem Punkt als eigenem Cluster und verschmilz immer die beiden nächsten. Die gesamte Verschmelzungsgeschichte bleibt erhalten, sodass du die Anzahl der Gruppen erst danach wählen kannst.'
		},
		modules: ['clustering/hierarchical'],
		see: ['linkage', 'dendrogram', 'divisive-clustering', 'birch']
	},
	{
		id: 'linkage',
		term: { en: 'Linkage', de: 'Linkage (Verknüpfung)' },
		definition: {
			en: 'The rule for the distance between two clusters, such as the closest pair (single), the farthest pair (complete), the average (average) or the variance increase (Ward).',
			de: 'Die Regel für den Abstand zwischen zwei Clustern, zum Beispiel das nächste Paar (Single), das entfernteste Paar (Complete), der Durchschnitt (Average) oder der Varianzzuwachs (Ward).'
		},
		modules: ['clustering/hierarchical'],
		see: ['hierarchical-clustering', 'dendrogram']
	},
	{
		id: 'dendrogram',
		term: { en: 'Dendrogram', de: 'Dendrogramm' },
		definition: {
			en: 'A tree diagram of the merges in hierarchical clustering. The height of each join is the distance at which it happened; cutting at one height gives the clusters.',
			de: 'Ein Baumdiagramm der Verschmelzungen beim hierarchischen Clustering. Die Höhe jeder Verbindung ist der Abstand, bei dem sie stattfand; ein Schnitt auf einer Höhe liefert die Cluster.'
		},
		modules: ['clustering/hierarchical'],
		see: ['hierarchical-clustering', 'linkage']
	},
	{
		id: 'divisive-clustering',
		term: { en: 'Divisive clustering', de: 'Divisives Clustering' },
		definition: {
			en: 'Hierarchical clustering from the top: start with all points in one group and keep splitting a group in two. Bisecting K-Means always splits the group with the largest spread by 2-means; like merging, it never takes a split back.',
			de: 'Hierarchisches Clustering von oben: Beginne mit allen Punkten in einer Gruppe und teile immer wieder eine Gruppe in zwei. Bisecting K-Means teilt immer die Gruppe mit der größten Streuung per 2-Means; wie beim Verschmelzen wird keine Teilung zurückgenommen.'
		},
		modules: ['clustering/hierarchical'],
		see: ['hierarchical-clustering', 'k-means', 'dendrogram']
	},
	{
		id: 'birch',
		term: { en: 'BIRCH', de: 'BIRCH' },
		definition: {
			en: 'A clustering method that reads the data once and keeps only summaries (clustering features) in a balanced tree, the CF tree. A new point joins the closest summary if its radius stays within a threshold, otherwise it opens a new one; a global step such as Ward linkage then groups the summaries into clusters.',
			de: 'Ein Clustering-Verfahren, das die Daten einmal liest und nur Zusammenfassungen (Clustering-Features) in einem balancierten Baum behält, dem CF-Baum. Ein neuer Punkt kommt in die nächste Zusammenfassung, wenn ihr Radius innerhalb einer Schwelle bleibt, sonst eröffnet er eine neue; ein globaler Schritt wie Ward-Linkage fasst die Zusammenfassungen dann zu Clustern zusammen.'
		},
		modules: ['clustering/birch'],
		see: ['clustering-feature', 'hierarchical-clustering', 'k-means']
	},
	{
		id: 'clustering-feature',
		term: { en: 'Clustering feature (CF)', de: 'Clustering-Feature (CF)' },
		definition: {
			en: 'The summary of a group of points that BIRCH keeps: the count N, the linear sum LS and the sum of squares SS. Centre and radius follow from it, and two summaries are merged by adding them, without the points.',
			de: 'Die Zusammenfassung einer Gruppe von Punkten, die BIRCH behält: die Anzahl N, die lineare Summe LS und die Quadratsumme SS. Zentrum und Radius folgen daraus, und zwei Zusammenfassungen verschmelzen durch Addieren, ohne die Punkte.'
		},
		modules: ['clustering/birch'],
		see: ['birch']
	},
	{
		id: 'gaussian-mixture',
		term: { en: 'Gaussian mixture model', de: 'Gaußsches Mischmodell (Gaussian Mixture)' },
		definition: {
			en: 'A model that describes the data as a blend of several bell-shaped clusters, each with its own centre, spread and tilt. Every point gets a probability of belonging to each cluster.',
			de: 'Ein Modell, das die Daten als Mischung mehrerer glockenförmiger Cluster beschreibt, jeder mit eigenem Zentrum, eigener Streuung und Neigung. Jeder Punkt erhält eine Wahrscheinlichkeit für jeden Cluster.'
		},
		modules: ['clustering/gaussian-mixture', 'clustering/k-means'],
		see: ['em-algorithm', 'k-means', 'aic-bic']
	},
	{
		id: 'adjusted-rand-index',
		term: { en: 'Adjusted Rand index', de: 'Adjusted Rand Index' },
		definition: {
			en: 'How well a clustering agrees with a known grouping of the same points, counted over all pairs and corrected for chance. 1 is the same grouping, whatever the cluster numbers; about 0 is no better than random.',
			de: 'Wie gut ein Clustering mit einer bekannten Gruppierung derselben Punkte übereinstimmt, gezählt über alle Paare und um den Zufall bereinigt. 1 ist dieselbe Gruppierung, egal wie die Cluster nummeriert sind; etwa 0 ist nicht besser als Zufall.'
		},
		modules: ['clustering/cluster-quality', 'clustering/k-means', 'clustering/dbscan'],
		see: ['normalized-mutual-information', 'k-means', 'gaussian-mixture']
	},
	{
		id: 'normalized-mutual-information',
		term: {
			en: 'Normalised mutual information (NMI)',
			de: 'Normalisierte Transinformation (NMI)'
		},
		definition: {
			en: 'How much a point’s cluster tells you about its known group, scaled from 0 (nothing) to 1 (the same grouping). It averages homogeneity (each cluster holds one group) and completeness (each group sits in one cluster). It is not corrected for chance and grows with the number of clusters.',
			de: 'Wie viel der Cluster eines Punkts über seine bekannte Gruppe verrät, skaliert von 0 (nichts) bis 1 (dieselbe Gruppierung). Sie mittelt Homogenität (jeder Cluster enthält eine Gruppe) und Vollständigkeit (jede Gruppe liegt in einem Cluster). Sie ist nicht um den Zufall bereinigt und wächst mit der Zahl der Cluster.'
		},
		modules: ['clustering/cluster-quality'],
		see: ['adjusted-rand-index', 'adjusted-mutual-information']
	},
	{
		id: 'adjusted-mutual-information',
		term: {
			en: 'Adjusted mutual information (AMI)',
			de: 'Adjustierte Transinformation (AMI)'
		},
		definition: {
			en: 'The normalised mutual information corrected for chance: it subtracts the mutual information that random groupings with the same cluster sizes would reach. 1 is the same grouping, about 0 is chance, whatever the number of clusters.',
			de: 'Die normalisierte Transinformation, um den Zufall bereinigt: Sie zieht die Transinformation ab, die zufällige Gruppierungen mit denselben Clustergrößen erreichen würden. 1 ist dieselbe Gruppierung, etwa 0 ist Zufall, egal wie viele Cluster es gibt.'
		},
		modules: ['clustering/cluster-quality'],
		see: ['normalized-mutual-information', 'adjusted-rand-index']
	},
	{
		id: 'mean-shift',
		term: { en: 'Mean shift', de: 'Mean Shift' },
		definition: {
			en: 'A clustering method that puts a window of fixed radius (the bandwidth) on every point and moves each window to the mean of the points inside it until it stops. The windows end on the density peaks, and each peak is a cluster, so the number of clusters is not chosen in advance.',
			de: 'Ein Clustering-Verfahren, das auf jeden Punkt ein Fenster mit festem Radius (der Bandbreite) setzt und jedes Fenster auf den Mittelwert der Punkte darin verschiebt, bis es stehen bleibt. Die Fenster landen auf den Dichtegipfeln, und jeder Gipfel ist ein Cluster. Die Anzahl der Cluster wird also nicht vorher gewählt.'
		},
		modules: ['clustering/clustering-playground'],
		see: ['bandwidth', 'dbscan', 'k-means']
	},
	{
		id: 'bandwidth',
		term: { en: 'Bandwidth', de: 'Bandbreite (Bandwidth)' },
		definition: {
			en: 'The radius of the window in mean shift (more generally, the width of a smoothing kernel). Small values find many small peaks, large values merge them into a few.',
			de: 'Der Radius des Fensters bei Mean Shift (allgemein die Breite eines Glättungskerns). Kleine Werte finden viele kleine Gipfel, große verschmelzen sie zu wenigen.'
		},
		modules: ['clustering/clustering-playground'],
		see: ['mean-shift']
	},
	{
		id: 'spectral-clustering',
		term: { en: 'Spectral clustering', de: 'Spektrales Clustering' },
		definition: {
			en: 'Clustering through a similarity graph: connect each point with its nearest neighbours, place the points using the eigenvectors of the graph Laplacian, and run K-Means there. Points that are connected through the graph end up close together, so rings and curved shapes can be separated.',
			de: 'Clustering über einen Ähnlichkeitsgraphen: Verbinde jeden Punkt mit seinen nächsten Nachbarn, platziere die Punkte mithilfe der Eigenvektoren der Laplace-Matrix des Graphen und lass dort K-Means laufen. Punkte, die über den Graphen verbunden sind, landen dicht beieinander, so lassen sich Ringe und gekrümmte Formen trennen.'
		},
		modules: ['clustering/clustering-playground'],
		see: ['clustering', 'k-means']
	},
	{
		id: 'em-algorithm',
		term: { en: 'EM algorithm', de: 'EM-Algorithmus' },
		definition: {
			en: 'Expectation–maximisation alternates two steps: estimate how much each point belongs to each cluster, then refit the clusters with those weights. It repeats until the fit stops improving.',
			de: 'Expectation-Maximization wechselt zwei Schritte: schätzen, wie stark jeder Punkt zu jedem Cluster gehört, dann die Cluster mit diesen Gewichten neu anpassen. Das wiederholt sich, bis sich die Anpassung nicht mehr verbessert.'
		},
		modules: ['clustering/gaussian-mixture'],
		see: ['gaussian-mixture', 'k-means']
	},
	{
		id: 'covariance-type',
		term: { en: 'Covariance type', de: 'Kovarianztyp (covariance type)' },
		definition: {
			en: 'The shape a Gaussian mixture allows its clusters: spherical (circles), diagonal (ellipses along the axes), tied (one tilted ellipse shared by all) or full (each its own tilted ellipse). Freer shapes fit better but cost more parameters.',
			de: 'Die Form, die ein Gaußsches Mischmodell seinen Clustern erlaubt: sphärisch (Kreise), diagonal (Ellipsen entlang der Achsen), gebunden (eine geneigte Ellipse für alle) oder voll (jeder seine eigene geneigte Ellipse). Freiere Formen passen besser, kosten aber mehr Parameter.'
		},
		modules: ['clustering/gaussian-mixture'],
		see: ['gaussian-mixture', 'aic-bic']
	},
	{
		id: 'pca',
		term: { en: 'Principal component analysis (PCA)', de: 'Hauptkomponentenanalyse (PCA)' },
		definition: {
			en: 'Rotate the data to new axes, ordered by how much variance each captures. Keeping only the first few axes compresses the data with as little loss as possible.',
			de: 'Die Daten werden auf neue Achsen gedreht, geordnet danach, wie viel Varianz jede erfasst. Wer nur die ersten Achsen behält, komprimiert die Daten mit möglichst geringem Verlust.'
		},
		modules: ['dimensionality-reduction/pca', 'deep-learning/autoencoder'],
		see: ['principal-component', 'explained-variance']
	},
	{
		id: 'principal-component',
		term: { en: 'Principal component', de: 'Hauptkomponente (Principal Component)' },
		definition: {
			en: 'One of the new axes found by PCA. The first points in the direction of greatest variance, each next one is perpendicular to the earlier ones. With p features there are p of them: the eigenvectors of the p × p covariance matrix.',
			de: 'Eine der neuen Achsen, die PCA findet. Die erste zeigt in die Richtung der größten Varianz, jede weitere steht senkrecht auf den früheren. Bei p Merkmalen gibt es p davon: die Eigenvektoren der p × p-Kovarianzmatrix.'
		},
		modules: ['dimensionality-reduction/pca'],
		see: ['pca', 'explained-variance']
	},
	{
		id: 'explained-variance',
		term: { en: 'Explained variance', de: 'Erklärte Varianz (Explained Variance)' },
		definition: {
			en: 'The share of the data’s total variance that a principal component, or a set of them, captures. It tells you how many components you need to keep.',
			de: 'Der Anteil der Gesamtvarianz der Daten, den eine Hauptkomponente oder mehrere zusammen erfassen. Er sagt dir, wie viele Komponenten du behalten musst.'
		},
		modules: ['dimensionality-reduction/pca'],
		see: ['pca', 'principal-component']
	},
	{
		id: 't-sne',
		term: { en: 't-SNE', de: 't-SNE' },
		definition: {
			en: 'A method that draws high-dimensional data as a 2-D map on which neighbours stay neighbours. It keeps who is close to whom, not the sizes of groups or the distances between them.',
			de: 'Ein Verfahren, das hochdimensionale Daten als 2-D-Karte zeichnet, auf der Nachbarn Nachbarn bleiben. Es erhält, wer wem nahe ist, nicht die Größe von Gruppen oder die Abstände zwischen ihnen.'
		},
		modules: ['dimensionality-reduction/t-sne'],
		see: ['perplexity', 'kl-divergence', 'pca', 'umap']
	},
	{
		id: 'umap',
		term: { en: 'UMAP', de: 'UMAP' },
		definition: {
			en: 'Uniform manifold approximation and projection: a 2-D map like t-SNE, built from a graph of each point’s nearest neighbours and laid out by pulling neighbours together and pushing random points apart. n_neighbors sets how local the graph is, min_dist how tightly points may pack.',
			de: 'Uniform Manifold Approximation and Projection: eine 2-D-Karte wie bei t-SNE, gebaut aus einem Graphen der nächsten Nachbarn jedes Punkts und ausgelegt, indem Nachbarn zusammengezogen und zufällige Punkte abgestoßen werden. n_neighbors bestimmt, wie lokal der Graph ist, min_dist, wie eng Punkte sich drängen dürfen.'
		},
		modules: ['dimensionality-reduction/umap', 'dimensionality-reduction/t-sne'],
		see: ['t-sne', 'neighbour-graph', 'negative-sampling', 'min-dist']
	},
	{
		id: 'neighbour-graph',
		term: { en: 'Neighbour graph (fuzzy graph)', de: 'Nachbarschaftsgraph (unscharfer Graph)' },
		definition: {
			en: 'The first step of UMAP: every point is tied to its n_neighbors nearest points, the nearest with weight 1 and the others less, so that each point’s weights add up to the same total. Both directions are then joined, so two points are tied if either picked the other.',
			de: 'Der erste Schritt von UMAP: Jeder Punkt wird mit seinen n_neighbors nächsten Punkten verbunden, der nächste mit Gewicht 1 und die anderen schwächer, sodass die Gewichte jedes Punkts dieselbe Summe ergeben. Danach werden beide Richtungen verbunden, sodass zwei Punkte verbunden sind, wenn einer den anderen gewählt hat.'
		},
		modules: ['dimensionality-reduction/umap'],
		see: ['umap', 'knn']
	},
	{
		id: 'negative-sampling',
		term: { en: 'Negative sampling', de: 'Negative Sampling' },
		definition: {
			en: 'Pushing a point away from a few points drawn at random instead of from every other point. UMAP pairs every pull along an edge with 5 such pushes, so its work grows with the number of edges, not with the number of pairs.',
			de: 'Einen Punkt von ein paar zufällig gezogenen Punkten wegdrücken statt von allen anderen. UMAP kombiniert jeden Zug entlang einer Kante mit 5 solchen Stößen, sodass sein Aufwand mit der Zahl der Kanten wächst, nicht mit der Zahl der Paare.'
		},
		modules: ['dimensionality-reduction/umap'],
		see: ['umap']
	},
	{
		id: 'min-dist',
		term: { en: 'min_dist', de: 'min_dist' },
		definition: {
			en: 'The setting of UMAP that says how close two points may get on the map before they count as fully similar. Small values let groups pack into dense clumps, large values spread them out; which groups form barely changes.',
			de: 'Die Einstellung von UMAP, die sagt, wie nah sich zwei Punkte auf der Karte kommen dürfen, bevor sie als völlig ähnlich gelten. Kleine Werte lassen Gruppen zu dichten Klumpen zusammenrücken, große verteilen sie; welche Gruppen entstehen, ändert sich kaum.'
		},
		modules: ['dimensionality-reduction/umap'],
		see: ['umap']
	},
	{
		id: 'perplexity',
		term: { en: 'Perplexity', de: 'Perplexität (Perplexity)' },
		definition: {
			en: 'The setting of t-SNE that says about how many neighbours count for each point. Small values keep only the closest few, large values let the map keep more of the coarse layout.',
			de: 'Die Einstellung von t-SNE, die ungefähr sagt, wie viele Nachbarn für jeden Punkt zählen. Kleine Werte behalten nur die nächsten paar, große lassen die Karte mehr von der groben Anordnung erhalten.'
		},
		modules: ['dimensionality-reduction/t-sne'],
		see: ['t-sne']
	},
	{
		id: 'kl-divergence',
		term: { en: 'KL divergence', de: 'KL-Divergenz' },
		definition: {
			en: 'Kullback–Leibler divergence: how much one probability distribution differs from another, 0 if they are equal. t-SNE minimises it between the neighbourhoods in the data and on the map.',
			de: 'Kullback-Leibler-Divergenz: wie stark sich eine Wahrscheinlichkeitsverteilung von einer anderen unterscheidet, 0, wenn sie gleich sind. t-SNE macht sie zwischen den Nachbarschaften in den Daten und auf der Karte möglichst klein.'
		},
		modules: ['dimensionality-reduction/t-sne'],
		see: ['t-sne', 'log-loss']
	},

	// Time series
	{
		id: 'time-series',
		term: { en: 'Time series', de: 'Zeitreihe (Time Series)' },
		definition: {
			en: 'Values recorded in time order, such as daily rentals. The order matters: neighbouring values are related, and the model must never see the future.',
			de: 'Werte in zeitlicher Reihenfolge, etwa tägliche Ausleihen. Die Reihenfolge zählt: Benachbarte Werte hängen zusammen, und das Modell darf die Zukunft nie sehen.'
		},
		modules: ['time-series/decomposition', 'time-series/baselines'],
		see: ['trend', 'seasonality', 'time-series-split']
	},
	{
		id: 'trend',
		term: { en: 'Trend', de: 'Trend' },
		definition: {
			en: 'The slow, long-term direction of a series, such as rentals growing year after year.',
			de: 'Die langsame, langfristige Richtung einer Zeitreihe, etwa Ausleihen, die Jahr für Jahr wachsen.'
		},
		modules: ['time-series/decomposition', 'time-series/prophet'],
		see: ['seasonality', 'decomposition', 'changepoint']
	},
	{
		id: 'seasonality',
		term: { en: 'Seasonality', de: 'Saisonalität (Seasonality)' },
		definition: {
			en: 'A pattern that repeats with a fixed period, such as a yearly cycle or a weekly one with quiet Sundays.',
			de: 'Ein Muster, das sich mit fester Periode wiederholt, etwa ein Jahreszyklus oder ein Wochenzyklus mit ruhigen Sonntagen.'
		},
		modules: ['time-series/decomposition', 'time-series/prophet'],
		see: ['trend', 'decomposition', 'fourier-terms']
	},
	{
		id: 'decomposition',
		term: { en: 'Decomposition', de: 'Zerlegung (Decomposition)' },
		definition: {
			en: 'Splitting a series into trend, seasonal part and residual. Additively they are summed, multiplicatively they are multiplied, which suits seasons that grow with the level.',
			de: 'Das Aufteilen einer Zeitreihe in Trend, saisonalen Anteil und Rest. Additiv werden sie summiert, multiplikativ multipliziert, was zu Saisonmustern passt, die mit dem Niveau wachsen.'
		},
		modules: ['time-series/decomposition'],
		see: ['trend', 'seasonality', 'residual', 'holt-winters']
	},
	{
		id: 'naive-forecast',
		term: { en: 'Naive and seasonal naive forecast', de: 'Naive und saisonal-naive Prognose' },
		definition: {
			en: 'Naive: tomorrow equals today. Seasonal naive: tomorrow equals the same day one period ago. They are simple baselines that any real model has to beat.',
			de: 'Naiv: Morgen ist wie heute. Saisonal-naiv: Morgen ist wie derselbe Tag eine Periode zuvor. Das sind einfache Vergleichswerte, die jedes echte Modell schlagen muss.'
		},
		modules: ['time-series/baselines'],
		see: ['mase', 'seasonality']
	},
	{
		id: 'mase',
		term: {
			en: 'Mean absolute scaled error (MASE)',
			de: 'Mittlerer absoluter skalierter Fehler (MASE)'
		},
		definition: {
			en: 'The forecast error divided by the error of the naive forecast. Below 1 beats the naive rule, above 1 does worse; it also compares across series of different scale.',
			de: 'Der Prognosefehler geteilt durch den Fehler der naiven Prognose. Unter 1 schlägt das die naive Regel, über 1 ist es schlechter; außerdem lassen sich Reihen mit unterschiedlichem Maßstab vergleichen.'
		},
		modules: ['time-series/baselines', 'time-series/exponential-smoothing'],
		see: ['naive-forecast', 'mae']
	},
	{
		id: 'exponential-smoothing',
		term: { en: 'Exponential smoothing', de: 'Exponentielle Glättung (Exponential Smoothing)' },
		definition: {
			en: 'A forecast that is a weighted average of the past in which older values count exponentially less. A smoothing weight sets how quickly the past is forgotten.',
			de: 'Eine Prognose als gewichteter Durchschnitt der Vergangenheit, in dem ältere Werte exponentiell weniger zählen. Ein Glättungsgewicht bestimmt, wie schnell die Vergangenheit vergessen wird.'
		},
		modules: ['time-series/exponential-smoothing'],
		see: ['holt-winters', 'naive-forecast']
	},
	{
		id: 'holt-winters',
		term: { en: 'Holt–Winters', de: 'Holt-Winters' },
		definition: {
			en: 'Exponential smoothing extended with a trend and a seasonal part, each with its own smoothing weight. It updates level, trend and season with every new value. The season is either an amount added to the level or, when the swing grows with the level, a factor it is multiplied by.',
			de: 'Exponentielle Glättung, erweitert um einen Trend und einen saisonalen Anteil, jeweils mit eigenem Glättungsgewicht. Bei jedem neuen Wert werden Niveau, Trend und Saison aktualisiert. Die Saison ist entweder ein Betrag, der zum Niveau addiert wird, oder, wenn der Ausschlag mit dem Niveau wächst, ein Faktor, mit dem es multipliziert wird.'
		},
		modules: ['time-series/exponential-smoothing'],
		see: ['exponential-smoothing', 'trend', 'seasonality', 'decomposition']
	},
	{
		id: 'stationarity',
		term: { en: 'Stationarity', de: 'Stationarität (Stationarity)' },
		definition: {
			en: 'A series is stationary when its mean, spread and autocorrelation do not change over time. A series with a trend is not, which is why ARIMA differences it first.',
			de: 'Eine Zeitreihe ist stationär, wenn sich Mittelwert, Streuung und Autokorrelation im Zeitverlauf nicht ändern. Eine Reihe mit Trend ist es nicht, weshalb ARIMA sie zuerst differenziert.'
		},
		modules: ['time-series/arima'],
		see: ['differencing', 'arima']
	},
	{
		id: 'differencing',
		term: { en: 'Differencing', de: 'Differenzenbildung (Differencing)' },
		definition: {
			en: 'Replacing each value by its change from the previous one. It removes a trend or a wandering level and often makes a series stationary.',
			de: 'Jeder Wert wird durch seine Änderung gegenüber dem vorherigen ersetzt. Das entfernt einen Trend oder ein wanderndes Niveau und macht eine Reihe oft stationär.'
		},
		modules: ['time-series/arima'],
		see: ['stationarity', 'arima']
	},
	{
		id: 'acf',
		term: { en: 'Autocorrelation (ACF)', de: 'Autokorrelation (ACF)' },
		definition: {
			en: 'The correlation of a series with itself shifted by a number of steps (the lag). The ACF chart shows it for every lag and reveals memory and seasons.',
			de: 'Die Korrelation einer Zeitreihe mit sich selbst, um eine Anzahl Schritte (den Lag) verschoben. Das ACF-Diagramm zeigt sie für jeden Lag und macht Gedächtnis und Saisonen sichtbar.'
		},
		modules: ['time-series/arima'],
		see: ['pacf', 'arima', 'lag-feature']
	},
	{
		id: 'pacf',
		term: { en: 'Partial autocorrelation (PACF)', de: 'Partielle Autokorrelation (PACF)' },
		definition: {
			en: 'The correlation at a lag that remains after removing the effect of the shorter lags in between. It helps to read off the AR order of an ARIMA model.',
			de: 'Die Korrelation bei einem Lag, die übrig bleibt, nachdem der Einfluss der dazwischenliegenden kürzeren Lags herausgerechnet wurde. Sie hilft, die AR-Ordnung eines ARIMA-Modells abzulesen.'
		},
		modules: ['time-series/arima'],
		see: ['acf', 'arima']
	},
	{
		id: 'arima',
		term: { en: 'ARIMA', de: 'ARIMA' },
		definition: {
			en: 'A model that predicts a differenced series from its own past values (AR) and past errors (MA). Its three orders p, d and q set how many of each and how often to difference.',
			de: 'Ein Modell, das eine differenzierte Zeitreihe aus ihren eigenen vergangenen Werten (AR) und vergangenen Fehlern (MA) vorhersagt. Die drei Ordnungen p, d und q legen fest, wie viele davon genutzt und wie oft differenziert wird.'
		},
		modules: ['time-series/arima'],
		see: ['differencing', 'acf', 'pacf', 'aic-bic']
	},
	{
		id: 'over-differencing',
		term: { en: 'Over-differencing', de: 'Überdifferenzierung (Over-differencing)' },
		definition: {
			en: 'Differencing a series that is already stationary. It adds noise and leaves a strongly negative autocorrelation at lag 1 (near −0.5 or below), and the MA part of the model is pushed to the edge of invertibility.',
			de: 'Das Differenzieren einer Reihe, die schon stationär ist. Es fügt Rauschen hinzu und hinterlässt eine stark negative Autokorrelation bei Lag 1 (nahe −0,5 oder darunter), und der MA-Teil des Modells wird an den Rand der Invertierbarkeit gedrückt.'
		},
		modules: ['time-series/arima'],
		see: ['differencing', 'stationarity', 'acf']
	},
	{
		id: 'aic-bic',
		term: { en: 'AIC and BIC', de: 'AIC und BIC' },
		definition: {
			en: 'Scores that reward a good fit but charge a penalty for every extra parameter; lower is better. BIC penalises complexity harder than AIC. They compare models of different size, such as ARIMA orders or the number of mixture components.',
			de: 'Kennzahlen, die eine gute Anpassung belohnen, aber jeden zusätzlichen Parameter bestrafen; kleiner ist besser. BIC bestraft Komplexität stärker als AIC. Sie vergleichen Modelle unterschiedlicher Größe, etwa ARIMA-Ordnungen oder die Zahl der Mischkomponenten.'
		},
		modules: ['time-series/arima', 'clustering/gaussian-mixture'],
		see: ['arima', 'gaussian-mixture', 'overfitting']
	},
	{
		id: 'changepoint',
		term: { en: 'Changepoint', de: 'Changepoint (Trendbruch)' },
		definition: {
			en: 'A moment at which the slope of the trend is allowed to change. With a few changepoints, the trend becomes a bendable line made of connected pieces.',
			de: 'Ein Zeitpunkt, an dem sich die Steigung des Trends ändern darf. Mit einigen Changepoints wird der Trend zu einer biegsamen Linie aus verbundenen Stücken.'
		},
		modules: ['time-series/prophet'],
		see: ['trend', 'fourier-terms', 'changepoint-prior-scale']
	},
	{
		id: 'changepoint-prior-scale',
		term: {
			en: 'Changepoint prior scale',
			de: 'Changepoint-Prior-Skala (changepoint prior scale)'
		},
		definition: {
			en: 'Prophet’s knob for how much the trend may bend. Prophet places many candidate changepoints and puts a Laplace prior with this scale on their slope changes, which works like a lasso penalty: a small scale switches most of them off. The default is 0.05.',
			de: 'Prophets Regler dafür, wie stark der Trend knicken darf. Prophet setzt viele Kandidaten-Changepoints und legt auf ihre Steigungsänderungen einen Laplace-Prior mit dieser Skala, der wie eine Lasso-Strafe wirkt: Eine kleine Skala schaltet die meisten ab. Der Standard ist 0,05.'
		},
		modules: ['time-series/prophet'],
		see: ['changepoint', 'lasso']
	},
	{
		id: 'fourier-terms',
		term: { en: 'Fourier terms', de: 'Fourier-Terme' },
		definition: {
			en: 'Pairs of sine and cosine waves with the season’s period and its multiples. Added as columns, they let a linear model draw a smooth seasonal curve; more terms allow sharper shapes.',
			de: 'Paare aus Sinus- und Kosinuswellen mit der Periode der Saison und ihren Vielfachen. Als Spalten hinzugefügt, lassen sie ein lineares Modell eine glatte Saisonkurve zeichnen; mehr Terme erlauben schärfere Formen.'
		},
		modules: ['time-series/prophet'],
		see: ['seasonality', 'changepoint']
	},
	{
		id: 'lag-feature',
		term: { en: 'Lag feature', de: 'Lag-Feature' },
		definition: {
			en: 'A column holding the value of the series a number of steps earlier, such as yesterday or a week ago. It turns forecasting into an ordinary regression problem.',
			de: 'Eine Spalte mit dem Wert der Zeitreihe, der eine Anzahl Schritte zurückliegt, etwa gestern oder vor einer Woche. Sie macht die Prognose zu einem gewöhnlichen Regressionsproblem.'
		},
		modules: ['time-series/lag-features'],
		see: ['rolling-mean', 'recursive-forecast', 'acf']
	},
	{
		id: 'rolling-mean',
		term: { en: 'Rolling mean', de: 'Gleitender Mittelwert (Rolling Mean)' },
		definition: {
			en: 'The average of the last few values, recomputed at every step. As a feature, it must only use values from before the day being predicted.',
			de: 'Der Durchschnitt der letzten paar Werte, bei jedem Schritt neu berechnet. Als Feature darf er nur Werte aus der Zeit vor dem vorhergesagten Tag nutzen.'
		},
		modules: ['time-series/lag-features', 'time-series/decomposition'],
		see: ['lag-feature', 'data-leakage']
	},
	{
		id: 'recursive-forecast',
		term: { en: 'Recursive forecast', de: 'Rekursive Prognose (Recursive Forecast)' },
		definition: {
			en: 'Forecasting several steps ahead by predicting one step and feeding that prediction back in as the next lag. Errors can pile up the further out you go.',
			de: 'Mehrere Schritte vorauszusagen, indem man einen Schritt vorhersagt und diese Vorhersage als nächsten Lag wieder einspeist. Fehler können sich aufschaukeln, je weiter man vorausschaut.'
		},
		modules: ['time-series/lag-features'],
		see: ['lag-feature', 'direct-forecast', 'backtest']
	},
	{
		id: 'direct-forecast',
		term: { en: 'Direct forecast', de: 'Direkte Prognose (Direct Forecast)' },
		definition: {
			en: 'Forecasting several steps ahead with one model per horizon: the model for h days ahead is trained on what was known h days before each target. No prediction is fed back, so errors cannot pile up, but every model has to learn its own horizon.',
			de: 'Mehrere Schritte vorauszusagen mit einem Modell pro Horizont: Das Modell für h Tage im Voraus lernt aus dem, was h Tage vor jedem Zieltag bekannt war. Keine Vorhersage wird zurückgeführt, Fehler können sich also nicht aufschaukeln, aber jedes Modell muss seinen Horizont selbst lernen.'
		},
		modules: ['time-series/lag-features'],
		see: ['recursive-forecast', 'lag-feature']
	},
	{
		id: 'backtest',
		term: { en: 'Backtest', de: 'Backtest' },
		definition: {
			en: 'Pretend to be at a past date, forecast what came next and compare it with what really happened. A leaky feature can make a backtest look far better than real use.',
			de: 'So tun, als stünde man an einem früheren Datum, die Folgezeit vorhersagen und mit dem vergleichen, was wirklich geschah. Ein Feature mit Datenleck kann einen Backtest weit besser aussehen lassen als den echten Einsatz.'
		},
		modules: ['time-series/lag-features', 'time-series/cross-validation'],
		see: ['time-series-split', 'data-leakage']
	},
	{
		id: 'time-series-split',
		term: { en: 'Time series split', de: 'Zeitreihen-Split (Time Series Split)' },
		definition: {
			en: 'Cross-validation in which every fold trains on the past and tests on the period right after it. Shuffled folds would let the model train on the future.',
			de: 'Kreuzvalidierung, bei der jeder Fold auf der Vergangenheit trainiert und auf dem direkt folgenden Zeitraum testet. Gemischte Folds würden das Modell auf der Zukunft trainieren lassen.'
		},
		modules: ['time-series/cross-validation'],
		see: ['cross-validation', 'backtest']
	},
	{
		id: 'cv-gap',
		term: {
			en: 'Gap (time series cross-validation)',
			de: 'Lücke (Kreuzvalidierung für Zeitreihen)'
		},
		definition: {
			en: 'Rows left out between the training and the test part of a time-ordered fold. If a target spans h steps, such as the total of the next 7 days, the last h − 1 training rows already contain values from after the first test forecast; a gap of h − 1 removes them. A larger gap only makes the training data older than real use would.',
			de: 'Zeilen, die zwischen dem Trainings- und dem Testteil eines zeitlich geordneten Folds ausgelassen werden. Umfasst ein Ziel h Schritte, etwa die Summe der nächsten 7 Tage, enthalten die letzten h − 1 Trainingszeilen schon Werte nach der ersten Testprognose; eine Lücke von h − 1 entfernt sie. Eine größere Lücke macht die Trainingsdaten nur älter, als sie im echten Einsatz wären.'
		},
		modules: ['time-series/cross-validation'],
		see: ['time-series-split', 'data-leakage']
	},

	// Neural networks
	{
		id: 'perceptron',
		term: { en: 'Perceptron', de: 'Perzeptron (Perceptron)' },
		definition: {
			en: 'A single artificial neuron that outputs one class if its weighted sum is above zero and the other if not. The perceptron rule nudges the weights after every misclassified sample.',
			de: 'Ein einzelnes künstliches Neuron, das eine Klasse ausgibt, wenn seine gewichtete Summe über null liegt, sonst die andere. Die Perzeptron-Regel verschiebt die Gewichte nach jeder falsch klassifizierten Probe.'
		},
		modules: ['neural-networks/perceptron'],
		see: ['neuron', 'weight', 'xor-problem']
	},
	{
		id: 'neuron',
		term: { en: 'Neuron (unit)', de: 'Neuron (Unit)' },
		definition: {
			en: 'The building block of a neural network: it computes a weighted sum of its inputs, adds a bias and passes the result through an activation function.',
			de: 'Der Baustein eines neuronalen Netzes: Es berechnet eine gewichtete Summe seiner Eingaben, addiert einen Bias und schickt das Ergebnis durch eine Aktivierungsfunktion.'
		},
		modules: ['neural-networks/perceptron', 'neural-networks/activations-xor'],
		see: ['weight', 'bias-neuron', 'activation-function']
	},
	{
		id: 'weight',
		term: { en: 'Weight', de: 'Gewicht (Weight)' },
		definition: {
			en: 'A number on a connection that scales the signal passing through it. The weights are what a network learns.',
			de: 'Eine Zahl an einer Verbindung, die das durchlaufende Signal skaliert. Die Gewichte sind das, was ein Netz lernt.'
		},
		modules: ['neural-networks/perceptron', 'neural-networks/backpropagation'],
		see: ['neuron', 'bias-neuron', 'coefficient']
	},
	{
		id: 'bias-neuron',
		term: { en: 'Bias term (of a neuron)', de: 'Bias-Term (eines Neurons)' },
		definition: {
			en: 'A number added to a neuron’s weighted sum that shifts where it switches on. It plays the role of the intercept. Not to be confused with the bias in the bias–variance trade-off.',
			de: 'Eine Zahl, die zur gewichteten Summe eines Neurons addiert wird und verschiebt, wo es anspringt. Sie spielt die Rolle des Achsenabschnitts. Nicht zu verwechseln mit dem Bias im Bias-Varianz-Kompromiss.'
		},
		modules: ['neural-networks/perceptron', 'neural-networks/activations-xor'],
		see: ['neuron', 'weight', 'bias-error']
	},
	{
		id: 'activation-function',
		term: { en: 'Activation function', de: 'Aktivierungsfunktion (Activation Function)' },
		definition: {
			en: 'The non-linear function a neuron applies to its weighted sum. Without it, stacked layers would collapse into a single linear model.',
			de: 'Die nichtlineare Funktion, die ein Neuron auf seine gewichtete Summe anwendet. Ohne sie fielen gestapelte Schichten zu einem einzigen linearen Modell zusammen.'
		},
		modules: ['neural-networks/activations-xor'],
		see: ['relu', 'sigmoid', 'hidden-layer']
	},
	{
		id: 'relu',
		term: { en: 'ReLU', de: 'ReLU' },
		definition: {
			en: 'The activation “rectified linear unit”: it outputs 0 for negative inputs and the input itself otherwise. Simple, fast and the default in most hidden layers.',
			de: 'Die Aktivierung „Rectified Linear Unit“: Sie gibt für negative Eingaben 0 aus, sonst die Eingabe selbst. Einfach, schnell und der Standard in den meisten versteckten Schichten.'
		},
		modules: [
			'neural-networks/activations-xor',
			'neural-networks/mlp-digits',
			'neural-networks/backpropagation'
		],
		see: ['activation-function', 'sigmoid', 'vanishing-gradient']
	},
	{
		id: 'dead-relu',
		term: { en: 'Dead ReLU', de: 'Abgestorbene ReLU (Dead ReLU)' },
		definition: {
			en: 'A ReLU unit whose weighted sum is negative for every training example. It then outputs 0 everywhere, its slope is 0, so no gradient reaches its weights and it never switches on again.',
			de: 'Ein ReLU-Neuron, dessen gewichtete Summe für jedes Trainingsbeispiel negativ ist. Es gibt dann überall 0 aus, seine Steigung ist 0, kein Gradient erreicht seine Gewichte, und es schaltet sich nie wieder ein.'
		},
		modules: ['neural-networks/activations-xor'],
		see: ['relu', 'hidden-layer']
	},
	{
		id: 'xor-problem',
		term: { en: 'XOR problem', de: 'XOR-Problem' },
		definition: {
			en: 'Two classes arranged so that no single straight line separates them, as with “exactly one switch is on”. One neuron cannot solve it, a hidden layer can.',
			de: 'Zwei Klassen, die so liegen, dass keine einzelne Gerade sie trennt, wie bei „genau ein Schalter ist an“. Ein Neuron kann es nicht lösen, eine versteckte Schicht schon.'
		},
		modules: ['neural-networks/activations-xor'],
		see: ['perceptron', 'hidden-layer']
	},
	{
		id: 'hidden-layer',
		term: { en: 'Hidden layer', de: 'Versteckte Schicht (Hidden Layer)' },
		definition: {
			en: 'A layer of neurons between the input and the output. It learns intermediate features that the next layer combines into the answer.',
			de: 'Eine Schicht von Neuronen zwischen Eingabe und Ausgabe. Sie lernt Zwischen-Features, die die nächste Schicht zur Antwort kombiniert.'
		},
		modules: ['neural-networks/activations-xor', 'neural-networks/mlp-digits'],
		see: ['mlp', 'activation-function', 'xor-problem']
	},
	{
		id: 'mlp',
		term: { en: 'Multilayer perceptron (MLP)', de: 'Mehrschichtiges Perzeptron (MLP)' },
		definition: {
			en: 'A neural network of fully connected layers: every neuron receives all outputs of the layer before. It is the basic feed-forward network.',
			de: 'Ein neuronales Netz aus vollständig verbundenen Schichten: Jedes Neuron erhält alle Ausgaben der vorherigen Schicht. Es ist das grundlegende Feed-Forward-Netz.'
		},
		modules: ['neural-networks/mlp-digits', 'neural-networks/activations-xor'],
		see: ['hidden-layer', 'backpropagation', 'softmax']
	},
	{
		id: 'backpropagation',
		term: { en: 'Backpropagation', de: 'Backpropagation' },
		definition: {
			en: 'The way a network gets the gradient of the loss for all its weights at once: one forward pass computes the output, one backward pass hands the error back layer by layer.',
			de: 'So erhält ein Netz den Gradienten des Verlusts für alle seine Gewichte auf einmal: Ein Vorwärtsdurchlauf berechnet die Ausgabe, ein Rückwärtsdurchlauf gibt den Fehler Schicht für Schicht zurück.'
		},
		modules: ['neural-networks/backpropagation'],
		see: ['chain-rule', 'gradient-descent']
	},
	{
		id: 'chain-rule',
		term: { en: 'Chain rule', de: 'Kettenregel (Chain Rule)' },
		definition: {
			en: 'The rule from calculus that the derivative of a chain of functions is the product of the derivatives of its links. Backpropagation is the chain rule applied layer by layer.',
			de: 'Die Regel aus der Analysis, dass die Ableitung einer Verkettung von Funktionen das Produkt der Ableitungen ihrer Glieder ist. Backpropagation ist die Kettenregel, Schicht für Schicht angewendet.'
		},
		modules: ['neural-networks/backpropagation'],
		see: ['backpropagation', 'gradient-descent']
	},
	{
		id: 'vanishing-gradient',
		term: { en: 'Vanishing gradient', de: 'Verschwindender Gradient (Vanishing Gradient)' },
		definition: {
			en: 'Gradients that get smaller with every layer on the way back, so the first layers of a deep network hardly learn. Each sigmoid layer multiplies by its slope, which is at most 0.25; ReLU’s slope is 1 for every active unit.',
			de: 'Gradienten, die auf dem Rückweg mit jeder Schicht kleiner werden, sodass die ersten Schichten eines tiefen Netzes kaum lernen. Jede Sigmoid-Schicht multipliziert mit ihrer Steigung, die höchstens 0,25 ist; die Steigung von ReLU ist für jedes aktive Neuron 1.'
		},
		modules: ['neural-networks/backpropagation', 'deep-learning/batch-norm'],
		see: ['backpropagation', 'relu', 'sigmoid']
	},
	{
		id: 'epoch',
		term: { en: 'Epoch', de: 'Epoche (Epoch)' },
		definition: {
			en: 'One full pass of the training algorithm over all training rows. Networks usually need many epochs.',
			de: 'Ein vollständiger Durchlauf des Trainingsverfahrens über alle Trainingszeilen. Netze brauchen meist viele Epochen.'
		},
		modules: ['neural-networks/mlp-digits', 'neural-networks/perceptron'],
		see: ['minibatch', 'gradient-descent']
	},
	{
		id: 'minibatch',
		term: { en: 'Minibatch', de: 'Minibatch' },
		definition: {
			en: 'A small random subset of the training rows used for one gradient step. The gradient is noisier than with all rows, but each step is much cheaper (stochastic gradient descent).',
			de: 'Eine kleine zufällige Teilmenge der Trainingszeilen für einen Gradientenschritt. Der Gradient ist verrauschter als mit allen Zeilen, aber jeder Schritt viel billiger (stochastischer Gradientenabstieg).'
		},
		modules: ['neural-networks/mlp-digits', 'neural-networks/optimizers'],
		see: ['epoch', 'gradient-descent']
	},
	{
		id: 'softmax',
		term: { en: 'Softmax', de: 'Softmax' },
		definition: {
			en: 'A function that turns a list of scores into probabilities that are positive and add up to 1. It is the usual output layer for more than two classes.',
			de: 'Eine Funktion, die eine Liste von Scores in Wahrscheinlichkeiten umwandelt, die positiv sind und sich zu 1 addieren. Sie ist die übliche Ausgabeschicht bei mehr als zwei Klassen.'
		},
		modules: ['classification/logistic-regression', 'neural-networks/mlp-digits'],
		see: ['sigmoid', 'log-loss', 'mlp']
	},
	{
		id: 'convolution',
		term: { en: 'Convolution', de: 'Faltung (Convolution)' },
		definition: {
			en: 'Sliding a small grid of weights over an image and, at each position, multiplying and summing the pixels under it. The same weights are reused everywhere, so a pattern is found wherever it sits.',
			de: 'Ein kleines Gewichtsgitter wird über ein Bild geschoben und an jeder Position werden die Pixel darunter multipliziert und summiert. Dieselben Gewichte gelten überall, ein Muster wird also gefunden, wo auch immer es liegt.'
		},
		modules: ['neural-networks/convolution'],
		see: ['kernel-filter', 'feature-map', 'pooling']
	},
	{
		id: 'kernel-filter',
		term: { en: 'Convolution kernel (filter)', de: 'Faltungskern (Filter)' },
		definition: {
			en: 'The small grid of weights used in a convolution, such as 3×3. Its values decide which pattern it responds to: an edge, a corner, a blur.',
			de: 'Das kleine Gewichtsgitter einer Faltung, etwa 3×3. Seine Werte bestimmen, auf welches Muster es anspricht: eine Kante, eine Ecke, eine Unschärfe.'
		},
		modules: ['neural-networks/convolution'],
		see: ['convolution', 'feature-map']
	},
	{
		id: 'feature-map',
		term: { en: 'Feature map', de: 'Feature Map (Merkmalskarte)' },
		definition: {
			en: 'The output image of a convolution: it is bright where the kernel’s pattern appears in the input and dark where it does not.',
			de: 'Das Ausgabebild einer Faltung: Es ist hell, wo das Muster des Kerns in der Eingabe vorkommt, und dunkel, wo nicht.'
		},
		modules: ['neural-networks/convolution', 'deep-learning/cnn-digits'],
		see: ['convolution', 'kernel-filter', 'pooling']
	},
	{
		id: 'pooling',
		term: { en: 'Pooling', de: 'Pooling' },
		definition: {
			en: 'Shrinking a feature map by keeping, for example, the maximum of each small block. It makes the result smaller and less sensitive to the exact position of a pattern.',
			de: 'Das Verkleinern einer Feature Map, indem man etwa das Maximum jedes kleinen Blocks behält. Das Ergebnis wird kleiner und weniger empfindlich gegenüber der genauen Lage eines Musters.'
		},
		modules: ['neural-networks/convolution', 'deep-learning/cnn-digits'],
		see: ['feature-map', 'convolution']
	},
	{
		id: 'data-augmentation',
		term: { en: 'Data augmentation', de: 'Datenaugmentation' },
		definition: {
			en: 'Adding changed copies of the training examples (shifted, rotated, noisy) whose label stays the same. The model sees more variety and learns that these changes do not matter.',
			de: 'Veränderte Kopien der Trainingsbeispiele (verschoben, gedreht, verrauscht), deren Label gleich bleibt, kommen zu den Trainingsdaten dazu. Das Modell sieht mehr Vielfalt und lernt, dass diese Änderungen keine Rolle spielen.'
		},
		modules: ['neural-networks/mlp-digits'],
		see: ['overfitting', 'convolution', 'pooling']
	},
	{
		id: 'momentum',
		term: { en: 'Momentum', de: 'Momentum' },
		definition: {
			en: 'An optimiser trick that keeps part of the previous step, like a rolling ball. It smooths out zig-zags and speeds up along a steady slope.',
			de: 'Ein Optimierer-Kniff, der einen Teil des vorherigen Schritts beibehält, wie eine rollende Kugel. Er glättet Zickzack-Bewegungen und beschleunigt an einem gleichmäßigen Hang.'
		},
		modules: ['neural-networks/optimizers'],
		see: ['gradient-descent', 'adam']
	},
	{
		id: 'adam',
		term: { en: 'Adam', de: 'Adam' },
		definition: {
			en: 'An optimiser that combines momentum with a separate step size for every weight, scaled by how large its recent gradients were. It often works well with little tuning.',
			de: 'Ein Optimierer, der Momentum mit einer eigenen Schrittweite für jedes Gewicht verbindet, skaliert danach, wie groß seine jüngsten Gradienten waren. Er funktioniert oft mit wenig Feinabstimmung gut.'
		},
		modules: ['neural-networks/optimizers', 'neural-networks/mlp-digits'],
		see: ['momentum', 'learning-rate', 'gradient-descent']
	},
	{
		id: 'local-minimum',
		term: { en: 'Local minimum', de: 'Lokales Minimum (Local Minimum)' },
		definition: {
			en: 'A point on the loss surface that is lower than everything around it but not the lowest overall. Gradient descent can get stuck there; convex losses, like the one in linear regression, have none.',
			de: 'Ein Punkt der Verlustlandschaft, der tiefer liegt als alles um ihn herum, aber nicht am tiefsten insgesamt. Der Gradientenabstieg kann dort hängen bleiben; konvexe Verluste wie bei der linearen Regression haben keines.'
		},
		modules: ['neural-networks/optimizers', 'regression/loss-surface'],
		see: ['gradient-descent', 'loss-surface', 'momentum']
	},
	// Deep learning
	{
		id: 'early-stopping',
		term: { en: 'Early stopping', de: 'Frühes Stoppen (Early Stopping)' },
		definition: {
			en: 'Ending training when the validation loss has not improved for a set number of epochs (the patience), and keeping the weights of the best epoch. It stops the network before it learns the noise of the training rows.',
			de: 'Das Training beenden, wenn sich der Validierungsverlust eine festgelegte Zahl von Epochen lang (die Geduld, Patience) nicht verbessert hat, und die Gewichte der besten Epoche behalten. Es hält das Netz an, bevor es das Rauschen der Trainingszeilen lernt.'
		},
		modules: ['deep-learning/training-curves'],
		see: ['validation-set', 'overfitting', 'epoch']
	},
	{
		id: 'weight-decay',
		term: { en: 'Weight decay', de: 'Weight Decay (L2-Strafe)' },
		definition: {
			en: 'An L2 penalty ½·λ·Σw² on a network’s weights, added to the loss. Every gradient step then also shrinks each weight a little, so the network cannot make itself very confident by growing its weights. The same penalty as in ridge regression.',
			de: 'Eine L2-Strafe ½·λ·Σw² auf die Gewichte eines Netzes, die zum Verlust addiert wird. Jeder Gradientenschritt schrumpft dann auch jedes Gewicht ein wenig, sodass das Netz sich nicht durch wachsende Gewichte sehr sicher machen kann. Dieselbe Strafe wie bei der Ridge-Regression.'
		},
		modules: ['deep-learning/regularization'],
		see: ['regularisation', 'ridge', 'dropout']
	},
	{
		id: 'dropout',
		term: { en: 'Dropout', de: 'Dropout' },
		definition: {
			en: 'Switching off each hidden unit at random with probability p in every training step, and scaling the others up by 1/(1 − p). No unit can rely on another being there; for predictions the full network is used.',
			de: 'In jedem Trainingsschritt wird jedes versteckte Neuron mit Wahrscheinlichkeit p zufällig abgeschaltet, die übrigen werden mit 1/(1 − p) hochskaliert. Kein Neuron kann sich darauf verlassen, dass ein anderes da ist; für Vorhersagen wird das ganze Netz verwendet.'
		},
		modules: ['deep-learning/regularization'],
		see: ['weight-decay', 'regularisation', 'overfitting']
	},
	{
		id: 'batch-normalisation',
		term: { en: 'Batch normalisation', de: 'Batch-Normalisierung' },
		definition: {
			en: 'A layer that standardises each unit over the current minibatch (mean 0, spread 1) and then rescales it with a learned scale γ and shift β. It keeps the values flowing through a deep network in a useful range; for predictions it uses running averages of the mean and variance instead of the batch’s.',
			de: 'Eine Schicht, die jedes Neuron über den aktuellen Minibatch standardisiert (Mittelwert 0, Streuung 1) und es dann mit gelernter Skala γ und Verschiebung β neu skaliert. Sie hält die Werte, die durch ein tiefes Netz fließen, in einem nützlichen Bereich; für Vorhersagen nimmt sie gleitende Mittelwerte von Mittelwert und Varianz statt der des Batches.'
		},
		modules: ['deep-learning/batch-norm'],
		see: ['minibatch', 'vanishing-gradient', 'standardisation']
	},
	{
		id: 'embedding',
		term: { en: 'Embedding', de: 'Embedding (Einbettung)' },
		definition: {
			en: 'A learned point (a vector of a few numbers) for each category, such as a word, a product or an ingredient, so that categories used alike end up close together. Unlike a one-hot code, distances between categories then carry meaning.',
			de: 'Ein gelernter Punkt (ein Vektor aus wenigen Zahlen) für jede Kategorie, etwa ein Wort, ein Produkt oder eine Zutat, sodass ähnlich verwendete Kategorien nah beieinander liegen. Anders als bei One-Hot-Codes haben Abstände zwischen Kategorien dann eine Bedeutung.'
		},
		modules: ['deep-learning/embeddings'],
		see: ['one-hot-encoding', 'pca']
	},
	{
		id: 'autoencoder',
		term: { en: 'Autoencoder', de: 'Autoencoder' },
		definition: {
			en: 'A network trained to give back its own input through a narrow middle layer (the bottleneck). The encoder squeezes each example into a few numbers, the code; the decoder rebuilds the example from them. With linear layers it finds the same space as PCA; with nonlinear ones it can bend.',
			de: 'Ein Netz, das lernt, seine eigene Eingabe durch eine schmale mittlere Schicht (den Flaschenhals) wieder auszugeben. Der Encoder drückt jedes Beispiel auf wenige Zahlen zusammen, den Code; der Decoder baut das Beispiel daraus wieder auf. Mit linearen Schichten findet er denselben Raum wie die PCA, mit nichtlinearen kann er sich biegen.'
		},
		modules: ['deep-learning/autoencoder'],
		see: ['latent-code', 'pca']
	},
	{
		id: 'latent-code',
		term: { en: 'Latent code (bottleneck)', de: 'Latenter Code (Flaschenhals)' },
		definition: {
			en: 'The few numbers in the narrowest layer of an autoencoder that stand for one example. Drawn as a map, examples that look alike get nearby codes; points between the clusters decode to blends.',
			de: 'Die wenigen Zahlen in der schmalsten Schicht eines Autoencoders, die für ein Beispiel stehen. Als Karte gezeichnet bekommen ähnliche Beispiele benachbarte Codes; Punkte zwischen den Gruppen werden zu Mischungen dekodiert.'
		},
		modules: ['deep-learning/autoencoder'],
		see: ['autoencoder', 'embedding']
	},
	// Explainability & fairness
	{
		id: 'permutation-importance',
		term: { en: 'Permutation importance', de: 'Permutation Importance' },
		definition: {
			en: 'How much a model’s score drops when one feature’s column is shuffled, which breaks its link to the outcome but keeps its values. Computed on held-out data, it measures what the model loses without that feature.',
			de: 'Wie stark der Score eines Modells sinkt, wenn die Spalte eines Features gemischt wird. Das trennt sie vom Ergebnis, lässt aber ihre Werte bestehen. Auf zurückgehaltenen Daten berechnet, misst sie, was dem Modell ohne dieses Feature fehlt.'
		},
		modules: ['explainability/permutation-importance', 'explainability/misleading-coefficients'],
		see: ['impurity-importance', 'drop-column-importance', 'shapley-value', 'train-test-split']
	},
	{
		id: 'drop-column-importance',
		term: { en: 'Drop-column importance', de: 'Drop-Column-Wichtigkeit' },
		definition: {
			en: 'How much worse a model scores on held-out data when it is trained again without one feature. Unlike permutation importance it measures whether the model needs the feature, not whether one fitted model uses it; it costs one refit per feature.',
			de: 'Wie viel schlechter ein Modell auf zurückgehaltenen Daten abschneidet, wenn es ohne ein Feature neu trainiert wird. Anders als die Permutation Importance misst sie, ob das Modell das Feature braucht, nicht ob ein trainiertes Modell es nutzt; sie kostet ein Neutraining pro Feature.'
		},
		modules: ['explainability/permutation-importance'],
		see: ['permutation-importance', 'log-loss', 'overfitting']
	},
	{
		id: 'impurity-importance',
		term: { en: 'Impurity importance', de: 'Impurity-Wichtigkeit' },
		definition: {
			en: 'A tree model’s built-in feature importance: how much the splits on a feature reduced impurity during training, summed over all trees. It is computed on the training data and can credit noise the model memorised.',
			de: 'Die eingebaute Feature-Wichtigkeit eines Baummodells: wie stark die Splits auf einem Feature die Unreinheit im Training gesenkt haben, summiert über alle Bäume. Sie stammt aus den Trainingsdaten und kann auswendig gelerntes Rauschen belohnen.'
		},
		modules: ['explainability/permutation-importance'],
		see: ['permutation-importance', 'gini-impurity', 'boosting']
	},
	{
		id: 'ice-curve',
		term: { en: 'ICE curve', de: 'ICE-Kurve' },
		definition: {
			en: 'Individual conditional expectation: the model’s prediction for one row while one feature runs over a grid and the row’s other values stay fixed. The partial dependence curve is the average of all ICE curves. Centred ICE curves (c-ICE) all start at 0, so they show only how far each prediction moves.',
			de: 'Individual Conditional Expectation: die Vorhersage des Modells für eine Zeile, während ein Feature ein Raster durchläuft und die übrigen Werte der Zeile fest bleiben. Die Partial-Dependence-Kurve ist der Mittelwert aller ICE-Kurven. Zentrierte ICE-Kurven (c-ICE) beginnen alle bei 0 und zeigen so nur, wie weit sich jede Vorhersage bewegt.'
		},
		modules: ['explainability/partial-dependence'],
		see: ['partial-dependence', 'ale-plot']
	},
	{
		id: 'ale-plot',
		term: { en: 'ALE plot', de: 'ALE-Plot' },
		definition: {
			en: 'Accumulated local effects: an alternative to partial dependence that only compares rows with neighbouring values of the feature, so it avoids combinations of feature values that never occur.',
			de: 'Accumulated Local Effects: eine Alternative zur Partial Dependence, die nur Zeilen mit benachbarten Werten des Features vergleicht und so Kombinationen von Feature-Werten vermeidet, die nie vorkommen.'
		},
		modules: ['explainability/partial-dependence'],
		see: ['partial-dependence', 'ice-curve', 'multicollinearity']
	},
	{
		id: 'shapley-value',
		term: { en: 'Shapley value', de: 'Shapley-Wert' },
		definition: {
			en: 'A feature’s share of one prediction: its average contribution when the features are added one by one, over all possible orders. The values of one row add up to the prediction minus the base value.',
			de: 'Der Anteil eines Features an einer Vorhersage: sein mittlerer Beitrag, wenn die Features einzeln hinzugefügt werden, über alle möglichen Reihenfolgen. Die Werte einer Zeile summieren sich zur Vorhersage minus Basiswert.'
		},
		modules: ['explainability/shapley-values'],
		see: ['base-value', 'shap', 'permutation-importance']
	},
	{
		id: 'base-value',
		term: { en: 'Base value', de: 'Basiswert' },
		definition: {
			en: 'The mean prediction over the background data. Shapley values explain how one prediction differs from it.',
			de: 'Die mittlere Vorhersage über die Hintergrunddaten. Shapley-Werte erklären, wie eine einzelne Vorhersage davon abweicht.'
		},
		modules: ['explainability/shapley-values'],
		see: ['shapley-value']
	},
	{
		id: 'shap',
		term: { en: 'SHAP', de: 'SHAP' },
		definition: {
			en: 'SHapley Additive exPlanations: a Python library that computes Shapley values for a model’s predictions, exactly for small cases and approximately (or with fast tree algorithms) for large ones.',
			de: 'SHapley Additive exPlanations: eine Python-Bibliothek, die Shapley-Werte für die Vorhersagen eines Modells berechnet, exakt für kleine Fälle und näherungsweise (oder mit schnellen Baum-Algorithmen) für große.'
		},
		modules: ['explainability/shapley-values'],
		see: ['shapley-value', 'base-value']
	},
	{
		id: 'standardised-coefficient',
		term: { en: 'Standardised coefficient', de: 'Standardisierter Koeffizient' },
		definition: {
			en: 'A coefficient multiplied by its feature’s standard deviation: the change per typical step of the feature instead of per unit. Unlike raw coefficients, these can be compared across features.',
			de: 'Ein Koeffizient multipliziert mit der Standardabweichung seines Features: die Änderung pro typischem Schritt statt pro Einheit. Anders als rohe Koeffizienten lassen sie sich zwischen Features vergleichen.'
		},
		modules: ['explainability/misleading-coefficients'],
		see: ['coefficient', 'standardisation', 'multicollinearity']
	},
	{
		id: 'log-odds',
		term: { en: 'Log-odds', de: 'Log-Odds' },
		definition: {
			en: 'The logarithm of p / (1 − p). A logistic regression is linear on this scale, so its coefficients are changes in log-odds.',
			de: 'Der Logarithmus von p / (1 − p). Eine logistische Regression ist auf dieser Skala linear, ihre Koeffizienten sind also Änderungen der Log-Odds.'
		},
		modules: ['explainability/misleading-coefficients', 'classification/logistic-regression'],
		see: ['logistic-regression', 'sigmoid', 'coefficient']
	},
	{
		id: 'base-rate',
		term: { en: 'Base rate', de: 'Basisrate' },
		definition: {
			en: 'The share of actual positives in a group, for example the share of applicants who repay. When base rates differ between groups, the common fairness criteria cannot all hold at once.',
			de: 'Der Anteil tatsächlich Positiver in einer Gruppe, etwa der Anteil der Antragsteller, die zurückzahlen. Unterscheiden sich die Basisraten zwischen Gruppen, können die üblichen Fairness-Kriterien nicht alle zugleich gelten.'
		},
		modules: ['explainability/fairness-metrics'],
		see: ['demographic-parity', 'equal-opportunity', 'predictive-parity']
	},
	{
		id: 'demographic-parity',
		term: { en: 'Demographic parity', de: 'Demographic Parity' },
		definition: {
			en: 'A fairness criterion: every group is approved (predicted positive) at the same rate, whatever its base rate.',
			de: 'Ein Fairness-Kriterium: Jede Gruppe wird gleich oft bewilligt (positiv vorhergesagt), unabhängig von ihrer Basisrate.'
		},
		modules: ['explainability/fairness-metrics'],
		see: ['equal-opportunity', 'predictive-parity', 'base-rate']
	},
	{
		id: 'equal-opportunity',
		term: { en: 'Equal opportunity', de: 'Equal Opportunity' },
		definition: {
			en: 'A fairness criterion: the true positive rate is the same in every group, so of those who would repay, the same share is approved.',
			de: 'Ein Fairness-Kriterium: Die Richtig-positiv-Rate ist in jeder Gruppe gleich, von denen, die zurückzahlen würden, wird also derselbe Anteil bewilligt.'
		},
		modules: ['explainability/fairness-metrics'],
		see: ['demographic-parity', 'predictive-parity', 'recall']
	},
	{
		id: 'predictive-parity',
		term: { en: 'Predictive parity', de: 'Predictive Parity' },
		definition: {
			en: 'A fairness criterion: precision is the same in every group, so of those approved, the same share repays.',
			de: 'Ein Fairness-Kriterium: Die Präzision ist in jeder Gruppe gleich, von den Bewilligten zahlt also derselbe Anteil zurück.'
		},
		modules: ['explainability/fairness-metrics'],
		see: ['demographic-parity', 'equal-opportunity', 'precision']
	},
	{
		id: 'proxy-feature',
		term: { en: 'Proxy feature', de: 'Proxy-Feature' },
		definition: {
			en: 'A feature that carries information about a sensitive attribute, such as a district that mostly one group lives in. A model can use the proxy even when the attribute itself is not a feature.',
			de: 'Ein Feature, das Information über ein sensibles Merkmal trägt, etwa ein Bezirk, in dem vor allem eine Gruppe wohnt. Ein Modell kann den Proxy nutzen, auch wenn das Merkmal selbst kein Feature ist.'
		},
		modules: ['explainability/fairness-metrics'],
		see: ['fairness-through-unawareness', 'demographic-parity']
	},
	{
		id: 'fairness-through-unawareness',
		term: { en: 'Fairness through unawareness', de: 'Fairness durch Unwissenheit' },
		definition: {
			en: 'Leaving the sensitive attribute out of the features. It does not make decisions equal across groups when other features, proxies or genuinely relevant ones, differ between the groups.',
			de: 'Das sensible Merkmal aus den Features weglassen. Das macht die Entscheidungen zwischen Gruppen nicht gleich, wenn sich andere Features, Proxys oder tatsächlich relevante, zwischen den Gruppen unterscheiden.'
		},
		modules: ['explainability/fairness-metrics'],
		see: ['proxy-feature', 'demographic-parity']
	}
];

// Fail the build early on broken references, like registry.ts does for `related`.
const ids = new Set<string>();
for (const t of terms) {
	if (ids.has(t.id)) throw new Error(`Glossary: duplicate term id "${t.id}"`);
	ids.add(t.id);
}
for (const t of terms) {
	if (t.modules.length < 1 || t.modules.length > 3) {
		throw new Error(`Glossary term "${t.id}" must list 1–3 modules`);
	}
	for (const m of t.modules) {
		const [chapter, slug] = m.split('/');
		if (!getModule(chapter, slug)) {
			throw new Error(`Glossary term "${t.id}" lists unknown module "${m}"`);
		}
	}
	for (const s of t.see ?? []) {
		if (!ids.has(s)) throw new Error(`Glossary term "${t.id}" lists unknown see-also term "${s}"`);
		if (s === t.id) throw new Error(`Glossary term "${t.id}" lists itself as see-also`);
	}
}

export function getTerm(id: string): GlossaryTerm | undefined {
	return terms.find((t) => t.id === id);
}

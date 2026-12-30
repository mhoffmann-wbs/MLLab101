<script>
	import Simulation from './Simulation.svelte';
	import Classification from './Classification.svelte';
	import TryThis from '#lib/ui/TryThis.svelte';
	import Formula from '#lib/ui/Formula.svelte';
</script>

Ein Modell erreicht R² = 0,82 oder 80 % Genauigkeit. Ist das gut? Die Zahl allein sagt es dir nicht. Frag zuerst, was
ein Modell erreichen würde, das **nichts gelernt** hat: eines, das alle Features ignoriert und jeder Zeile dieselbe
Antwort oder dieselbe Art von Tipp gibt. Das ist eine **Baseline**. Ein echtes Modell ist nur so gut wie sein Vorsprung
vor der Baseline, und manchmal ist dieser Vorsprung null.

scikit-learn hat zwei solche Modelle, `DummyRegressor` und `DummyClassifier`. Sie haben das übliche `fit` und
`predict` und passen deshalb in jede Pipeline, aber `fit` schaut nur auf die Zielspalte. Auf dieser Seite bist du
zweimal das Dummy-Modell: erst für eine Zahl, dann für eine Klasse.

---

## Eine Zahl vorhersagen: eine Miete für jede Wohnung

Wieder die 30 Wohnungen aus der [linearen Regression](../../regression/linear-regression/), aber diesmal darfst du die
Fläche nicht benutzen. Dein ganzes Modell ist eine Zahl, die Miete, die du für jede Wohnung vorhersagst, also eine
waagerechte Gerade. Zieh im Modus **Du** den Griff oder nutze den Regler. Beim **MSE** wird jeder Fehler als Quadrat
gezeichnet, beim **MAE** als Strich. Das kleine Diagramm zeigt die Bewertung für jede mögliche Konstante, und die
Anzeigetafel vergleicht deine mit der besten Konstante.

<Simulation />

Wechsle zu **Algorithmus** und drück den Knopf. Einen `DummyRegressor` anzupassen heißt, die Mieten zu mitteln. Der
Algorithmus tut das Wohnung für Wohnung, so dass du zusehen kannst, wie sich die Gerade einpendelt: Nach allen 30 sagt
er für jede Wohnung 1.160,8 € voraus, mit einem MSE von 122.151. Sein typischer Fehler, √MSE, liegt bei etwa 350 €.
Stell die Bewertung auf MAE um, und der Algorithmus nimmt stattdessen den **Median**, 1.150,5 €, mit einem MAE von
294,0.

Blende jetzt das **lineare Modell** ein. Sein MSE ist 22.418, weniger als ein Fünftel des MSE der Baseline. Genau
dieses Verhältnis gibt **R²** an: 1 − 22.418 / 122.151 = 0,816. R² ist keine absolute Note. Es sagt dir, wie viel vom
quadrierten Fehler der Baseline das Modell beseitigt.

Stell jetzt das Beispiel auf **Lieferzeiten**: 40 Lieferungen mit ihrer Entfernung und ihrer Dauer. Die meisten kommen
nach 15 bis 45 Minuten an, aber ein paar sind im Stau stecken geblieben, bis zu 102 Minuten. Solche Zielwerte sind
**schief**: Sie haben auf einer Seite einen langen Ausläufer. Die beiden langen Lieferungen ziehen den Mittelwert der
30 Trainingszeilen auf 36,8 Minuten hoch, während der Median bei 31 bleibt. Diesmal muss die Baseline auch auf neuen
Daten bestehen: Sie lernt ihre Konstante aus den 30 Trainingszeilen (gefüllte Punkte) und wird dann auf 10 Testzeilen
bewertet, die sie nie gesehen hat (hohle Punkte). Stell **Bewertet auf** auf die Testzeilen. Der Trainingsmittelwert
verfehlt sie typischerweise um 12 Minuten, und sein R² fällt auf −0,501. Der Trainingsmedian mit 31 Minuten erreicht
dort R² = −0,019 und schlägt den Mittelwert sogar beim MSE, mit 105,4 gegen 155,3.

<TryThis>

- Finde die beste Konstante für den MSE von Hand. Vergleich sie dann mit der durchschnittlichen Miete. Warum stimmen beide überein?
- Stell auf MAE um und finde die beste Konstante noch einmal. Schieb sie zwischen 1.147 € und 1.154 € hin und her: Warum bleibt der MAE auf dieser ganzen Strecke bei 294,0?
- Beobachte R², während du ziehst. Kann eine Konstante je über 0 kommen? Bei welcher Konstante ist R² genau 0?
- Stell die Konstante auf 900 €. R² ist −0,557. Was bedeutet ein negatives R², und kann ein echtes Modell auch dort landen?
- Geh im Modus **Algorithmus** Schritt für Schritt durch die ersten fünf Wohnungen. Warum springt die Gerade anfangs stark und bewegt sich am Ende kaum noch?
- Blende das lineare Modell ein und vergleich seine Quadrate mit denen der Baseline. Welche Wohnungen erklärt die Fläche gut, welche nicht?
- Finde bei den **Lieferzeiten** die beste Konstante für den MSE und dann für den MAE. Wie weit liegen sie auseinander, und welche zwei Lieferungen sorgen für den Abstand?
- Stell auf die Testzeilen um und zieh deine Konstante, bis sie die Baseline schlägt. Warum ist das kein fairer Sieg?
- Welche Konstante erreicht auf den Testzeilen genau R² = 0, und warum hätte kein Modell sie vorher kennen können?
- Blende auf den Testzeilen das lineare Modell ein. Sein R² ist 0,208, niedriger als die 0,333 auf den Trainingszeilen. Ist es trotzdem mehr wert als die Baseline?

</TryThis>

---

## Die beste Konstante und R²

Für den MSE ist die beste Konstante der Mittelwert der Zielwerte, für den MAE der Median:

<Formula tex={String.raw`\arg\min_c \frac{1}{n}\sum_{i=1}^{n} (y_i - c)^2 = \bar y, \qquad \arg\min_c \frac{1}{n}\sum_{i=1}^{n} |y_i - c| = \operatorname{median}(y)`} />

Der MSE ist eine Parabel in c. Ihr tiefster Punkt liegt dort, wo sich die Fehler nach oben und nach unten aufheben,
beim Mittelwert. Beim MAE gilt: Hebst du c um einen Euro, schrumpft der Fehler jeder Wohnung oberhalb von c um einen
Euro, und der Fehler jeder Wohnung darunter wächst um denselben Betrag. Der MAE fällt also, solange mehr Wohnungen
oberhalb als unterhalb liegen. Am tiefsten ist er, wo beide Seiten im Gleichgewicht sind: beim Median, oder bei
geradem n irgendwo zwischen den beiden mittleren Werten. Quadrierte Fehler lassen eine weit entfernte Miete am
Mittelwert ziehen, bei schiefen Zielwerten laufen die beiden Konstanten deshalb auseinander. Die Mieten hier sind
ungefähr symmetrisch, also stimmen sie fast überein. Die Lieferzeiten haben einen langen Ausläufer, ihr Mittelwert und
ihr Median liegen 5,8 Minuten auseinander.

R² vergleicht jedes Modell mit der Mittelwert-Baseline:

<Formula tex={String.raw`R^2 = 1 - \frac{\sum_i (y_i - \hat y_i)^2}{\sum_i (y_i - \bar y)^2} = 1 - \frac{\text{MSE}_{\text{Modell}}}{\text{MSE}_{\text{Baseline}}}`} />

Der Mittelwert erreicht genau 0, jede andere Konstante weniger. Auf den Trainingsdaten kann die Methode der kleinsten
Quadrate immer auf den Mittelwert zurückfallen, ihr R² ist dort also mindestens 0. Auf neuen Daten kann ein Modell
schlechter abschneiden als der Mittelwert der Trainingsmieten, und dann ist R² negativ. Auf Testzeilen vergleicht R²
mit dem Testmittelwert, den kein Modell vorher kennen kann. Darum kommt dort sogar die Baseline unter 0, so wie der
Trainingsmittelwert der Lieferzeiten mit −0,501.

---

## Eine Klasse vorhersagen: eine Regel für jedes Teil

Wieder die 100 Teile aus dem [Modul zur Konfusionsmatrix](../threshold/): 80 gute, 20 fehlerhafte, jedes mit einem
Fehlerwert aus einem Qualitätsmodell. Jetzt bist du ein Modell, das den Fehlerwert nie sieht. Du kannst nur eine Regel
wählen, die jedes Teil gleich behandelt:

- **Immer gut**: nichts markieren (`strategy="most_frequent"`).
- **Immer fehlerhaft**: alles markieren (`strategy="constant", constant=1`).
- **Münzwurf**: jedes Teil mit Wahrscheinlichkeit ½ markieren (`strategy="uniform"`).
- **Nach Anteil**: jedes Teil mit dem Anteil der Fehler in den Trainingsdaten markieren, 20 % (`strategy="stratified"`).

Wähle eine Regel und eine Bewertung. Gefüllte Kreise sind markierte Teile, hohle werden durchgelassen. Bei den beiden
zufälligen Regeln zeigt **Neu ziehen** eine andere Auswahl. Die Anzeigetafel nimmt den Mittelwert über alle möglichen
Ziehungen, dein Ergebnis hängt also nicht vom Glück ab.

<Classification />

Im Modus **Algorithmus** „trainiert“ der `DummyClassifier`, indem er die Klassen zählt, fünf Teile pro Schritt, bis er
weiß, dass 20 % der Teile fehlerhaft sind. Dieser Anteil ist alles, was er lernt. Dann wählt er die beste Regel für
deine Bewertung und stellt sie dem Qualitätsmodell gegenüber, das ein Teil ab einem Fehlerwert von 0,50 markiert.

Die Tabelle enthält die wichtigste Lehre dieser Seite. **Immer gut** erreicht 80 % Genauigkeit, ohne einen einzigen
Fehler zu finden. Bei der Genauigkeit sind die 94 % des Qualitätsmodells also ein Gewinn von 14 Punkten gegenüber
Nichtstun, nicht von 44 Punkten gegenüber einer Münze. Bei **F1** ist die beste blinde Regel die umgekehrte, immer
fehlerhaft, mit 0,333, weil F1 die richtig durchgelassenen Teile ignoriert. Die **balancierte Genauigkeit** gibt jeder
blinden Regel im Mittel 0,5, egal was sie tut: Sie ist so gebaut, dass keine Regel ohne Information ½ übertreffen kann.

<TryThis>

- Wähle **Immer gut** und sieh dir die Konfusionsmatrix an. Die Genauigkeit ist 0,800. Wie viele Fehler findet die Regel?
- Stell die Bewertung auf F1 um. Welche Regel gewinnt jetzt, und warum fällt immer gut auf 0?
- Probier alle vier Regeln mit der balancierten Genauigkeit aus. Warum erreichen alle 0,5?
- Wähle **Nach Anteil** und drück ein paarmal **Neu ziehen**. Wie weit schwankt die Genauigkeit einer Ziehung um ihren Mittelwert von 0,680?
- Warum schneidet die Regel nach Anteil bei der Genauigkeit (0,680) schlechter ab als immer gut (0,800), obwohl sie den Anteil der Fehler „kennt“?
- Vergleich im Modus **Algorithmus** das Qualitätsmodell mit der besten Regel für jede Bewertung. Bei welcher Bewertung ist sein Vorsprung am größten?

</TryThis>

---

## Was eine blinde Regel erreicht

Markiert eine Regel jedes Teil mit Wahrscheinlichkeit p, unabhängig vom Teil, folgen die Zählungen aus dem Anteil π
der Positiven (hier π = 0,2):

<Formula tex={String.raw`\mathbb{E}[\text{Genauigkeit}] = \pi p + (1 - \pi)(1 - p), \qquad \text{balancierte Genauigkeit} = \tfrac{1}{2}\bigl(\underbrace{p}_{\text{Recall}} + \underbrace{1 - p}_{\text{Spezifität}}\bigr) = \tfrac{1}{2}`} />

Die Genauigkeit ist eine Gerade in p, die beste blinde Regel liegt also an einem der Enden: Sind Positive selten,
markiert sie nichts (Genauigkeit 1 − π). F1 ist nicht linear in den Zählungen, sein Mittelwert wird deshalb über alle
möglichen Ziehungen summiert. Mit p = 1 ist F1 = 2π / (1 + π), hier 0,333. Jede Bewertung hat ihr eigenes blindes
Optimum. Bevor du eine Bewertung berichtest, finde dieses Optimum.

---

## Baselines in der Praxis

- **Passe die Baseline an und bewerte sie wie jedes Modell.** `DummyRegressor` und `DummyClassifier` lernen
  Mittelwert, Median oder Klassenanteile aus den Trainingsdaten und werden auf den Testdaten oder mit
  `cross_val_score` bewertet. Dann ist der Vergleich fair.
- **Wähle die Baseline passend zur Bewertung.** Den Mittelwert für den MSE, den Median für den MAE, die häufigste Klasse
  für die Genauigkeit, „immer positiv“ für F1. Für eine Prognose sind die
  [naiven Regeln](../../time-series/baselines/) die natürlichen Baselines: morgen wie heute oder wie derselbe Tag im
  Vorjahr.
- **Nimm ein einfaches Modell als zweite Baseline dazu.** Ein lineares Modell mit einem Feature oder ein flacher Baum
  zeigt, wie viel ein komplexes Modell über das Offensichtliche hinaus bringt.
- **Berichte den Vorsprung.** „94 % Genauigkeit“ sagt wenig. „94 % gegenüber 80 % für immer gut“ sagt, was gelernt
  wurde.

**Fazit:** Jede Bewertung braucht einen Bezugspunkt. Eine Baseline ignoriert die Features und sagt den Mittelwert, den
Median oder die häufigste Klasse voraus. Was ein Modell darüber hinaus erreicht, hat es gelernt. R² ist dieser
Vergleich, eingebaut in eine Zahl, und die balancierte Genauigkeit ist eine Bewertung, bei der keine blinde Regel
besser als ½ sein kann.

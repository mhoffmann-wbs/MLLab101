<script>
	import Simulation from './Simulation.svelte';
	import TryThis from '#lib/ui/TryThis.svelte';
	import Formula from '#lib/ui/Formula.svelte';
</script>

Wie gut wird ein Prognosemodell im nächsten Jahr sein? Das findest du nur auf Monaten heraus, die das Modell nicht
gesehen hat. Ein einzelner Split liefert eine Zahl, und die hängt davon ab, welches Jahr du zufällig getestet hast: ein
gutes Jahr, ein Ausreißerjahr, ein Jahr mit Hitzewelle. Die **Kreuzvalidierung** wiederholt den Split mehrmals und
mittelt die Fehler.

Bei einer Zeitreihe gilt eine zusätzliche Regel. Die Folds müssen die Zeit respektieren: Du **trainierst immer auf der
Vergangenheit und testest auf den Monaten danach**, nie umgekehrt. Ein Modell, das den nächsten Sommer schon gesehen
hat, sagt ihn natürlich brillant voraus.

Hier siehst du 96 Monate Fahrradausleihen und zwei Modelle: _saisonal naiv_ (derselbe Monat des Vorjahrs wird
wiederholt) und _Holt-Winters_ (Niveau, Trend und Saison, auf jedem Trainingsfenster neu angepasst). Im Modus **Du**
schneidest du die Reihe selbst: Der linke Griff beendet das Trainingsfenster, der rechte das Testfenster. Beide Modelle
prognostizieren deine Testmonate, und du siehst ihre Fehler (MAE, die mittlere Abweichung in Tausend Ausleihen).

<Simulation />

Wechsle dann zu **Algorithmus**. `TimeSeriesSplit` erzeugt die Folds für dich: Die Testfenster sind die letzten Monate
der Reihe, und jeder Fold trainiert auf allem, was vor seinem Testfenster liegt. Bei einem **wachsenden** Fenster
wächst das Training von Fold zu Fold. Bei einem **gleitenden** Fenster zählen nur die jüngsten Monate, das Modell
vergisst also die ferne Vergangenheit. Eine **Lücke** lässt die Monate zwischen Training und Test aus. Jeder Fold
passt beide Modelle an, bewertet sie und ergänzt eine Zeile der Tabelle. Am Ende stehen Mittelwert und Streuung der
Fehler und ein Gewinner da. Der Schalter oben zeigt, was stattdessen _gemischte_ Folds tun würden.

<TryThis>

- Verschiebe im Modus **Du** das Ende des Testfensters an fünf verschiedene Stellen. Wie weit wandert der MAE von Holt-Winters, und wie liegt er zum Mittel der Kreuzvalidierung?
- Wechsle zwischen **Wachsend** und **Gleitend**. Welches Fenster liefert hier stabilere Fehler über die Folds, und warum? Denk daran, was die Reihe im Lauf der Zeit tut und wie viel die alten Daten noch helfen.
- Stell eine Lücke von 3 oder 6 Monaten ein. Wovor schützt sie dich, wenn deine Features ein paar Schritte vorausschauen, etwa ein gleitender Mittelwert, der den aktuellen Monat enthält? Wird der Prognosefehler besser oder schlechter?
- Wie viele Folds kannst du dir bei 96 Monaten und einem Horizont von 12 Monaten leisten? Erhöhe die Folds auf 6 und sieh dir das erste Trainingsfenster an.
- Schalte die gemischte k-fache Aufteilung ein. Zähl die roten Zellen in einem Fold: Warum sind diese Monate ein Problem, und warum ist der Fehler eines solchen Splits keine ehrliche Schätzung für das nächste Jahr?

</TryThis>

## Die Folds und der Fehler

Die Reihe habe n Monate, h sei die Testgröße und g die Lücke. Für Fold i, dessen Testfenster im Monat s<sub>i</sub>
beginnt, gilt:

<Formula tex={String.raw`\text{Train}_i = [0,\; s_i - g), \qquad \text{Test}_i = [s_i,\; s_i + h)`} />

Bei einem gleitenden Fenster der Länge w schrumpft das Training auf die letzten w Monate vor s<sub>i</sub> − g. Die
Testfenster überlappen sich nicht und liegen am Ende der Reihe. Der Fehler der Kreuzvalidierung ist der Mittelwert der
Fold-Fehler:

<Formula tex={String.raw`\text{MAE}_i = \frac{1}{h}\sum_{t \in \text{Test}_i} \lvert y_t - \hat y_t \rvert, \qquad \text{CV} = \frac{1}{K}\sum_{i=1}^{K} \text{MAE}_i`} />

Die Prognose ŷ für einen Testmonat wird vom Ende des Trainingsfensters aus gemacht. Ein Monat, der j Schritte nach den
Trainingsdaten liegt, ist also eine j-Schritt-Prognose (plus die Lücke).

**Fazit:** Ein einzelner Split ist ein Glücks- oder Pechtreffer. Die Kreuzvalidierung mittelt mehrere Treffer und zeigt
ihre Streuung. Bei Zeitreihen baust du die Folds in zeitlicher Reihenfolge, damit das Training immer älter ist als der
Test, und nutzt eine Lücke, wenn deine Eingaben vorausschauen. Gemischte Folds sind bequemer und liefern zu gute Werte.

<script>
	import Simulation from './Simulation.svelte';
	import TryThis from '#lib/ui/TryThis.svelte';
	import Formula from '#lib/ui/Formula.svelte';
</script>

Manche Zahlen eines Modells lernt es aus den Daten, etwa die Steigung einer Geraden. Andere legst du **vor** dem
Anpassen fest, und die Daten verraten dir nicht direkt, wie sie sein sollen. Das sind die **Hyperparameter**: die Tiefe
eines Baums, das _k_ beim k-nächste-Nachbarn-Verfahren oder, bei der Support Vector Machine unten, **C** und **γ**.

Hier soll eine RBF-Support-Vector-Machine zwei ineinandergreifende Halbmonde trennen. **C** legt fest, wie hart ein
Fehler auf einem Trainingspunkt bestraft wird. **γ** legt fest, wie lokal der Einfluss jedes Trainingspunkts ist: Bei
kleinem γ reicht er weit und die Grenze ist glatt, bei großem γ reicht er nur ein kleines Stück und die Grenze legt sich
um einzelne Punkte.

Jeder Hyperparameter muss mit **Kreuzvalidierung** auf den Trainingsdaten beurteilt werden, niemals am Testdatensatz.
Das Raster unten hat 4 Werte für C und 5 Werte für γ, also 20 Zellen. Jede Zelle wird mit der mittleren Genauigkeit über
5 stratifizierte Folds der 80 Trainingspunkte bewertet.

Im Modus **Du** sind alle Zellen verborgen. Du hast fünf Versuche: Öffne eine Zelle, um ihre kreuzvalidierte
Genauigkeit zu sehen, und das Diagramm zeigt die Entscheidungsregion dieser Maschine, angepasst auf allen
Trainingspunkten. Findest du die beste Zelle, bevor es die Rastersuche tut?

<Simulation />

Wechsle zu **Algorithmus** und drück den Knopf. Die **Rastersuche** (`GridSearchCV` von scikit-learn) öffnet der Reihe
nach jede Zelle, C Zeile für Zeile und γ von links nach rechts, und markiert die Zelle mit der höchsten mittleren
Genauigkeit.

Dann folgt der Schritt, der die Suche ehrlich macht. Die beste Zelle wird auf allen Trainingsdaten neu angepasst und am
**Testdatensatz** bewertet, 100 Punkten, die bei keiner Auswahl benutzt wurden. Dieser Wert liegt meist etwas unter der
besten CV-Genauigkeit: Aus 20 Zellen hast du die gewählt, die am besten aussah, und ein Teil davon ist Zufall.

<TryThis>

- Finde im Modus **Du** innerhalb deiner fünf Versuche die beste Zelle. Welche Zellen hast du zuerst ausgeschlossen, und warum?
- Öffne eine Zelle mit dem größten γ (10). Sieh dir die Region an und vergleiche die Trainingsgenauigkeit mit der CV-Genauigkeit. Was macht ein riesiges γ, und warum ist das Überanpassung?
- Öffne eine Zelle mit dem kleinsten γ (0,1) und einem kleinen C. Die Region ist fast ein gerades Band. Warum ist das Unteranpassung?
- Lass den Algorithmus das Raster füllen und schalte dann die Testpunkte ein. Warum liegt der Testwert etwas unter der besten CV-Genauigkeit?
- Ein Raster wächst schnell: 5 Hyperparameter mit je 10 Werten sind 100.000 Zellen, jede mit 5 Anpassungen. Wie kann es trotzdem helfen, zufällige Zellen auszuprobieren, wie es `RandomizedSearchCV` tut?

</TryThis>

## Der Kernel und der Score

Der RBF-Kernel misst, wie ähnlich sich zwei Punkte sind. γ legt fest, wie schnell die Ähnlichkeit mit dem Abstand fällt:

<Formula tex={String.raw`K(x, x') = \exp\!\bigl(-\gamma\,\lVert x - x'\rVert^2\bigr)`} />

Die Suche wählt die Hyperparameter, die den mittleren Score über die k Folds maximieren. Hier ist der Score die
Genauigkeit und k = 5; das Modell wird auf den Trainingsdaten ohne Fold j angepasst und an Fold j bewertet:

<Formula tex={String.raw`(C^\ast, \gamma^\ast) = \arg\max_{C,\,\gamma}\; \frac{1}{k}\sum_{j=1}^{k} \text{Genauigkeit}\bigl(f_{C,\gamma}^{(-j)},\ \text{Fold } j\bigr)`} />

Erst nach dieser Wahl wird der Testdatensatz benutzt, ein einziges Mal, um zu berichten, wie gut das gewählte Modell ist.

**Fazit:** Hyperparameter werden mit Kreuzvalidierung gewählt, nie mit dem Testdatensatz. Eine Rastersuche probiert jede
Kombination, eine Zufallssuche nur eine Stichprobe davon, und in beiden Fällen ist der Testwert der letzte, ehrliche
Schritt.

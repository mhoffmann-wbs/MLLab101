<script>
	import Simulation from './Simulation.svelte';
	import TryThis from '#lib/ui/TryThis.svelte';
	import Formula from '#lib/ui/Formula.svelte';
</script>

Ein Modell passt zu seinen Trainingsdaten besser als zu allem anderen, deshalb **schmeichelt der Trainingsfehler** ihm.
Interessant ist der Fehler auf Autos, die das Modell nie gesehen hat: der _wahre Fehler_. Das übliche Mittel ist, einen
Teil der Daten als **Testmenge** zurückzuhalten und das Modell dort zu bewerten. Aber auch eine Testmenge ist nur eine
Stichprobe. Welche Autos zufällig darin landen, verändert das Ergebnis, und bei wenigen Testautos verändert es sich stark.

Hier hast du 30 Autos mit ihrem Verbrauch bei verschiedenem Tempo und ein Polynom in dem Grad, den du wählst. Weil die
Daten synthetisch sind, kennen wir den wahren Fehler: Es ist der Fehler, den das auf allen 30 Autos angepasste Modell bei
neuen Autos machen würde. Die Frage dieses Moduls ist, wie nah jedes Verfahren an diesen Wert herankommt.

Im Modus **Du** wählst du die Testautos. Klick auf Autos, um sie zwischen Trainings- und Testmenge zu wechseln, oder nutze
den Knopf für den zufälligen Split, der sechs Testautos zieht und die Schätzung als Punkt festhält. Das Modell wird auf den
übrigen Autos angepasst, und die gestrichelten Linien zeigen, wie weit jedes Testauto von der Kurve entfernt ist. Jeder
Split fügt dem unteren Diagramm einen Punkt hinzu. Vergleiche die Punkte mit der gestrichelten Linie des wahren Fehlers.

<Simulation />

Im Modus **Algorithmus** nimmt die **K-fache Kreuzvalidierung** dem Zufall die Macht. Die 30 Autos werden in K Blöcke
zerlegt, die _Folds_. Jeder Fold ist einmal die Testmenge, während das Modell auf den anderen K − 1 Folds angepasst wird.
Starte den Lauf und geh die Folds Schritt für Schritt durch: Jeder Schritt hebt die Testautos des Folds hervor, zeichnet
seine Kurve (frühere Kurven bleiben blass stehen) und fügt seinen Fehler als Balken hinzu. Am Ende ist der Mittelwert der
K Balken die Schätzung, und ihre Standardabweichung zeigt, wie sehr die Folds sich uneinig sind. Bei K = 30 ist jedes Auto
einmal allein die Testmenge (_Leave-one-out_).

Das zweite Beispiel, **Grad wählen**, nutzt dieselben 30 Autos für die Frage, die die Kreuzvalidierung in der Praxis am
häufigsten beantwortet: Welche Einstellung soll das Modell haben? Das untere Diagramm hat jetzt den Grad von 1 bis 12 auf
der x-Achse. Der blaue Trainingsfehler fällt mit jedem Schritt, er würde also immer für den höchsten Grad stimmen. Im
Modus **Du** sind die sechs Ring-Autos eine _Validierungsmenge_: Für jeden Grad wird das Polynom auf den anderen 24 Autos
angepasst und auf diesen sechs bewertet, die grüne Kurve zeigt das Ergebnis. Wähl mit dem Schieberegler den Grad, dem du
vertraust. Die Anzeigetafel zeigt dann den wahren Fehler deines Grads neben dem Grad, den die 5-fache Kreuzvalidierung
wählt. Im Modus **Algorithmus** läuft die Kreuzvalidierung einmal für jeden Grad: Jeder Schritt zeichnet die K
Fold-Kurven dieses Grads, die kleinen Punkte sind die Fehler der einzelnen Folds und die orange Linie ihr Mittelwert. Der
tiefste Punkt dieser Linie ist der gewählte Grad.

<TryThis>

- Wähle im Modus **Du** die sechs Testautos, die der Kurve am nächsten liegen. Was sagt der Testfehler dann über das Modell? Wähle danach die sechs, die am weitesten entfernt liegen.
- Drück den Knopf für den zufälligen Split 15-mal. Wie breit streuen die Punkte um den wahren Fehler? Ist der Durchschnitt der Punkte besser als ein einzelner Punkt?
- Stell den Grad auf 8 und wiederhole die zufälligen Splits. Warum ergeben manche Splits einen riesigen Fehler, andere dagegen nicht?
- Verschiebe Autos, bis nur noch ein Testauto übrig ist. Wie verlässlich ist diese Schätzung?
- Vergleiche im Modus **Algorithmus** K = 2 mit K = 30. Wo streuen die Folds stärker, was liegt näher am wahren Fehler, und was verliert jede Anpassung, wenn sie auf weniger Autos trainiert?
- Sieh dir die Standardabweichung der Folds an. Wenn ein Fold weit über den anderen liegt, was verrät das über die Daten?
- Drück in **Grad wählen** zweimal den Knopf für den zufälligen Split. Welcher Grad hat jetzt den tiefsten grünen Punkt, und wie groß ist sein wahrer Fehler? Drück weiter: Wie oft wandert der tiefste Punkt?
- Wähl den Grad nur nach dem Trainingsfehler. Wo landest du, und was sagt die Anzeigetafel?
- Lass im Modus **Algorithmus** mit K = 5 und mit K = 30 durchlaufen. Wählen beide denselben Grad? Warum liegen die Fold-Punkte bei Grad 11 so weit auseinander?

</TryThis>

---

## Die Schätzung und ihre Streuung

Zerlege die Daten in K Folds, und sei MSE_k der mittlere quadratische Fehler auf
Fold k des Modells, das auf allen anderen Folds angepasst wurde. Die Schätzung der Kreuzvalidierung ist ihr Mittelwert:

<Formula tex={String.raw`\widehat{\mathrm{Err}}_{\mathrm{CV}} = \frac{1}{K}\sum_{k=1}^{K} \mathrm{MSE}_k`} />

Gib sie zusammen mit der Streuung der Folds an, sd(MSE_1, …, MSE_K).
Ein einzelner Train/Test-Split ist der Sonderfall mit nur einem Fold, deshalb springt seine Schätzung so stark. Ein
größeres K trainiert auf mehr Daten und ist daher weniger pessimistisch, kostet aber K Anpassungen und liefert stark
korrelierte Fold-Fehler.

Um eine Einstellung zu wählen, etwa den Grad d, berechnest du die KV-Schätzung für jeden Kandidaten und nimmst die
kleinste:

<Formula tex={String.raw`d^{*} = \arg\min_{d}\ \widehat{\mathrm{Err}}_{\mathrm{CV}}(d)`} />

Das Modell mit Grad d* wird danach noch einmal auf allen Daten angepasst. Ein einzelner Validierungs-Split kann dieselbe
Aufgabe übernehmen, aber seine Kurve springt genauso wie seine Schätzung, also springt auch ihr tiefster Punkt. Und die
KV-Schätzung des Gewinners ist etwas zu optimistisch, weil er zum Teil durch Glück gewonnen hat: Für eine ehrliche Bewertung
behältst du eine Testmenge zurück, die die Wahl nie gesehen hat.

**Fazit:** Der Trainingsfehler ist zu optimistisch, und eine einzelne Testmenge ist ein Glücksspiel. Die
Kreuzvalidierung bewertet jedes Auto genau einmal als Testauto und mittelt, die Schätzung hängt also nicht mehr von einem
glücklichen Split ab. Schau immer auch auf die Streuung der Folds, nicht nur auf ihren Mittelwert. Dieselbe Mittelung macht auch die Wahl einer Einstellung stabil: Der Trainingsfehler
will immer mehr, ein einzelner Split wählt nach Glück, der tiefste Punkt der KV-Kurve ist eine solide Wahl.

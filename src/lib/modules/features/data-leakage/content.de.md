<script>
	import Simulation from './Simulation.svelte';
	import TryThis from '#lib/ui/TryThis.svelte';
	import Formula from '#lib/ui/Formula.svelte';
</script>

Eine Bibliothek will schon an der Ausleihtheke wissen, welche Ausleihen zu spät zurückkommen, um vorab freundlich zu
erinnern. Sie hat eine Tabelle mit 120 vergangenen Ausleihen: Seitenzahl des Buchs, wie viele frühere Ausleihen des
Mitglieds verspätet waren, ob Prüfungszeit ist, Jahre der Mitgliedschaft und **gesendete Mahnungen**. Das Ziel ist, ob
die Ausleihe verspätet zurückkam.

Ein **Leck** ist jede Information in den Trainingsdaten, die du im Moment der Vorhersage nicht hast. Die Mahnungsspalte
ist so eine: Eine Woche nach dem Fälligkeitsdatum geht ein Brief raus, und nur bei verspäteten Rückgaben. In der
Tabelle der Vergangenheit ist sie gefüllt, weil jede Ausleihe abgeschlossen ist. An der Theke gibt es sie noch nicht.

Was das Modell aus einer undichten Spalte lernt, wird in einer gewöhnlichen Kreuzvalidierung an Zeilen geprüft, die
dasselbe Leck enthalten. Der Wert sieht großartig aus und sagt nichts über den Tag, an dem das Modell live geht.

Im Modus **Du** wählst du die Spalten. Schalte jede ein oder aus und prüf mit „Wann bekannt?“, wann du sie kennen
würdest. Das Scoreboard zeigt die kreuzvalidierte Genauigkeit auf den 120 vergangenen Ausleihen. Drück dann **Live
gehen: nächster Monat**: Das Modell wird auf allen vergangenen Ausleihen angepasst und muss 60 Ausleihen des nächsten
Monats an der Theke vorhersagen, wo die Mahnungen 0 sind, weil noch kein Brief verschickt wurde. Immer „pünktlich“ zu
sagen ist die Messlatte.

<Simulation />

Im Modus **Algorithmus** wählt eine **gierige Vorwärtsauswahl** die Spalten nach kreuzvalidierter Genauigkeit. Sie
beginnt ohne Spalten und nimmt jeweils die Spalte dazu, die die Genauigkeit am meisten verbessert, bis nichts mehr
hilft. Sie nimmt zuerst die Mahnungen, weil die einen fast perfekten Wert liefern, und hört dann auf. Danach geht sie
mit denselben Daten live wie du.

Der Algorithmus hat genau getan, was man ihm aufgetragen hat. Welche Spalten es beim Vorhersagen schon gibt, kann er
nicht wissen: Dem Katalog sieht man den Zeitpunkt einer Spalte nicht an. Dieses Wissen hast du, und hier schlägst du
den Algorithmus.

<TryThis>

- Schalte nur die vier Spalten an, die an der Theke bekannt sind. Notiere die kreuzvalidierte Genauigkeit und geh dann live. Passen die beiden Zahlen zusammen?
- Nimm **gesendete Mahnungen** dazu und vergleiche die kreuzvalidierte Genauigkeit davor und danach. Geh dann live. Woher kommt der Unterschied?
- Nutze nur **gesendete Mahnungen**. Sieh dir nach dem Livegang die Koeffizienten und die Konfusionsmatrix an: Was sagt das Modell für jede Ausleihe voraus?
- Schalte alles aus und geh live. Wie schneidet „immer pünktlich“ auf den vergangenen und auf den Ausleihen des nächsten Monats ab, und warum unterscheiden sich die Werte?
- Starte den Algorithmus und beobachte die Kandidatenbalken. Was müsstest du ihm sagen, damit er die Mahnungen nie wählt?

</TryThis>

---

## Die Formeln

Die Genauigkeit ist der Anteil richtiger Vorhersagen:

<Formula tex={String.raw`\text{Genauigkeit} = \frac{\text{richtige Vorhersagen}}{n}`} />

Die Regel gegen Lecks: Eine Spalte _x_ darf nur genutzt werden, wenn sie spätestens im Moment der Vorhersage bekannt ist:

<Formula tex={String.raw`x \text{ erlaubt} \iff t_{\text{bekannt}}(x) \le t_{\text{Vorhersage}}`} />

Das Modell ist eine logistische Regression auf den erlaubten Spalten:

<Formula tex={String.raw`P(\text{verspätet}) = \sigma\bigl(b + w_1\,\text{Seiten} + w_2\,\text{frühere Verspätungen} + \dots\bigr)`} />

**Fazit:** Ein Wert ist nur etwas wert, wenn das Modell beim Testen sieht, was es im echten Einsatz sehen wird. Frag vor
dem Training bei jeder Spalte: Wann kenne ich das? Eine Spalte, die erst hinterher gefüllt wird, lässt die Vergangenheit
leicht aussehen und versagt genau dann, wenn du sie brauchst. Das kann dir kein Algorithmus abnehmen.

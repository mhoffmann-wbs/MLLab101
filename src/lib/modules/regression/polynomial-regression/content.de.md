<script>
	import Simulation from './Simulation.svelte';
	import TryThis from '#lib/ui/TryThis.svelte';
	import Formula from '#lib/ui/Formula.svelte';
</script>

Ein Auto verbraucht viel, wenn es im Stau kriecht, am wenigsten bei mittlerem Tempo und wieder mehr, sobald der
Luftwiderstand überwiegt. Trägst du den Verbrauch gegen das Tempo auf, entsteht ein **U**, und keine Gerade kann einem U
folgen. Der Trick: Füge Spalten für das quadrierte Tempo, das Tempo hoch drei und so weiter hinzu. Das Modell bleibt
_linear in seinen Koeffizienten_, alles, was du über das Anpassen von Geraden weißt, gilt also weiter, doch die Kurve
kann sich biegen. Die höchste erlaubte Potenz heißt **Grad**: Grad 1 ist eine Gerade, Grad 2 eine Parabel, und jeder
weitere Grad fügt eine Biegung hinzu.

Damit die Zahlen lesbar bleiben, arbeitet das Modell mit **u = (Tempo − 80) / 50**. Das bildet 30 bis 130 km/h auf −1
bis 1 ab.

Im Modus **Du** wählst du einen Grad und stellst für jeden Koeffizienten einen Regler ein. Gefüllte Punkte sind
_Trainingspunkte_, die Daten, aus denen das Modell lernen darf. Ringe sind _Testpunkte_, zurückgehalten für eine Frage:
Wie gut ist das Modell auf Daten, die es nie gesehen hat? Zwei Anzeigetafeln zeigen beide Fehler.

<Simulation />

Wechsle nun zu **Algorithmus**. Er findet für jeden Grad die Koeffizienten mit dem kleinsten Trainingsfehler. Zieh den
Grad nach oben und achte auf zwei Dinge. Die Kurve schmiegt sich immer enger an die Trainingspunkte, der Trainingsfehler
sinkt also nur. Ab Grad 3 steigt aber der Testfehler, und bei hohen Graden explodiert er: Mit 15 Trainingspunkten und 12
freien Koeffizienten kann die Kurve durch die Punkte laufen und dazwischen und darüber hinaus wild ausschlagen. Das ist
**Überanpassung** (Overfitting): Das Modell hat Rauschen auswendig gelernt statt das Muster. Drück **Durchlaufen**, um
es live zu sehen.

Hinter dem Schalter **Beispiel** stecken zwei weitere Beispiele. **Verbrauch, 60 Autos** ist dieselbe Kurve mit viermal
so vielen Daten: Der Trainingsfehler sinkt weiter mit dem Grad, aber der Testfehler bleibt jetzt unter 1, statt in die
Millionen zu explodieren, denn 60 Punkte halten auch eine Kurve hohen Grades fest. Nur an den Rändern, hinter den
letzten Punkten, schlägt sie noch aus. **Handy laden** zeigt die andere Seite. Der Akku lädt erst schnell und dann
immer langsamer, und kein Polynom niedrigen Grades biegt sich so: Eine Gerade liegt weit daneben, und eine Parabel muss
umkehren, sagt also voraus, dass der Akkustand wieder sinkt. Hier ist ein niedriger Grad **unteranpassend** (Underfitting).

<TryThis>

- Stell im Modus **Du** den Grad auf 1 und finde die beste Gerade. Erhöhe dann auf 2 und korrigiere die Kurve. Wie weit kannst du den Trainingsfehler drücken?
- Lass die Kurve bei Grad 4 so wackeln, dass sie nah an den Trainingspunkten vorbeiläuft. Was passiert mit dem Fehler auf neuen Daten?
- Kann deine von Hand gebogene, glatte Kurve den Algorithmus auf den Testpunkten schlagen? Welche der beiden Anzeigetafeln macht das möglich?
- Finde im Modus **Algorithmus** den Grad mit dem kleinsten Testfehler. Passt er zur Form, die du physikalisch erwarten würdest?
- Wechsle zu **Verbrauch, 60 Autos** und lass die Grade noch einmal durchlaufen. Wie hoch wird der Testfehler bei Grad 11 jetzt, verglichen mit 15 Autos?
- Wechsle zu **Handy laden** und passe Grad 2 an. Wo kehrt die Parabel um, und was sagt sie danach voraus? Welcher Grad hat den kleinsten Testfehler?
- Lass den Grad bis 11 durchlaufen und sieh dir den größten Koeffizienten an. Warum brauchen überangepasste Kurven so riesige Koeffizienten?

</TryThis>

---

## Polynom-Merkmale und zwei Fehler

Ein Polynom vom Grad d ist ein lineares Modell auf den Spalten u, u², …, uᵈ:

<Formula tex={String.raw`\hat y = b_0 + b_1 u + b_2 u^2 + \dots + b_d u^d`} />

Die Anpassung minimiert nur den Fehler auf dem Trainingsdatensatz. Beurteilt wird sie am Fehler auf zurückgehaltenen
Punkten:

<Formula tex={String.raw`\text{MSE}_{\text{Train}} = \frac{1}{n_\text{Train}}\sum_{i \in \text{Train}} (y_i - \hat y_i)^2, \qquad \text{MSE}_{\text{Test}} = \frac{1}{n_\text{Test}}\sum_{i \in \text{Test}} (y_i - \hat y_i)^2`} />

Der Trainingsfehler kann mit wachsendem Grad nur fallen, weil ein höherer Grad jeden niedrigeren enthält. Der Testfehler
fällt zuerst und steigt dann. Der Grad mit dem kleinsten Testfehler ist das Modell, das am besten verallgemeinert.

**Fazit:** Ein flexibles Modell kann die Daten, die du ihm gibst, immer anpassen, der Trainingsfehler sagt also wenig.
Beurteile ein Modell am Fehler auf Daten, die es nicht gesehen hat, und wähle die Flexibilität dort, wo dieser Fehler am
kleinsten ist.

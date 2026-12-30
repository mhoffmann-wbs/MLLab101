<script>
	import Simulation from './Simulation.svelte';
	import TryThis from '#lib/ui/TryThis.svelte';
	import Formula from '#lib/ui/Formula.svelte';
</script>

Du trainierst ein Modell mit 15 Autos und erhältst eine Kurve. Ist das _die_ Antwort? Nein: Mit anderen 15 Autos, an
einem anderen Tag gemessen, bekämst du eine etwas andere Kurve. Ein Trainingsset ist zum Teil Zufall. Um ein Modell zu
beurteilen, stell dir vor, du könntest alles viele Male mit frischen Daten aus derselben Welt wiederholen, und stell zwei
Fragen. **Liegt die Kurve im Mittel am richtigen Ort?** (Wenn nicht, hat das Modell einen **Bias**.) **Wie stark
wandert sie von einem Trainingsset zum nächsten?** (Das ist ihre **Varianz**.)

Hier ist die Welt bekannt: Die wahre Verbrauchskurve ist eine Parabel, und jede Messung bekommt Rauschen mit einer
Standardabweichung von 0,35 l/100 km dazu. Das Modell ist ein Polynom vom Grad, den du wählst. Zwanzig Trainingssets
liegen bereit, und jeder Klick auf **Neues Trainingsset** zeigt das nächste. Seine angepasste Kurve gesellt sich zu den
blassen orangefarbenen, und die kräftige grüne Kurve ist ihr Durchschnitt. Die gestrichelte Linie ist die Wahrheit.

<Simulation />

Starte im Modus **Du** bei Grad 0 (eine waagerechte Linie am Mittelwert) und schau auf den grünen Durchschnitt: Er liegt
weit von der gestrichelten Wahrheit entfernt, aber die blassen Kurven liegen dicht beieinander. Das ist hoher Bias bei
niedriger Varianz. Geh auf Grad 7, und das Bild kippt. In der Mitte schmiegt sich der Durchschnitt an die Wahrheit, aber jede einzelne
Kurve schlägt wild aus, am stärksten an den Rändern, und der Fehler bei neuen Autos ist groß. Der erwartete Fehler bei einem neuen Auto setzt sich aus
drei Teilen zusammen: **Bias²**, wie weit die Durchschnittskurve von der Wahrheit entfernt ist; **Varianz**, wie weit
eine einzelne Kurve vom Durchschnitt abweicht; und das **Rauschen**, das kein Modell vorhersagen kann.

Stell die **Ansicht** auf _Lernkurve_, um zu sehen, was mehr Daten bewirken: Für deinen Grad zeigt sie den mittleren Fehler
auf den Trainingspunkten und auf neuen Daten gegen die Größe des Trainingssets.

Wechsle nun zu **Algorithmus**. Er durchläuft die Grade von 0 bis 7, passt bei jedem Grad alle zwanzig Trainingssets an
und fügt dem Diagramm einen Punkt hinzu: Der Bias² fällt, die Varianz steigt, und ihre Summe, der erwartete Fehler, ist
U-förmig. Der letzte Schritt springt zum Grad mit dem kleinsten erwarteten Fehler.

Im Verbrauchsbeispiel ist die Wahrheit selbst eine Parabel, deshalb ist der Bias ab Grad 2 verschwunden. Echte Kurven
sind selten so freundlich. Das zweite Beispiel, **Schnellladen (Knick)**, zeigt ein Handy am Schnellladegerät: Der
Ladestand steigt in 40 Minuten geradlinig bis 80 %, dann bremst das Ladegerät, und die letzten 20 % kriechen immer
langsamer hinterher. Diesen Knick bei 40 Minuten hat kein Polynom, also verfehlt ihn jeder Grad ein wenig, selbst im
Durchschnitt. Der Bias² fällt bis Grad 3 schnell und bleibt dann deutlich über null. Der beste Grad ist der, bei dem sich
der verbleibende Bias und die wachsende Varianz die Waage halten, und sein Fehler ist eine Mischung aus allen drei Teilen
statt fast reines Rauschen.

<TryThis>

- Vergleiche die Grade 0, 2 und 7 mit allen 20 Kurven. Welcher hat den meisten Bias, welcher die meiste Varianz und welcher die kleinste Summe?
- Ab welchem Grad explodiert die Varianz? Schau zuerst an die Ränder des Tempobereichs, dann auf die Zahlen.
- Lies bei jedem Grad den Rauschanteil ab. Kann irgendein Grad den erwarteten Fehler unter ihn drücken?
- Wähle in der Ansicht _Lernkurve_ den Grad 2. Wo treffen sich die beiden Kurven, und warum auf dieser Höhe?
- Wähle in der Ansicht _Lernkurve_ den Grad 7. Wie viele Daten braucht es, bis Trainingsfehler und wahrer Fehler nah beieinander liegen? Was sagt das über flexible Modelle bei wenig Daten?
- Wechsle zu **Schnellladen** und zeig bei Grad 3 alle 20 Kurven. Wo verfehlt der grüne Durchschnitt die gestrichelte Wahrheit? Wird es bei Grad 5 besser?
- Such in **Schnellladen** den besten Grad. Wie groß ist sein Bias² im Vergleich zum Rauschen? Vergleiche mit dem besten Grad im Verbrauchsbeispiel.
- Öffne in **Schnellladen** bei Grad 2 die _Lernkurve_. Sinkt der Fehler auf neuen Daten mit wachsendem n bis zur Rauschlinie? Was hilft mehr: mehr Daten oder ein anderes Modell?

</TryThis>

---

## Die Zerlegung

Die wahre Kurve heiße f(x), die verrauschte Messung y = f(x) + ε mit Varianz σ², und die angepasste Kurve f̂(x), die vom
Trainingsset abhängt. Mittelt man über Trainingssets (geschrieben E), ist der erwartete quadratische Fehler an einem
neuen Punkt:

<Formula tex={String.raw`E\bigl[(y - \hat f(x))^2\bigr] = \underbrace{\bigl(E[\hat f(x)] - f(x)\bigr)^2}_{\text{Bias}^2} + \underbrace{E\bigl[(\hat f(x) - E[\hat f(x)])^2\bigr]}_{\text{Varianz}} + \underbrace{\sigma^2}_{\text{Rauschen}}`} />

Die Zahlen auf der Anzeigetafel mitteln das über 41 Stellen der x-Achse (Tempo oder Minuten) und über die 20 Trainingssets. Im echten Leben kennst du f
nicht und kannst Bias und Varianz so nicht berechnen. Die Idee leitet trotzdem die Praxis: Ein zu einfaches Modell
passt zu wenig an (Bias), ein zu flexibles passt zu stark an (Varianz), und das beste liegt dazwischen. Die
Kreuzvalidierung schätzt die Summe aus Daten, die du wirklich hast. Und wenn die wahre Kurve nicht in der Modellfamilie liegt, wie beim
Knick der Ladekurve, hat der Bias einen eigenen Boden: Mehr Daten verkleinern die Varianz, aber nur ein anderes Modell
beseitigt diesen Boden.

**Fazit:** Der Fehler auf neuen Daten ist Bias² plus Varianz plus Rauschen. Flexibilität tauscht das Erste gegen das Zweite, und das Rauschen ist ein Boden, unter den niemand kommt. Mehr Daten
verkleinern die Varianz, deshalb brauchen flexible Modelle viele davon. Liegt die Wahrheit außerhalb der Modellfamilie, erreicht der Bias nie
null, und das beste Modell nimmt ein wenig davon in Kauf.

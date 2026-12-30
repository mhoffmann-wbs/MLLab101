<script>
	import Simulation from './Simulation.svelte';
	import TryThis from '#lib/ui/TryThis.svelte';
	import Formula from '#lib/ui/Formula.svelte';
</script>

Ein neuronales Netz zu trainieren heißt, auf einer **Verlustfläche** bergab zu gehen, die du nicht sehen kannst. Ein
echtes Netz hat tausende Parameter, die Fläche liegt also in tausenden Dimensionen. Alles, was du erfährst, ist lokal:
An der Stelle, an der du stehst, sagt dir der **Gradient**, wo es bergauf geht und wie steil. Ein **Optimierer** ist die
Regel, die aus diesem Gefälle den nächsten Schritt macht:

- **Gradientenabstieg** geht gegen den Gradienten, so weit wie der Gradient es vorgibt, skaliert mit der Lernrate η.
- **Momentum** merkt sich eine Geschwindigkeit, wie eine Kugel, die bergab rollt: Schritte in gleicher Richtung addieren sich, Zickzack hebt sich auf.
- **Nesterov**-Momentum blickt voraus: Es misst das Gefälle dort, wohin die Geschwindigkeit es gleich trägt.
- **Adam** führt gleitende Mittelwerte des Gradienten und seines Quadrats und skaliert den Schritt jedes Parameters einzeln.

Hier stehen zwei Parameter für die tausenden. Das **Tal** ist eine lange, schmale Rinne, die gegen die Achsen geneigt ist.
Die **Banane** ist ein gekrümmtes Tal mit fast flachem Boden. Beide sind für den einfachen Gradientenabstieg berüchtigt
unbequem.

Im Modus **Du** bist du der Optimierer, im Nebel: Die Höhenlinien sind verborgen. Du siehst den Pfeil, der an deiner
Position bergab zeigt, den Verlust an jedem besuchten Punkt und sonst nichts. Klick auf die Karte, um in Richtung dieses
Punkts zu gehen (ein einzelner Schritt hat eine Maximallänge), oder geh mit dem Knopf einen Schritt entlang des Pfeils;
die Länge stellst du mit dem Regler ein. Du hast 15 Schritte, und es zählt der niedrigste Verlust, den du erreichst. Nach
dem letzten Schritt wird die Karte aufgedeckt.

<Simulation />

Wechsle dann zu **Algorithmus**. Die Höhenlinien sind sichtbar, und ein Optimierer geht vom selben Start los. Wähle den
Optimierer, stelle seine Lernrate (logarithmisch) und bei Momentum und Nesterov μ ein und drücke Play. Das Diagramm zeigt
den Verlust nach jedem Schritt auf einer logarithmischen Achse: Eine fallende Gerade heißt, dass der Verlust pro Schritt
um einen festen Faktor schrumpft. **Alle vier** zeichnet die vier Optimierer gleichzeitig, jeweils mit Einstellungen, die
für die Fläche abgestimmt wurden. Die Anzeige vergleicht den niedrigsten Verlust innerhalb von 15 Schritten, deinen und
den des gewählten Optimierers. Sie umfasst viele Größenordnungen, achte also auf die Exponenten. Explodiert der Verlust,
verlässt der Pfad die Karte, und ein Hinweis sagt es: Die Lernrate war zu groß.

Was du im **Tal** siehst: Der Gradientenabstieg kreuzt die Rinne immer wieder und kriecht daran entlang. Seine Schrittweite
wird von der steilen Richtung begrenzt (ab η = 2/25 = 0,08 divergiert er), der Talboden bräuchte aber große Schritte.
Momentum mittelt das Zickzack weg und läuft am Boden entlang. Adam hilft hier weniger, als man denkt: Es skaliert _x_ und
_y_ getrennt, aber dieses Tal ist geneigt, sodass kein Paar achsenweiser Schrittweiten zu ihm passt. Auf der **Banane**,
wo der Gradient entlang des Bodens winzig ist, zahlt sich Adams Skalierung aus.

<TryThis>

- Kannst du im Modus **Du** den einfachen Gradientenabstieg im Tal innerhalb von 15 Schritten schlagen? Wo hast du am meisten verloren? Zickzackt dein Weg wie der des Algorithmus?
- Wähle im Modus **Algorithmus** den Gradientenabstieg im Tal und erhöhe die Lernrate schrittweise. Ab wann divergiert er? Vergleiche mit 2/25 = 0,08.
- Wähle Momentum im Tal und erhöhe μ auf 0,9 bei einer Lernrate von 0,05. Was passiert mit dem Pfad und mit dem Verlustdiagramm? Was macht die Kugel am Talgrund?
- Vergleiche Adam im Tal und auf der Banane mit 100 Schritten. Auf welcher Fläche schlägt es den Gradientenabstieg?
- Wie viele Schritte braucht jeder Optimierer auf der Banane, um unter einen Verlust von 0,01 zu kommen? Nutze den Schieberegler und das Verlustdiagramm.
- Wechsle zu **alle vier** und stelle die Lernraten auf denselben Wert. Welcher Optimierer reagiert am empfindlichsten darauf?
- Wähle **Zwei Täler** und geh im Nebel los. Der Pfeil zeigt ins flache Tal. Findest du das tiefere innerhalb von 15 Schritten?
- Wähle bei **Zwei Täler** Momentum und schieb μ in kleinen Schritten von 0,5 auf 0,9. In welchem Tal endet der Pfad jeweils?
- Erhöhe bei **Zwei Täler** Adams Lernrate von 0,1 auf 0,3. Was ändert sich, und ist der Lauf mit 0,3 innerhalb von 15 Schritten besser?

</TryThis>

---

## Zwei Täler

Wähle die Fläche **Zwei Täler**. Ein flaches Tal (Verlust 0,60) liegt neben einem tieferen (Verlust 0), dazwischen ein
Grat, der an seiner niedrigsten Stelle 1,32 hoch ist. Du startest bei einem Verlust von 7,3 auf der flachen Seite. Jeder
Optimierer kennt nur das Gefälle dort, wo er steht, und hier zeigt es ins flache Tal.

Mit den Standardeinstellungen bei **alle vier** landen Gradientenabstieg, Nesterov und Adam im flachen Tal bei 0,60, dem
**lokalen Minimum**. Nur Momentum (η = 0,05, μ = 0,7) hat am Grat genug Schwung, um darüber zu rollen, und endet im
tiefen Tal, dem **globalen Minimum**: 0,012 nach 15 Schritten. Mehr Momentum heißt nicht einfach besser: Mit μ = 0,9
läuft der Pfad ins tiefe Tal, schießt darüber hinaus und rollt ins flache zurück. In welchem Tal ein Lauf endet, springt
hin und her, wenn du η oder μ änderst. Im Nebel hast du einen Vorteil, den die Optimierer nicht haben: Du kannst
beschließen, gegen den Pfeil zu gehen und zu erkunden.

Die Verlustfläche eines echten Netzes hat viele solcher Täler. Das ist ein Grund, warum dasselbe Netz von verschiedenen
Zufallsstarts aus zu verschiedenen Ergebnissen kommt. In der Praxis sind die Täler, in denen ein großes Netz landet,
allerdings meist etwa gleich gut.

---

## Vier Update-Regeln

Der Gradientenabstieg geht gegen den Gradienten, mit der Lernrate η:

<Formula tex={String.raw`\theta \leftarrow \theta - \eta\,\nabla f(\theta)`} />

Momentum ergänzt eine Geschwindigkeit v mit Abklingfaktor μ (üblich 0,9):

<Formula tex={String.raw`v \leftarrow \mu v - \eta\,\nabla f(\theta), \qquad \theta \leftarrow \theta + v`} />

Nesterov wendet dieselbe Geschwindigkeit an, korrigiert sie aber mit dem Gefälle am vorausgeschauten Punkt. Adam führt
für jeden Parameter einzeln einen gleitenden Mittelwert m des Gradienten und einen gleitenden Mittelwert s seines
Quadrats und teilt den einen durch die Wurzel des anderen:

<Formula tex={String.raw`m \leftarrow \beta_1 m + (1-\beta_1)\,g, \quad s \leftarrow \beta_2 s + (1-\beta_2)\,g^2, \quad \theta \leftarrow \theta - \hat\eta\,\frac{m}{\sqrt{s}+\varepsilon}`} />

mit der biaskorrigierten Lernrate

<Formula tex={String.raw`\hat\eta = \eta\,\frac{\sqrt{1-\beta_2^{\,t}}}{1-\beta_1^{\,t}}`} />

Dabei ist g = ∇f(θ), t zählt die Schritte, β₁ = 0,9, β₂ = 0,999 und ε = 10⁻⁸. Das sind die Regeln, mit denen
scikit-learn seine neuronalen Netze trainiert, und das Python-Beispiel oben führt sie auf der gewählten Fläche aus.

**Fazit:** Die Lernrate wiegt schwerer als der Name des Optimierers: zu groß divergiert, zu klein kriecht. Momentum hilft
in schmalen Tälern, und Adams parameterweise Skalierung hilft, wenn die Gradienten der Parameter sehr verschieden groß
sind. In der Praxis ist es meist die Standardwahl, aber kein Wundermittel, und in einem geneigten Tal kann ein gut
eingestelltes Momentum es schlagen.

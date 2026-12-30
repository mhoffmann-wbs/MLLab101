<script>
	import Simulation from './Simulation.svelte';
	import TryThis from '#lib/ui/TryThis.svelte';
	import Formula from '#lib/ui/Formula.svelte';
</script>

Fläche und Entfernung helfen beide bei der Vorhersage der Miete, hängen aber zusammen: Große Wohnungen liegen eher
weiter draußen. Ein Modell mit freien Gewichten kann das ausnutzen und der Fläche ein großes, der Entfernung ein
großes gegenläufiges Gewicht geben. Die Anpassung sieht gut aus, aber das Modell stützt sich nun stark auf zwei
Merkmale, die sich teilweise aufheben, und eine kleine Änderung der Daten lässt beide Gewichte ausschlagen.
**Regularisierung** begegnet dem mit einem **Budget** für die Gewichte: Sie dürfen nicht darüber hinaus wachsen.

Die Karte unten hat für jedes Gewicht eine Achse (in Euro pro Standardabweichung, beide sind also vergleichbar). Jeder
Punkt darauf ist ein Modell, und die Höhenlinien zeigen seinen MSE: Der kleinste Fehler liegt in der Mitte der
Höhenlinien, ganz ohne Budget. Das Budget ist ein Bereich um den Ursprung. **Ridge** misst die Gewichte mit der
euklidischen Länge ‖w‖₂ und bekommt einen **Kreis**. **Lasso** addiert die Beträge, ‖w‖₁, und bekommt eine **Raute**.

Im Modus **Du** klickst du auf die Karte, um deine Gewichte zu wählen. Liegt dein Punkt außerhalb des Budgets, wird er
an den Rand zurückgezogen. Das beste Modell im Budget liegt dort, wo die niedrigste Höhenlinie den Bereich gerade
berührt.

<Simulation />

Wechsle nun zu **Algorithmus**. Er zeigt genau diesen Berührpunkt für das aktuelle Budget und die Kurve der
Berührpunkte für jedes Budget, den _Regularisierungspfad_. Das zweite Diagramm zeigt die beiden Gewichte entlang dieses
Pfades. Mit **Budget schrumpfen lassen** siehst du, wie sie kleiner werden. Bei Ridge schrumpfen beide Gewichte glatt
gegen null, erreichen es aber nie. Die Raute von Lasso hat Ecken auf den Achsen, und die Höhenlinien berühren oft zuerst
eine Ecke. Dort ist ein Gewicht genau 0: Lasso hat ein Merkmal herausgeworfen.

Das zweite Beispiel, **Fünf Merkmale**, nimmt die Zahl der Zimmer, die Etage und die Hausnummer hinzu. Fünf Gewichte
passen nicht mehr auf eine Karte. Du stellst sie deshalb mit je einem Regler ein, und ein Balkendiagramm vergleicht sie
mit den Kleinste-Quadrate-Gewichten. Die Zimmerzahl folgt eng der Fläche, und die Hausnummer hat mit der Miete nichts zu
tun; ohne Budget bekommt sie zufällig trotzdem ein kleines Gewicht. Schrumpft das Lasso-Budget, verlassen die Merkmale
das Modell eines nach dem anderen: zuerst die Hausnummer, dann die Etage, dann die Entfernung, dann die Zimmer. Die
Fläche bleibt am längsten. Ridge behält alle fünf und gibt den Zimmern sogar mehr Gewicht als die kleinsten Quadrate:
Es verteilt das Gewicht auf Merkmale, die dasselbe erzählen.

<TryThis>

- Wähle **Lasso** und Budget 150 und wechsle dann zu **Algorithmus**. Welches Gewicht ist genau 0? Erhöhe das Budget, bis das zweite Gewicht auftaucht. Bei welchem Budget ist das?
- Wähle **Ridge** mit demselben Budget 150. Überleben beide Gewichte? Vergleiche die beiden MSE und sag, welches Modell bescheidener ist.
- Such im Modus **Du** einen Punkt im Budget mit einem niedrigeren MSE als bisher. Kannst du den Algorithmus schlagen? Warum kommst du nie unter seinen Wert?
- Zieh das Budget gegen 0. Beide Modelle enden am selben Ort, gehen aber verschiedene Wege. Wie unterscheiden sich die Pfade?
- Lass das Budget bei Lasso und bei Ridge schrumpfen. Warum macht die Ecke der Raute, aber nicht der Kreis, ein Gewicht genau 0?
- Wechsle zum Beispiel **Fünf Merkmale** und lass das Budget bei 250. Verteil im Modus **Du** das Budget nur auf Fläche, Entfernung und Zimmer. Wie nah kommst du an den Algorithmus heran?
- Wechsle im Fünf-Merkmale-Beispiel zu **Algorithmus** mit Lasso und lass das Budget schrumpfen. Die Entfernung hat ohne Budget das zweitgrößte Gewicht und fliegt trotzdem vor den Zimmern heraus. Woran könnte das liegen?

</TryThis>

---

## Strafterm und Budget

Scikit-learn schreibt beide Modelle als Strafterm, der zum quadratischen Fehler addiert wird. Mit Gewichten w und
Achsenabschnitt b (der nie bestraft wird) minimieren Ridge und Lasso

<Formula tex={String.raw`\text{Ridge:}\ \lVert y - Xw - b\rVert^2 + \alpha \lVert w\rVert_2^2 \qquad \text{Lasso:}\ \frac{1}{2n}\lVert y - Xw - b\rVert^2 + \alpha \lVert w\rVert_1`} />

Die Karte zeigt die gleichwertige Form mit Nebenbedingung: der kleinste MSE unter allen Gewichten mit Budget t,

<Formula tex={String.raw`\min_{w}\ \text{MSE}(w) \quad \text{unter der Bedingung} \quad \lVert w\rVert_2 \le t \ \text{(Ridge)} \quad \text{bzw.} \quad \lVert w\rVert_1 \le t \ \text{(Lasso)}`} />

Zu jedem Budget t gibt es ein α mit denselben Gewichten und umgekehrt: Ein großes α ist ein kleines Budget. Die Anzeige
im Modus Algorithmus nennt dieses α. Ridge und Lasso skalieren α unterschiedlich, ihre α-Werte sind also nicht
vergleichbar. Weil der Strafterm die Gewichte miteinander vergleicht, werden die Merkmale zuerst standardisiert. Der
Achsenabschnitt wird nicht bestraft und bleibt deshalb bei der Durchschnittsmiete.

**Fazit:** Ein Budget für die Gewichte hält das Modell bescheiden und stabil, wenn sich Merkmale überlappen. Ridge
verkleinert alle Gewichte glatt; die Ecken von Lasso setzen einige genau auf null und wählen so Merkmale für dich aus.

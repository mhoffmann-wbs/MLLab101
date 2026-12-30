<script>
	import Simulation from './Simulation.svelte';
	import TryThis from '#lib/ui/TryThis.svelte';
	import Formula from '#lib/ui/Formula.svelte';
</script>

Ein lineares Modell zeichnet in seinen Spalten eine Gerade (oder eine flache Ebene), mehr nicht. Die Spalten müssen aber
nicht die rohen Eingaben sein. Eine Leihradstation erfasst die Temperatur **t** und ob Wochenende ist (**w** = 1) oder
ein Werktag (**w** = 0). Die Ausleihen steigen mit der Temperatur und sinken bei großer Hitze wieder, das ist eine
Biegung, und am Wochenende reagieren sie stärker auf die Temperatur, das ist eine andere Steigung. Eine Gerade in t und
w kann beides nicht.

Also füge Spalten hinzu. Eine Spalte **t²** lässt die Gerade sich biegen, und eine Spalte **t·w** gibt dem Wochenende
eine eigene Steigung. Das Modell bleibt _linear in seinen Gewichten_, die Anpassung läuft also genau wie zuvor. Nur das
Bild in t ändert sich: Es ist keine Gerade mehr.

Im Modus **Du** baust du die Spalten. Schalte die Chips ein und aus, und das Modell passt die besten Gewichte genau für
diese Spalten an den 40 Trainingsstunden an (gefüllte Marken). Die 20 Teststunden (hohle Marken) werden zurückgehalten.
Kreise sind Werktage, Quadrate Wochenenden, und dein Modell zeichnet zwei Kurven: durchgezogen für Werktage, gestrichelt
für Wochenenden. Die Anzeigetafel vergleicht deinen Testfehler mit dem des Algorithmus. Du kannst auch die wahre Kurve
einblenden, aus der die Daten erzeugt wurden.

<Simulation />

Wechsle nun zu **Algorithmus**. Statt Spalten einzeln zu wählen, erzeugt `PolynomialFeatures` alle bis zu einem Grad:
Bei Grad 2 auf t und w sind das t, w, t², t·w und w². Erhöhst du den Grad, wächst die Liste schnell, bei Grad 5 sind es
20 Spalten, während der Trainingsfehler nur sinkt. Der Testfehler fällt stark, sobald t² und t·w dabei sind, und
bewegt sich danach kaum noch: Die Daten enthalten etwa 10 Ausleihen Rauschen, das keine Spalte erklären kann. Der
Schalter **nur Wechselwirkungen** behält t·w, lässt aber die Potenzen weg, so siehst du, was jede Familie von Spalten
beiträgt.

<TryThis>

- Beginne nur mit t und w. Wie weit liegt der Testfehler vom Rauschniveau von etwa 10 entfernt, und warum können die beiden geraden, parallelen Linien es nicht besser?
- Schalte t² ein. Welcher der beiden Werte verbessert sich, und wie verändern sich die Kurven? Füge dann t·w hinzu und vergleiche die durchgezogene mit der gestrichelten Kurve.
- Blende die wahre Kurve ein. Welches ihrer beiden Merkmale musstest du hinzufügen, um nahe heranzukommen?
- Füge w² neben w hinzu. Was passiert mit den Werten und den Gewichten? Warum sind die beiden Spalten gleich?
- Erhöhe im Modus **Algorithmus** den Grad von 2 auf 5. Lohnt der kleine Gewinn beim Testfehler 15 zusätzliche Spalten? Vergleiche mit dem Schalter für nur Wechselwirkungen.

</TryThis>

---

## Die Formeln

Mit den Spalten t, w, t² und t·w lautet das Modell

<Formula tex={String.raw`\hat y = b + \beta_1\,t + \beta_2\,w + \beta_3\,t^2 + \beta_4\,t\,w`} />

Jeder Term ist eine Spalte mal ein Gewicht, es ist also ein lineares Modell in den Gewichten, so gebogen es in t auch
aussieht. Was die Spalten bewirken, siehst du an der Steigung in t:

<Formula tex={String.raw`\frac{\partial \hat y}{\partial t} = \beta_1 + 2\,\beta_3\,t + \beta_4\,w`} />

Der Term 2·β₃·t lässt die Steigung mit der Temperatur wechseln (die Biegung). Der Term β₄·w addiert am Wochenende einen
festen Betrag zur Steigung: Die Wechselwirkung gibt dem Wochenende seine eigene Steigung. `PolynomialFeatures(degree=d)`
erzeugt jedes Produkt der Eingaben, dessen Exponenten sich zu höchstens d addieren.

**Fazit:** Ein lineares Modell ist nur so flexibel wie seine Spalten. Quadrate geben ihm Biegungen, Produkte
Wechselwirkungen, und der Algorithmus bleibt derselbe. Mehr Spalten bedeuten aber auch mehr Platz, dem Rauschen
nachzulaufen, prüfe sie also an Testdaten.

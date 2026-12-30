<script>
	import Simulation from './Simulation.svelte';
	import TryThis from '#lib/ui/TryThis.svelte';
	import Formula from '#lib/ui/Formula.svelte';
</script>

Ein Boosting-Modell mit hundert Bäumen ist eine Blackbox: Du kannst es nach einer Vorhersage fragen, aber nicht, wie sie
von einem einzelnen Merkmal abhängt. **Partial Dependence** beantwortet das mit roher Gewalt. Wähle ein Merkmal, etwa das
Einkommen. Nimm einen Antrag, lass alles an ihm, wie es ist, setze nur das Einkommen auf einen Wert aus einem Gitter und
frag das Modell. Wiederhole das für jeden Gitterwert, und du bekommst eine Kurve für diesen Antrag: eine **ICE-Linie**
(individual conditional expectation). Mach das für alle 240 Trainingsanträge und mittle die Linien: Dieser Mittelwert ist
die **Partial-Dependence-Kurve (PD)**.

Das Gitter ist das von scikit-learn: 20 gleich weit entfernte Werte zwischen dem 5. und dem 95. Perzentil des Merkmals.
Die Striche am unteren Rand (der _Rug_) zeigen, wo die Trainingszeilen wirklich liegen.

Im Modus **Du** skizzierst du die Kurve, bevor du irgendetwas siehst. Zieh die sechs Griffe, um zu sagen, wie wahrscheinlich
die Rückzahlung im Mittel bei jedem Wert des Merkmals ist. Das Scoreboard zeigt den quadratischen Mittelabstand (RMSD)
zwischen deiner Skizze und der PD-Kurve; mit dem Schalter blendest du die Kurve ein.

<Simulation />

Wechsle dann zu **Algorithmus** und drück den Knopf. Zuerst erscheinen fünf einzelne Anträge, jeder mit eigener Linie und
einem Punkt, wo er wirklich liegt, dann alle 240 Linien und schließlich ihr Mittelwert in Orange.

---

## Zentrierte Linien

Im Diagramm zur Schuldenquote beginnen die 240 Linien auf sehr unterschiedlichen Höhen, von P = 0,07 bis 0,98. So ist
schwer zu sehen, welche weit fallen und welche sich kaum bewegen. Stelle **Beispiel** auf **Zentrierte Linien**: Jede
Linie wird so verschoben, dass sie am linken Ende des Gitters bei 0 beginnt. Das ist der **zentrierte ICE-Plot** (c-ICE).
Jede Linie zeigt jetzt nur noch, wie stark sich P(zurückgezahlt) dieses Antrags ändert, und der orange Mittelwert ist die
PD-Kurve, genauso verschoben.

Die Linien sind nach Einkommen gefärbt. Bei der Schuldenquote enden sie zwischen −0,80 und −0,01, die mittlere Hälfte
zwischen −0,49 und −0,20. Anträge unter 30 T€ Einkommen verlieren im Schnitt 0,44, die mit 45 T€ oder mehr nur 0,22. Der
Mittelwert von −0,35 beschreibt fast niemanden: Der Fächer der Linien ist das ehrliche Bild. Ein Teil des Unterschieds
kommt von der Wahrscheinlichkeitsskala (wer mit hohem Einkommen nahe 0,95 startet, hat pro Schritt in Log-Odds weniger
Platz nach unten), ein Teil ist das, was die Bäume gelernt haben.

<TryThis>

- Skizziere zuerst das **Einkommen** und blende dann die PD-Kurve ein. Wo steigt sie am stärksten, wo ist sie flach? Ein Baummodell kann nur Stufen zeichnen: Was heißt das für deine glatte Skizze?
- Bau die **Einkommens**-Kurve auf und sieh dir die 240 dünnen Linien an. Steigen alle? Wie unterschiedlich sind Höhe und Steigung?
- Wechsle zur **Schuldenquote**. Der wahre Effekt beginnt erst bei etwa 25 %. Skizziere ihn vorab, bau dann die Kurve auf: Stimmt die PD-Kurve unter 25 % mit dir überein? Warum sind dort nur etwa die Hälfte der Linien flach?
- Vergleiche im selben Diagramm einen Antrag mit hohem und einen mit niedrigem Einkommen. Warum kostet derselbe Anstieg der Schuldenquote den einen mehr?
- Wechsle zu **Jahre im Job** und sieh dir die gestrichelten Teile an. Warum bekäme eine 21-Jährige eine Linie bis 20 Jahre im Job? Welcher Anteil aller ICE-Punkte ist unmöglich?
- Vergleiche die Kurve für **Jahre im Job** mit der für das **Einkommen**: Welcher von beiden würdest du mehr trauen, und warum?
- Wechsle zu **Zentrierte Linien** und skizziere die zentrierte Kurve der Schuldenquote: Wie weit fällt P(zurückgezahlt) im Mittel zwischen 9 % und 44 %? Bau sie dann auf und vergleiche die violetten mit den blauen Linien.
- Welche Anträge gewinnen im zentrierten Einkommens-Diagramm am meisten durch ein höheres Einkommen? Beschreibt der Mittelwert eine typische Linie?

</TryThis>

---

## Was die Kurven sagen können und was nicht

PD an einem Gitterwert v ist die mittlere Vorhersage, wenn jeder Antrag den Wert v bekommt:

<Formula tex={String.raw`\text{PD}_j(v) = \frac{1}{n}\sum_{i=1}^{n} f\bigl(x_i \text{ mit } x_{ij} := v\bigr)`} />

Dabei ist f das P(zurückgezahlt) des Modells, x<sub>i</sub> der Antrag i und x<sub>ij</sub> sein Merkmal j. Eine ICE-Linie ist
ein einzelner Summand dieser Summe, über v aufgetragen.
Eine zentrierte ICE-Linie zieht den Wert der Linie am ersten Gitterpunkt v<sub>1</sub> ab:

<Formula tex={String.raw`\text{cICE}_i(v) = f\bigl(x_i \text{ mit } x_{ij} := v\bigr) - f\bigl(x_i \text{ mit } x_{ij} := v_1\bigr)`} />

**Der Mittelwert kann die Linien verbergen.** Eine flache PD-Kurve kann aus Linien bestehen, die steigen, und anderen,
die fallen. Die Schuldenquote zeigt eine mildere Form: Unter 25 % ist der Mittelwert fast flach, doch viele einzelne
Linien wackeln, und über 25 % fallen die Linien unterschiedlich stark, weil die Anträge verschiedene Einkommen haben.
Wenn die Linien nicht parallel laufen, hängt die Wirkung des Merkmals von den anderen Merkmalen ab, und der Mittelwert
allein verrät das nicht. Das kann eine Wechselwirkung sein, die die Bäume gelernt haben, oder schlicht die
Wahrscheinlichkeitsskala: Wer schon bei 0,95 liegt, kann kaum noch steigen, wer bei 0,5 liegt, sehr wohl. Dieselbe
Änderung der Log-Odds verschiebt ihre Wahrscheinlichkeiten unterschiedlich stark.

**PD benutzt Anträge, die es nicht geben kann.** Wer bei einer 21-Jährigen die Jahre im Job auf 20 setzt, kombiniert Werte,
die nie zusammen vorkommen, und das Modell hat so etwas nie gesehen. PD mittelt über diese erfundenen Zeilen, als wären
sie echt. Das passiert immer, wenn Merkmale korreliert sind; bei Jahren im Job und Alter steckt es fest in den Daten. Ein
gängiges Gegenmittel sind **ALE-Plots** (accumulated local effects): Sie vergleichen nur Anträge mit benachbarten
Merkmalswerten und bleiben so in Bereichen mit Daten.

**Fazit:** Eine ICE-Linie zeigt, was das Modell mit einem Antrag macht, wenn ein Merkmal wandert, und die PD-Kurve ist ihr
Mittelwert. Sieh dir die Linien an, bevor du dem Mittelwert traust, und sei vorsichtig, wo das Merkmal an andere gebunden ist.

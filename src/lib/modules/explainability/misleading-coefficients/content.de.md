<script>
	import Simulation from './Simulation.svelte';
	import TryThis from '#lib/ui/TryThis.svelte';
	import Formula from '#lib/ui/Formula.svelte';
</script>

Der logistischen Regression vertraut man, weil man sie lesen kann. Jedes Merkmal bekommt eine Zahl, und es ist verlockend,
diese Liste als Rangfolge von Gründen zu lesen: großer Koeffizient, großer Einfluss. Ein **Koeffizient** ist die Änderung
der Log-Odds des Ergebnisses, wenn das Merkmal um eine Einheit steigt, **alles andere gleich**. Beide Hälften dieses Satzes
können schiefgehen: „Eine Einheit“ hängt davon ab, wie die Spalte gemessen wird, und „alles andere gleich“ gilt nicht
mehr, wenn sich Merkmale gemeinsam bewegen.

Hier hat eine Bank eine logistische Regression auf 240 früheren Kreditanträgen angepasst. Sie sagt die Rückzahlung aus
Einkommen, Schuldenquote, Jahren im Job und der Antragsnummer voraus (eine Nummer, die die Bank vergibt und die nichts
bedeuten kann). Im Modus **Du** beantwortest du zuerst eine einfache Frage: Welches Merkmal ist am wichtigsten? Wähle es
anhand der rohen Koeffizienten. Danach werden die drei Schalter frei, und jeder schreibt das Modell um, ohne dass sich
ändert, was es vorhersagt:

- **Einkommen in € statt T€.** Dasselbe Einkommen, tausendmal größere Zahlen, also ein tausendmal kleinerer Koeffizient.
- **Pro Standardabweichung.** Jeder Koeffizient wird mit der Streuung seiner Spalte multipliziert und misst dann die
  Änderung der Log-Odds für einen typischen Schritt des Merkmals. Jetzt sind die Größen vergleichbar.
- **Ein korrelierter Zwilling.** Das Alter kommt zu den Jahren im Job. Beide laufen gemeinsam (Korrelation 0,79), und das
  Modell muss einen Effekt auf zwei Spalten verteilen.

Neben den Balken zeigen Genauigkeit und Log-Loss auf den Testdaten, wie wenig sich das Modell ändert. Das Scoreboard
vergleicht deine Wahl mit dem Merkmal, das pro Standardabweichung den größten Koeffizienten hat.

<Simulation />

Wechsle zu **Algorithmus**. Er schreibt das Modell nacheinander sechsmal um: T€, €, pro Standardabweichung, zurück zu T€,
dann mit Alter, dann wieder roh mit Alter. Die Balken springen, während Genauigkeit und Log-Loss gleich bleiben. Darunter
ordnet eine Tabelle die Merkmale auf drei Arten: nach dem rohen Koeffizienten, nach dem Koeffizienten pro
Standardabweichung und nach der **Permutationswichtigkeit**, die eine Spalte der Testzeilen mischt und misst, wie stark
der Log-Loss steigt. Nur die letzte fragt, was das Modell wirklich verliert.

Was die Zahlen sagen. Die rohen Koeffizienten sind 0,092 für das Einkommen (pro T€), −0,062 für die Schuldenquote, 0,066
für die Jahre im Job und −0,00018 für die Antragsnummer: Die Rauschspalte wirkt wie das unwichtigste Merkmal, nur weil ihre
Werte im Tausenderbereich liegen. Pro Standardabweichung werden daraus 0,93, −0,67, 0,49 und −0,45. Das Einkommen liegt
vorn, aber die Antragsnummer ist jetzt fast so groß wie die Jahre im Job, obwohl sie Rauschen ist. Die
Permutationswichtigkeit setzt Einkommen (0,147) und Schuldenquote (0,089) weit nach vorn und Jahre im Job (−0,014) sowie
Antragsnummer (0,006) auf null, innerhalb ihrer Streuung über die Mischungen.

Der Zwilling tut nicht, was im Lehrbuch steht. Man könnte erwarten, dass der Koeffizient der Jahre im Job schrumpft; hier
wächst er von 0,066 auf 0,079, und das Alter, das für sich keinen Effekt hat, bekommt −0,0096 pro Jahr. Der Effekt wird
nicht halbiert, sondern entlang einer Richtung verschoben, die die Daten nicht festlegen können: Die Lossfläche über den
beiden Koeffizienten ist ein langes, schmales Tal, und die Anpassung liegt irgendwo darin. Die Genauigkeit auf den
Testdaten geht von 75,8 % auf 77,5 % (zwei von 120 Zeilen), der Log-Loss von 0,5345 auf 0,5382, also Rauschen. Ein Modell,
dessen Koeffizient sich um ein Fünftel ändert, weil eine Spalte dazukommt, die nichts hinzufügt, sagt dir nicht den Effekt
der Jahre im Job.

<TryThis>

- Wähle, bevor du einen Schalter anfasst, das Merkmal, das du für das wichtigste hältst. Stell dann **Einkommen in** auf €. Sieht deine Wahl noch richtig aus, und was sagt das Scoreboard?
- Wechsle zu **pro Standardabweichung**. Welches Merkmal führt, welches kommt zuletzt? Die Antragsnummer ist Rauschen: Was sagt dir ihr Balken?
- Vergleiche Genauigkeit und Log-Loss auf den Testdaten vor und nach der Einheitenänderung. Was hat der Schalter am Modell geändert?
- Füge den korrelierten Zwilling mit rohen Koeffizienten hinzu. Was passiert mit dem Koeffizienten der Jahre im Job und mit dem des Alters, und was macht die Genauigkeit? Sieh dir dann das Tal an: Warum können die Daten sich nicht zwischen den Punkten entlang davon entscheiden?
- Such im Modus **Algorithmus** die Antragsnummer in der Tabelle. Welchen Rang hat sie nach rohem Koeffizienten, pro Standardabweichung und nach Permutationswichtigkeit? Welche Rangfolge würdest du einem Kreditsachbearbeiter geben?
- Die Permutationswichtigkeit der Jahre im Job ist leicht negativ. Was sagt das darüber, wie sehr das Modell dieses Merkmal auf neuen Zeilen braucht, und warum kann der Koeffizient trotzdem groß sein?

</TryThis>

---

## Die Formeln

Eine logistische Regression ist linear in den Log-Odds. Die Rückzahlungswahrscheinlichkeit ist deren Sigmoid:

<Formula tex={String.raw`\log\frac{p}{1-p} = b + \sum_j w_j\,x_j, \qquad w_j^{\text{std}} = w_j \cdot \operatorname{sd}(x_j)`} />

Der Koeffizient w<sub>j</sub> ist die Änderung der Log-Odds pro Einheit von x<sub>j</sub>, und e<sup>w<sub>j</sub></sup> ist der Faktor auf die Odds. Misst man x<sub>j</sub> in
Einheiten, die tausendmal kleiner sind, wird sd(x<sub>j</sub>) tausendmal größer und w<sub>j</sub> tausendmal kleiner, das Produkt
w<sub>j</sub><sup>std</sup> bleibt also gleich. Deshalb ist der standardisierte Koeffizient zwischen Merkmalen vergleichbar und der rohe nicht.

Das Standardisieren löst die Einheiten, nicht das zweite Problem. Bei stark korrelierten Spalten ist der Loss entlang
einer Richtung fast flach, in der ein Koeffizient steigt, während der andere fällt, und die angepassten Werte dort
entscheiden kleine Zufälle der Stichprobe. Dann kann man weder den rohen noch den standardisierten Koeffizienten allein
lesen. Für die Wichtigkeit nimm ein Maß, das das Modell fragt, was es auf neuen Daten verliert, etwa die
Permutationswichtigkeit, oder eines, das eine einzelne Vorhersage fair auf die Merkmale verteilt, etwa Shapley-Werte.

**Fazit:** Ein Koeffizient ist „Änderung der Log-Odds pro Einheit, alles andere gleich“. Einheiten machen rohe Koeffizienten
unvergleichbar, Standardisieren macht sie vergleichbar, und korrelierte Merkmale nehmen „alles andere gleich“ die
Bedeutung: Die Anpassung kann den Effekt fast kostenlos zwischen ihnen verschieben. Lies eine Koeffizientenliste nicht als
Rangfolge von Gründen. Standardisiere sie mindestens, und frag ein Permutations- oder Shapley-Maß, was das Modell nutzt.

<script>
	import Simulation from './Simulation.svelte';
	import TryThis from '#lib/ui/TryThis.svelte';
	import Formula from '#lib/ui/Formula.svelte';
</script>

In einem See leben Fische von drei Arten, aber niemand hat die Art notiert: Du kennst nur Länge und Gewicht jedes
Fischs. K-Means würde jeden Fisch genau einem Zentrum zuordnen und jede Gruppe als runden Klecks behandeln. Ein
**Gaußsches Mischmodell** ist vorsichtiger. Es sagt: Jeder Fisch stammt aus einer von k glockenförmigen Wolken, und jede
Wolke hat ihr eigenes Zentrum, ihre eigene Streuung, ihre eigene Neigung (längere Fische sind schwerer) und ihren
eigenen Anteil am Fang. Dafür bekommt jeder Fisch statt eines einzelnen Labels eine _Wahrscheinlichkeit_ für jede
Wolke. Das nennt man **weiche Zuordnung**.

Im Modus **Du** liegen drei Ellipsen an schlechten Stellen. Jede Ellipse ist eine Wolke: Die durchgezogene Linie
markiert eine Standardabweichung, die gestrichelte zwei. Zieh den Mittelpunkt, um eine Wolke zu verschieben, den Griff am
Ende der langen Achse, um sie zu strecken und zu drehen, und den Griff am Ende der kurzen Achse, um ihre Breite
festzulegen. Die Fische haben die Farbe der Wolke, die am meisten für sie verantwortlich ist; Fische, die sich zwei
Wolken teilen, wirken blass. Der Wert ist die **mittlere Log-Likelihood** pro Fisch: wie wahrscheinlich der Fang unter
deinen Wolken ist, also ist höher besser. Das zweite Beispiel, **Wie viele Arten?**, überlässt die Anpassung EM und
fragt dich nach der Zahl der Wolken und ihrer Form.

<Simulation />

Wechsle dann zu **Algorithmus**. Er startet von _deinen_ Ellipsen und führt **EM** (Expectation-Maximization) aus. Jede
Runde hat zwei Schritte. Im E-Schritt bekommt jeder Fisch unter den aktuellen Ellipsen eine Wahrscheinlichkeit für jede
Wolke. Im M-Schritt wird jede Wolke aus den Fischen neu angepasst, für die sie verantwortlich ist, wobei jeder Fisch
so viel zählt wie seine Wahrscheinlichkeit. Der Wert sinkt nie, und die Ellipsen wandern zu den Arten.

---

## Wie viele Wolken, und welche Form?

Im Beispiel **Wie viele Arten?** hat eine Zählung 125 Fische in einem Fluss vermessen. Niemand sagt dir, wie viele Arten
es sind. EM passt an, was du verlangst, also hast du zwei Entscheidungen: die Zahl der Wolken k und ihren
**Kovarianztyp**, also die Form, die eine Wolke annehmen darf:

- **spherical**: ein Kreis, eine Streuung pro Wolke;
- **diag**: eine Ellipse entlang der Achsen, mit eigener Streuung in Länge und Gewicht, aber ohne Neigung;
- **tied**: eine geneigte Ellipse, die sich alle Wolken teilen;
- **full**: Jede Wolke bekommt ihre eigene Größe, Breite und Neigung.

Mehr Wolken und freiere Formen passen immer besser, die Log-Likelihood allein würde also immer mehr verlangen. Das
**BIC** (bayessches Informationskriterium) erhebt einen Aufschlag für jeden Parameter: das Doppelte der negativen
Log-Likelihood (die Fehlanpassung) plus die Zahl der Parameter mal ln n. Kleiner ist besser. Vier volle Wolken haben
23 Parameter: 8 für die Mittelpunkte, 3 für die Anteile (der vierte ergibt sich) und 12 für die Kovarianzen. Ihr BIC ist
1247,0 + 23 · ln 125 = 1247,0 + 111,1 = 1358,0, das kleinste aller 24 Möglichkeiten, und die vier Wolken sind genau
die vier Arten.

- Eine fünfte volle Wolke senkt die Fehlanpassung nur um 11,6, kostet aber 28,9 mehr, also steigt ihr BIC auf 1375,4.
  Drei Wolken müssen zwei Arten zusammenlegen, und die Fehlanpassung springt um 46,9, während der Aufschlag nur um 29
  sinkt (1376,0).
- Drei der Arten sind schlank: Das Gewicht steigt steil mit der Länge, ihre Wolken sind also geneigt. **spherical**
  und **diag** können sich nicht neigen und ahmen jede geneigte Wolke mit einer Reihe runder nach. Ihr BIC fällt bei
  k = 6 immer noch (1467,5 und 1487,3). Sechs Kreise haben genau so viele Parameter wie vier volle Wolken, 23, aber eine
  Fehlanpassung von 1356,4 statt 1247,0.
- **tied** gibt jeder Wolke dieselbe Ellipse. Die kann nicht zugleich die runde, hochrückige vierte Art und die
  schlanken sein, und auch sie verlangt immer mehr Wolken (etwa 1400 bei k = 6).

**Algorithmus** passt alle 24 Möglichkeiten an, eine Form nach der anderen, und wählt das kleinste BIC. Das BIC weiß
nichts von Arten. Es fragt nur, welche Mischung die Daten pro Parameter am besten erklärt, und hier sind das eben die
Arten.

<TryThis>

- Neige im Modus **Du** jede Ellipse entlang ihrer Wolke. Wie viel bringt allein die Neigung, bevor du eine Größe änderst?
- Schaffst du es, den Wert des Algorithmus zu schlagen? Vergleiche dein Bestes mit dem angepassten Modell. Wie nah kommst du nach Augenmaß?
- Leg zwei Ellipsen auf eine Art und eine auf den Rest, und starte dann den **Algorithmus**. Schiebt EM die überzählige Ellipse zu der Art, die du ausgelassen hast?
- Finde mit dem Fisch-Regler (oder mit der Maus über einem Fisch) einen, der fast 50/50 ist. Wo liegt er im Verhältnis zu den beiden Ellipsen?
- Vergleiche mit K-Means: Es zieht eine scharfe Grenze zwischen zwei Gruppen. Welche Fische ordnet eine harte Grenze selbstsicher falsch zu, und welche markiert das Mischmodell als unsicher?
- Beginne in **Wie viele Arten?** mit **spherical** und erhöhe k. Wo landen die Kreise auf einer geneigten Art, und wann hört das BIC auf zu fallen?
- Finde das kleinste BIC von Hand, bevor du **Algorithmus** startest. Wie viele Versuche hast du gebraucht?
- Vergleiche **spherical** mit k = 6 und **full** mit k = 4: Beide haben 23 Parameter. Welcher Teil des BIC macht den Unterschied?

</TryThis>

---

## Mischdichte und EM

Das Modell gibt jedem Fisch **x** eine Dichte, die eine gewichtete Summe von K Gauß-Glocken ist, mit Gewichten π<sub>k</sub>,
die nicht negativ sind und sich zu 1 summieren:

<Formula tex={String.raw`p(x) = \sum_{k=1}^{K} \pi_k \, \mathcal{N}(x \mid \mu_k, \Sigma_k)`} />

Der E-Schritt berechnet die Verantwortung der Wolke k für Fisch i, also die Wahrscheinlichkeit, dass der Fisch aus
dieser Wolke stammt:

<Formula tex={String.raw`\gamma_{ik} = \frac{\pi_k \, \mathcal{N}(x_i \mid \mu_k, \Sigma_k)}{\sum_{j} \pi_j \, \mathcal{N}(x_i \mid \mu_j, \Sigma_j)}`} />

Der M-Schritt passt jede Wolke mit N<sub>k</sub> = Σ<sub>i</sub> γ<sub>ik</sub> als weicher Anzahl neu an:

<Formula tex={String.raw`\pi_k = \frac{N_k}{n}, \qquad \mu_k = \frac{1}{N_k}\sum_i \gamma_{ik}\, x_i, \qquad \Sigma_k = \frac{1}{N_k}\sum_i \gamma_{ik}\,(x_i-\mu_k)(x_i-\mu_k)^{\top}`} />

Der Wert, den du die ganze Zeit verbessert hast, ist die mittlere Log-Likelihood, die EM nie verkleinert:

<Formula tex={String.raw`\frac{1}{n}\sum_{i=1}^{n} \log p(x_i)`} />

EM findet ein _lokales_ Optimum, also kommt es auf den Start an, und auch auf die Zahl der Wolken k. Um k und die Form
zu wählen, addiert das BIC zur Fehlanpassung einen Aufschlag für die p freien Parameter der Mischung, mit n der Zahl der
Punkte:

<Formula tex={String.raw`\text{BIC} = -2 \sum_{i=1}^{n} \log p(x_i) + p \cdot \ln n`} />

Mit d Merkmalen und k Wolken hat eine volle Mischung k·d Mittelpunktswerte, k − 1 Anteile und k·d(d+1)/2
Kovarianzwerte; spherical braucht stattdessen einen Wert pro Wolke, diag d pro Wolke und tied insgesamt d(d+1)/2.

**Fazit:** Ein Gaußsches Mischmodell ist K-Means mit Form und Anteilen und mit Wahrscheinlichkeiten statt Labels. Du
beschreibst die Wolken von Hand, und EM verbessert sie, indem es abwechselnd schätzt, wer wohin gehört, und jede Wolke
an ihre Mitglieder anpasst. Die Zahl der Wolken und ihre Form wählst du, und das BIC wägt ab, wie viel besser jeder
zusätzliche Parameter passen muss.

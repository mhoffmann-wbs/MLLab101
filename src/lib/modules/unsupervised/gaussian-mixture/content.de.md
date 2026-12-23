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
deinen Wolken ist, also ist höher besser.

<Simulation />

Wechsle dann zu **Algorithmus**. Er startet von _deinen_ Ellipsen und führt **EM** (Expectation-Maximization) aus. Jede
Runde hat zwei Schritte. Im E-Schritt bekommt jeder Fisch unter den aktuellen Ellipsen eine Wahrscheinlichkeit für jede
Wolke. Im M-Schritt wird jede Wolke aus den Fischen neu angepasst, für die sie verantwortlich ist, wobei jeder Fisch
so viel zählt wie seine Wahrscheinlichkeit. Der Wert sinkt nie, und die Ellipsen wandern zu den Arten.

<TryThis>

- Neige im Modus **Du** jede Ellipse entlang ihrer Wolke. Wie viel bringt allein die Neigung, bevor du eine Größe änderst?
- Schaffst du es, den Wert des Algorithmus zu schlagen? Vergleiche dein Bestes mit dem angepassten Modell. Wie nah kommst du nach Augenmaß?
- Leg zwei Ellipsen auf eine Art und eine auf den Rest, und starte dann den **Algorithmus**. Schiebt EM die überzählige Ellipse zu der Art, die du ausgelassen hast?
- Finde mit dem Fisch-Regler (oder mit der Maus über einem Fisch) einen, der fast 50/50 ist. Wo liegt er im Verhältnis zu den beiden Ellipsen?
- Vergleiche mit K-Means: Es zieht eine scharfe Grenze zwischen zwei Gruppen. Welche Fische ordnet eine harte Grenze selbstsicher falsch zu, und welche markiert das Mischmodell als unsicher?

</TryThis>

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

EM findet ein _lokales_ Optimum, also kommt es auf den Start an, und auch auf die Zahl der Wolken k. In diesem Modul ist
k = 3 fest. Mit Kriterien wie dem BIC lassen sich verschiedene k vergleichen; schon hier siehst du, dass mehr Wolken
immer besser passen, aber nicht immer sinnvoll.

**Fazit:** Ein Gaußsches Mischmodell ist K-Means mit Form und Anteilen und mit Wahrscheinlichkeiten statt Labels. Du
beschreibst die Wolken von Hand, und EM verbessert sie, indem es abwechselnd schätzt, wer wohin gehört, und jede Wolke
an ihre Mitglieder anpasst.

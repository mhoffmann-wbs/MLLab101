<script>
	import Simulation from './Simulation.svelte';
	import TryThis from '#lib/ui/TryThis.svelte';
	import Formula from '#lib/ui/Formula.svelte';
</script>

Eine Bank sagt einen Kredit zu, wenn die vom Modell berechnete Rückzahlwahrscheinlichkeit einen **Schwellenwert**
erreicht. Die Antragsteller gehören zu zwei Gruppen, A und B. Das Modell sieht die Gruppe nie, nur Einkommen,
Schuldenquote, Jahre im Job, Alter, Bezirk und die Antragsnummer. Ist die Entscheidung fair? Das hängt davon ab, was du
vergleichst. Drei gängige Definitionen stellen die beiden Gruppen nebeneinander, jede an einer anderen Stelle der
Konfusionsmatrix:

- **Demographic Parity**: Von jeder Gruppe wird derselbe Anteil angenommen (gleiche Zusagequoten).
- **Equal Opportunity**: Von den Antragstellern, die zurückzahlen würden, wird derselbe Anteil angenommen (gleiche Richtig-positiv-Raten).
- **Predictive Parity**: Von den angenommenen Antragstellern zahlt derselbe Anteil zurück (gleiche Präzision).

Die Basisraten unterscheiden sich. In den 120 Test-Anträgen zahlen 76 % der Gruppe A zurück, aber nur 52 % der Gruppe B,
weil Gruppe B im Schnitt weniger verdient. Bei verschiedenen Basisraten können diese Definitionen nicht alle zugleich
gelten. Selbst ein perfektes Modell würde jede Gruppe mit ihrer eigenen Basisrate bewilligen, und gleiche Präzision und
gleiche Fehlerraten passen nur bei einem perfekten Modell zusammen. Die Simulation zeigt dir, warum.

Im Modus **Du** stellst du einen Schwellenwert für alle ein oder einen pro Gruppe. Für jede der drei Definitionen zeigt
die Tabelle die Lücke zwischen den Gruppen (B minus A) auf einer kleinen Skala und einen Haken, wenn sie innerhalb von
5 Prozentpunkten (PP) liegt. In den Streifen darüber ist jeder Punkt ein Test-Antrag bei seiner vorhergesagten
Wahrscheinlichkeit, zurückgezahlte über der Linie, ausgefallene darunter. Wenn du einen Schwellenwert verschiebst,
wechseln Punkte die Seite der Entscheidung, und was die eine Lücke schließt, öffnet meist eine andere.

<Simulation />

Wechsle zu **Algorithmus**. Er sucht nacheinander für jede Definition unter allen Schwellenwert-Paaren das genaueste, dessen
Lücke für diese Definition innerhalb von 5 PP liegt. Die Tabelle zeigt die Ergebnisse neben deinen
Schwellenwerten, du siehst also, was jedes mit den beiden anderen Lücken und mit der Genauigkeit macht. Eine vierte Zeile sucht das Paar mit der kleinsten Größtlücke über alle drei Kriterien, unter den Paaren mit mindestens 70 % Genauigkeit. Es ist ein einzelner Schwellenwert von 0,43 für beide Gruppen: Die Größtlücke beträgt immer noch 13,3 PP, bei 72,5 % Genauigkeit. Das Scoreboard vergleicht die größte deiner drei Lücken damit. Eine Lücke nach Vorschrift zu schließen (bei den anderen Ergebnissen hat die Größtlücke 19,4 PP oder mehr) heißt nicht, alle drei klein zu halten, und bei vernünftiger Genauigkeit kommt keine unter etwa 13 PP.

<TryThis>

- Bei einem Schwellenwert von 0,50 liegt die TPR-Lücke schon innerhalb von 5 PP (3,3 PP), Zusagequote und Präzision liegen aber etwa 15 PP auseinander. Welche Definition würdest du hier fair nennen?
- Wechsle zu einem Schwellenwert pro Gruppe und schließe die Lücke der Zusagequote von Hand. Der Algorithmus findet 0,58 für Gruppe A und 0,45 für Gruppe B (Lücke 4,2 PP). Was passiert mit der Präzisionslücke, die auf 19,4 PP wächst, und warum macht eine niedrigere Hürde für B dessen Präzision schlechter?
- Versuche, alle drei Skalen gleichzeitig grün zu bekommen. Kein Paar schafft das. Mit mindestens 70 % Genauigkeit liegt die kleinste Größtlücke bei 13,3 PP (die vierte Zeile); ohne Genauigkeitsgrenze braucht man für 10,5 PP die Schwellenwerte 0,95 und 0,94, eine Genauigkeit von 40,8 % und kaum jemand wird angenommen. Warum, bei Basisraten von 76 % und 52 %?
- Wähle im Algorithmus-Modus die Zeile Equal Opportunity. Die Schwellenwerte sind 0,36 und 0,44, die TPR-Lücke beträgt 4,4 PP. Wie groß sind jetzt die Lücke der Zusagequote (20,8 PP) und die Präzisionslücke (12,7 PP)?
- Wähle die Zeile Präzision. Die Schwellenwerte 0,20 und 0,67 machen die Präzisionslücke 4,3 PP groß, Gruppe A wird aber zu 96 % angenommen und Gruppe B zu 48 %. Warum erzwingt gleiche Präzision so verschiedene Zusagequoten?
- Wechsle im Abschnitt zum Proxy zum Modell ohne Bezirk. Um wie viele Punkte schrumpft die Zusagelücke, und warum nicht auf null?

</TryThis>

---

## Die Gruppe steckt nicht in den Daten, aber in den Merkmalen

Die sensible Spalte wegzulassen heißt „Fairness durch Unwissenheit" (fairness through unawareness). Andere Spalten
können stellvertretend für die Gruppe stehen: ein **Proxy**. Hier wohnen die Gruppen in verschiedenen Bezirken: In
Bezirk 1 gehören 11 % der Anträge zu Gruppe B, in Bezirk 4 sind es 81 %. Passt du das Modell ohne Bezirk neu an,
schrumpft die Zusagelücke bei einem Schwellenwert von 0,5 von 15,3 PP auf 8,3 PP. Das hilft, schließt die Lücke aber
nicht. Gruppe B verdient außerdem weniger (im Schnitt 35 T€ gegenüber 42 T€), und das Einkommen treibt die Rückzahlung
tatsächlich, das Modell nutzt es also weiter. (Die Genauigkeit auf den Test-Anträgen steigt von 72,5 % auf 75,8 %,
bei 120 Test-Zeilen ist ein Antrag aber 0,8 PP, das liegt im Rauschen.) Ein Merkmal zu entfernen ändert, wie das Modell
zu seinen Entscheidungen kommt, macht das Ergebnis aber nicht von selbst gleich.

---

## Welche Definition ist die richtige?

Keine ergibt sich aus den Daten. Welche Lücke du schließt, ist eine Entscheidung darüber, was eine falsche Entscheidung
wen kostet: einen zu Unrecht abgelehnten Antragsteller, der zurückgezahlt hätte, oder einen Kredit, der zugesagt wird und
ausfällt. Equal Opportunity schützt den ersten, Predictive Parity den zweiten, Demographic Parity betrachtet nur das
Ergebnis. Kleinberg et al. und Chouldechova haben gezeigt, dass bei verschiedenen Basisraten nur ein perfektes Modell gleiche
Fehlerraten und gleiche Präzision zugleich erfüllen kann. Die Wahl zwischen ihnen lässt sich nicht berechnen.

<Formula tex={String.raw`P(\hat{Y}=1 \mid A) = P(\hat{Y}=1 \mid B)`} />

<Formula tex={String.raw`P(\hat{Y}=1 \mid Y=1, A) = P(\hat{Y}=1 \mid Y=1, B)`} />

<Formula tex={String.raw`P(Y=1 \mid \hat{Y}=1, A) = P(Y=1 \mid \hat{Y}=1, B)`} />

Die erste Zeile ist Demographic Parity, die zweite Equal Opportunity (gleiche Richtig-positiv-Raten), die dritte
Predictive Parity (gleiche Präzision). Ein Schwellenwert pro Gruppe ist ein Nachbearbeitungsschritt: Er ändert die
Entscheidungen, nicht das Modell.

**Fazit:** Fairness-Metriken vergleichen die Konfusionsmatrizen der Gruppen, und jede Definition schaut auf eine andere
Rate. Bei verschiedenen Basisraten ziehen sie in entgegengesetzte Richtungen, wer eine Lücke schließt, öffnet eine
andere. Die sensible Spalte wegzulassen hilft nur teilweise, wenn Proxys wie Bezirk und Einkommen sie tragen. Welche Lücke geschlossen
wird, entscheiden Menschen, und zwar mit Blick darauf, was jede Art von Fehler kostet.

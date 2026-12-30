<script>
	import Simulation from './Simulation.svelte';
	import TryThis from '#lib/ui/TryThis.svelte';
	import Formula from '#lib/ui/Formula.svelte';
</script>

Wie bestimmst du einen Vogel, den du noch nie gesehen hast? Du vergleichst ihn mit Vögeln, die du kennst: mit denen, die
ihm am ähnlichsten sehen. **K-nächste Nachbarn** (k-NN) macht genau das. Es gibt keinen Trainingsschritt und keine Formel
anzupassen. Die vermessenen Vögel _sind_ das Modell. Um einen neuen Vogel einzuordnen, suchst du die **k** vermessenen
Vögel, die ihm am nächsten liegen, und lässt sie **abstimmen**. Die Art mit den meisten Stimmen gewinnt.

Jeder Vogel hat hier eine Flügellänge und eine Schnabellänge, ist also ein Punkt auf einer Karte, und „nah“ heißt kurzer
geradliniger Abstand auf dieser Karte. Beide Merkmale haben hier ähnliche Größenordnungen. Das ist wichtig, denn ein
Merkmal mit großen Zahlen würde den Abstand dominieren. Das zweite Beispiel, **Flügel & Gewicht**, zeigt, was dann
schiefgeht.

Im Modus **Du** bist du der Algorithmus. Ein neuer Vogel (der Kreis mit dem Fragezeichen) erscheint. Sieh dir die Vögel in
seiner Umgebung an, entscheide dich für eine Art und drück ihren Knopf. Erst dann werden seine **k** nächsten Nachbarn
sichtbar: Linien führen zu den Nachbarn, und der gestrichelte Kreis reicht genau bis zum k-ten. Zieh den neuen Vogel
danach umher und sieh zu, wie sich Nachbarn und Abstimmung ändern. Neun neue Vögel stehen auf der Liste, und die
Anzeigetafel vergleicht deine Trefferquote mit der des Algorithmus.

<Simulation />

Wechsle zu **Algorithmus**. Jetzt wird die Abstimmung an _jeder_ Stelle der Karte abgefragt, und jedes Gebiet bekommt die
Farbe der siegreichen Art. Bei **k = 1** folgt die Grenze jedem einzelnen Vogel, und ein Ausreißer schneidet sich seine
eigene Insel heraus. Das ist _Überanpassung_: Das Modell lernt auswendig. Ein größeres k mittelt über mehr Vögel, und
die Grenze wird glatter. Das Diagramm zeigt, wie gut jedes k abschneidet, wenn jeder Vogel anhand aller _anderen_
eingeordnet wird (Leave-one-out, ein Vogel stimmt also nie für sich selbst). **k durchlaufen** geht alle Werte durch.

<TryThis>

- Stell im Modus **Du** k = 1 ein und spiel alle neun Vögel. Spiel dann nochmal mit k = 7. Bei welchem k hat der Algorithmus mehr Treffer, und wie ist es bei dir?
- Finde einen Vogel, dessen Art du sicher kennst, den k = 1 aber falsch einordnet. Wie sieht der eine nächste Vogel aus?
- Stell k auf eine gerade Zahl und such nach einem Gleichstand bei der Abstimmung. Für welche Art entscheidet sich der Algorithmus?
- Lass in **Algorithmus** k durchlaufen. Bei welchen Werten sind die Grenzen am glattesten, und wo flacht die Kurve ab?
- Stell k = 25 ein. Welche kleine Gruppe von Vögeln wird von ihren größeren Nachbarn verschluckt?
- Wechsle zu **Flügel & Gewicht** und spiel die neun Vögel mit **rohen** Merkmalen. Schlägst du den Algorithmus? Sieh dir die Form der gestrichelten Nachbarschaft an.
- Zieh den neuen Vogel, weiter mit rohen Merkmalen, zur Seite (nur die Flügellänge ändert sich). Wie lange bleiben die Nachbarn gleich? Zieh ihn dann nach oben und unten.
- Vergleiche in **Algorithmus** roh und standardisiert. In welche Richtung verlaufen die Grenzen in der rohen Variante, und warum?

</TryThis>

---

## Wenn die Einheiten entscheiden

In **Flügel & Gewicht** werden die Vögel durch die Flügellänge in Zentimetern und das Körpergewicht in Gramm beschrieben.
Die Flügellänge trennt Finken von Drosseln, das Gewicht trennt Stare von den beiden anderen. Du siehst beides auf einen
Blick, weil das Diagramm jede Achse auf dieselbe Breite streckt. Die Abstandsformel tut das nicht: 1 g Unterschied zählt
genau so viel wie 1 cm. Das Gewicht streut über etwa 150 g, die Flügellänge über etwa 9 cm, also ist der Abstand fast
nur der Gewichtsunterschied. Die Nachbarschaft wird zu einem flachen Band, und eine leichte Drossel findet ihre Nachbarn
unter den gleich schweren Finken. Mit **rohen** Merkmalen verlaufen die Grenzen fast waagerecht, und die
Leave-one-out-Trefferquote fällt bei k = 5 auf etwa 65 %.

**Standardisierte** Merkmale beheben das. Von jedem Merkmal wird sein Mittelwert abgezogen, und es wird durch seine
Standardabweichung s geteilt, sodass beide in Standardabweichungen gemessen werden:

<Formula tex={String.raw`d(\mathbf{x}, \mathbf{x}') = \sqrt{\left(\frac{w - w'}{s_w}\right)^2 + \left(\frac{g - g'}{s_g}\right)^2}`} />

Jetzt zählt 1 cm Flügel etwa so viel wie 14 g Gewicht, die Nachbarschaft ist im Diagramm wieder ungefähr rund, und die
Trefferquote steigt auf etwa 96 %. In scikit-learn ist das `make_pipeline(StandardScaler(), KNeighborsClassifier())`.
Die Pipeline passt den Scaler nur an die Trainingszeilen an, beim Leave-one-out sieht er den herausgelassenen Vogel also
nie.

---

## Abstand und Abstimmung

Der Abstand zwischen zwei Vögeln mit Flügellänge w und Schnabellänge b ist der euklidische (geradlinige) Abstand:

<Formula tex={String.raw`d(\mathbf{x}, \mathbf{x}') = \sqrt{(w - w')^2 + (b - b')^2}`} />

N<sub>k</sub>(x) seien die k Trainingsvögel mit dem kleinsten Abstand zum neuen Vogel x. Jeder von ihnen stimmt für seine
eigene Klasse, und die Vorhersage ist die Klasse mit den meisten Stimmen:

<Formula tex={String.raw`\hat{y}(\mathbf{x}) = \arg\max_{c} \sum_{i \in N_k(\mathbf{x})} \mathbf{1}\,[\,y_i = c\,]`} />

Der Stimmenanteil, also Anzahl geteilt durch k, ist auch eine grobe Klassenwahrscheinlichkeit und bestimmt die Farbstärke
der Gebiete. k wird nicht aus den Daten gelernt. Du wählst es und bewertest die Wahl an Vögeln, die nicht mit abgestimmt
haben, und genau das leistet Leave-one-out.

**Fazit:** k-NN ordnet ein, indem es auf die nächsten bekannten Beispiele schaut. Ein kleines k folgt den Daten eng und
lässt sich von Rauschen täuschen. Ein großes k ist ruhiger, verwischt aber echte Strukturen. Weil alles auf Abständen
beruht, müssen die Merkmale vergleichbare Größenordnungen haben.

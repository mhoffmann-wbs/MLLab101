<script>
	import Simulation from './Simulation.svelte';
	import TryThis from '#lib/ui/TryThis.svelte';
	import Formula from '#lib/ui/Formula.svelte';
</script>

Eine Bank verleiht Geld nicht, weil dein Einkommen hoch ist oder weil deine Kosten niedrig sind. Sie verleiht es,
wenn am Monatsende genug übrig bleibt: **Einkommen − Kosten**. Die Daten enthalten Einkommen und Kosten als zwei
getrennte Spalten, und das Modell sieht nur, was in den Spalten steht. Liegt die Antwort _zwischen_ zwei Spalten,
kannst du sie dem Modell als neue Spalte geben. Das ist Feature Construction: Fachwissen, übersetzt in Arithmetik.

Ob das hilft, hängt genauso vom Modell ab wie von der Spalte. Im Modus **Du** baust du Spalten aus zwei rohen Spalten,
mit +, −, · oder /. Das Modell passt sich sofort neu an die 80 Trainingszeilen an und wird auf den 40 Testzeilen
bewertet. Das große Diagramm zeigt die beiden wichtigsten rohen Spalten, sein Hintergrund ist die Vorhersage des
Modells an jeder Stelle. Ein Split auf Einkommen − Kosten ist in der Spalte Einkommen − Kosten eine senkrechte Linie,
hier in der Ebene der rohen Spalten erscheint er aber als **Diagonale**. Das Diagramm darunter trägt die Zielgröße
gegen deine neueste Spalte auf.

<Simulation />

Vier Beispiele zeigen vier Situationen:

- **Kredite**: Die Regel ist eine Differenz. Der Baum muss die Diagonale aus waagerechten und senkrechten Stufen
  zusammensetzen; mit Einkommen − Kosten reicht ein Split. Die logistische Regression zieht ohnehin eine gerade
  Grenze in jedem Winkel, ihr bringt die Differenz nichts Neues.
- **Kurier**: Die Minuten sind Strecke / Tempo, plus ein paar Minuten pro Stopp. In den rohen Spalten ist das eine
  Kurve, und keine gewichtete Summe aus Strecke und Tempo kommt nahe heran. Mit dem Verhältnis fällt das lineare
  Modell auf das Niveau des Rauschens.
- **Teppiche**: Der Preis folgt der Fläche, Länge · Breite. Die Höhenlinien des Preises sind Hyperbeln, und ein
  lineares Modell auf den rohen Spalten kann nur parallele Geraden zeichnen.
- **Hotel**: Die Rechnung zählt Nächte, Abreise − Anreise. Zwei Daten, jedes für sich bedeutungslos und stark
  korreliert: Der Baum auf den rohen Spalten ist verloren, das lineare Modell bekommt die Differenz wieder geschenkt.

Im Modus **Algorithmus** macht der Computer, was du gemacht hast, nur vollständig: Für jedes Spaltenpaar bildet er
Summe, Differenz, Produkt und beide Verhältnisse, fügt jede davon einzeln zu den rohen Spalten hinzu und bewertet sie
mit 5-facher Kreuzvalidierung auf den Trainingszeilen. Die Testzeilen spielen bei der Wahl keine Rolle. Die Balken
zeigen den CV-Score jedes Kandidaten, die Ringe den Test-Score, den er erreicht hätte. Achte auf Kandidaten aus einer
Rauschspalte (Alter, Florhöhe): Bei 15 Versuchen sehen manche davon allein durch Zufall etwas besser aus als die
rohen Spalten.

<TryThis>

- **Kredite**, Entscheidungsbaum mit Tiefe 2: Baue Einkommen − Fixkosten. Wie ändern sich die Regionen, und wie viele Blätter braucht der Baum jetzt? Erhöhe dann die Tiefe nur mit den rohen Spalten. Wie tief muss der Baum werden, um heranzukommen?
- Stelle die Kredite auf **logistische Regression** um und baue wieder Einkommen − Fixkosten. Warum bewegt sich die Test-Accuracy nicht? Probiere auch Fixkosten / Einkommen.
- **Kurier**, lineare Regression: Probiere Strecke − Tempo, Strecke · Tempo und Strecke / Tempo. Welche Spalte bringt den RMSE auf etwa das Rauschen von 1,5 Minuten? Schalte die wahre Regel ein und vergleiche die Höhenlinien.
- **Teppiche**: Baue Länge · Breite und lass dann die rohen Spalten weg. Braucht das Modell sie noch?
- **Hotel**, Entscheidungsbaum: Vergleiche die rohen Spalten mit Abreise − Anreise bei Tiefe 1, 2 und 4. Wechsle dann zur linearen Regression. Was macht die Gleichung mit den beiden Daten?
- Suche im Modus **Algorithmus** einen Kandidaten mit einer Rauschspalte, dessen Balken die rohen Spalten schlägt. Stimmt sein Ring (Test-Score) damit überein?

</TryThis>

---

## Die Formeln

Ein Baum teilt immer nur eine Spalte, deshalb liegen seine Grenzen achsenparallel. Ein Split auf der gebauten Spalte
ist in den rohen Spalten eine schräge Linie:

<Formula tex={String.raw`\text{Einkommen} - \text{Kosten} \le c \quad\Longleftrightarrow\quad \text{Kosten} \ge \text{Einkommen} - c`} />

Für ein lineares Modell bringen Summen und Differenzen nichts, denn die Gewichte können sie aufnehmen:

<Formula tex={String.raw`w_1\,A + w_2\,B + w_3\,(A - B) = (w_1 + w_3)\,A + (w_2 - w_3)\,B`} />

Produkte und Verhältnisse sind anders. Sie lassen sich nicht als gewichtete Summe von A und B schreiben, also braucht
ein lineares Modell sie als Spalten:

<Formula tex={String.raw`\text{Minuten} \approx b + \beta_1\,\frac{\text{Strecke}}{\text{Tempo}} + \beta_2\,\text{Stopps}`} />

Ein Verhältnis ist nur sicher, wenn der Nenner nicht null werden kann. Baue es also aus Spalten, die immer positiv
sind.

**Fazit:** Eine gute neue Spalte legt die Antwort dorthin, wo das Modell sie erreicht. Ein Baum braucht Kombinationen
von Spalten ausgeschrieben, ein lineares Modell nur die nichtlinearen (Produkte, Verhältnisse). Fachwissen sagt dir,
welche Kombinationen Sinn ergeben; eine Suche über alle findet auch zufällige, also beurteile sie auf Daten, die bei
der Wahl keine Rolle gespielt haben.

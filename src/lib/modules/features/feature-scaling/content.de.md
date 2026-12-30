<script>
	import Simulation from './Simulation.svelte';
	import ScalerGallery from './ScalerGallery.svelte';
	import ScalingKMeans from './ScalingKMeans.svelte';
	import TryThis from '#lib/ui/TryThis.svelte';
	import Formula from '#lib/ui/Formula.svelte';
</script>

Welche Wohnungen liegen „nah“ an der Wohnung, deren Miete du schätzen willst? Eine, die 5 m² größer ist, aber 6 km
weiter draußen liegt, oder eine, die 30 m² größer ist, aber genauso weit draußen? Manche Modelle müssen das mit einer
einzigen Zahl beantworten, und die Antwort hängt von den **Einheiten** ab, in denen du zufällig misst.

Das Modell hier ist die **5-Nächste-Nachbarn-Regression**: Die vorhergesagte Miete einer Wohnung ist die mittlere Miete
der fünf Wohnungen, die ihr am nächsten liegen. „Am nächsten“ heißt geradliniger Abstand über Fläche in m² und
Entfernung in km. Die Fläche erstreckt sich über etwa 100 Einheiten, die Entfernung nur über etwa 15, obwohl beide die
Miete ungefähr gleich stark bewegen (grob 900 € über ihren Bereich). Im Abstand wiegt ein Unterschied in der Fläche
also weit mehr als ein Unterschied in Kilometern, und die Fläche entscheidet fast allein. Misst du die Entfernung
stattdessen in Metern, ist es umgekehrt.

Im Modus **Du** wählst du zuerst die Einheit der Entfernungsspalte, **Kilometer** oder **Meter**. Das ändert die Zahlen
in den Daten: Aus 8,0 km werden 8000 m. Danach kannst du die Entfernung zusätzlich **mit s malnehmen**. Der Regler hat
eine logarithmische Skala und startet bei s = 1, der rohen Spalte. Eine Einheit Entfernung zählt dann wie s m². Die
senkrechte Achse zeigt s × Entfernung, die Zahl, mit der der Abstand zwischen Wohnungen tatsächlich rechnet. Die
gestrichelte Linie reicht bis zum fünften Nachbarn. Mit auf die Fläche gestreckten Achsen ist sie eine Ellipse: hoch
und schmal, wenn die Fläche dominiert, und breit und flach, wenn die Entfernung dominiert. Schalte die Achsen auf
maßstabsgetreu, und sie wird zum Kreis, so wie das Modell sie sieht, und die Wohnungen drängen sich in einem schmalen Streifen entlang des Merkmals, das weniger zählt. Klick auf eine Wohnung, um sie zur Anfrage zu machen und zu sehen, welche Nachbarn sie
wählt. Die Anzeige vergleicht den Leave-one-out-Fehler deiner Wahl (jede Wohnung wird aus den 39 anderen vorhergesagt)
mit dem des **StandardScalers**.

<Simulation />

Im Modus **Algorithmus** wählt der Scaler. Der **StandardScaler** zieht den Mittelwert ab und teilt jede Spalte durch
ihre Standardabweichung, sodass jedes Merkmal die Streuung 1 hat. Für den Abstand zwischen Wohnungen ist das dasselbe
wie ein bestimmtes s: das Verhältnis der Standardabweichungen, etwa 7. Der **MinMaxScaler** presst jede Spalte in [0, 1]
und entspricht einem anderen s, dem Verhältnis der Spannweiten. Die Kurve zeigt den Fehler für jedes s, mit deinem s und
beiden Scalern markiert. Beide landen nahe am Boden des Tals, dicht beim besten s auf dem Raster. Keiner von beiden
weiß etwas über die Miete. Sie machen die Spalten nur vergleichbar.

Das zweite Feld zeigt, dass Skalierung nicht nur bei Abständen zählt. Der **Gradientenabstieg** passt Miete ~ Fläche +
Entfernung an, einmal mit den rohen Spalten und einmal mit standardisierten, jeweils mit 95 % der größten Lernrate, die
noch konvergiert. Bei rohen Spalten bestimmt die große Flächenspalte diese Grenze, und sie ist winzig. Mit dieser Rate
bewegen sich das Entfernungsgewicht und der Achsenabschnitt in 100 Schritten kaum. Bei standardisierten Spalten ist die
Lernrate tausendfach größer, und der Abstieg ist nach wenigen Dutzend Schritten fertig.

<TryThis>

- Stell im Modus **Du** die Entfernung von Kilometern auf Meter um. Welches Merkmal entscheidet jeweils über die Nachbarn, und wie ändert sich das Bild mit maßstabsgetreuen Achsen?
- Such per Augenmaß ein s, das besser ist als die rohe Entfernung in km (s = 1). Vergleiche dann deinen Fehler mit dem des StandardScalers.
- Klick auf eine Wohnung am Rand des Diagramms. Ändern sich ihre Nachbarn, wenn s (in km) von 1 auf 7 geht? Welche liegt einer Wohnung näher, die in beiden Hinsichten ähnlich ist?
- Stell im Modus **Algorithmus** dein s auf den Wert des StandardScalers und auf den des MinMaxScalers. Warum sind die Fehler fast gleich?
- Drück auf „StandardScaler“ und wechsle dann die Einheit. Sein s ändert sich um den Faktor 1000. Warum bleiben die Nachbarn gleich?
- Starte beide Abstiege und beobachte die Tabelle. Welches Gewicht des rohen Laufs ist nach 100 Schritten noch weit von OLS entfernt, und warum kannst du die Lernrate nicht einfach erhöhen?

</TryThis>

---

## Fünf Skalierer im Vergleich

Standardisieren ist nicht der einzige Weg, eine Spalte auf einen gemeinsamen Maßstab zu bringen. scikit-learn hat dafür
fünf gängige Werkzeuge, und sie unterscheiden sich vor allem darin, was sie mit einer **schiefen** Spalte und mit
**Ausreißern** machen. Unten arbeiten alle fünf auf einer Spalte: dem Jahreseinkommen von 57 Haushalten, dazu drei sehr
hohe Einkommen (265, 410 und 780 Tsd. €), die du entfernen kannst. Die meisten Einkommen liegen zwischen 20 und
80 Tsd. €, der rechte Ausläufer ist lang.

Das Diagramm zeigt den gewählten Skalierer als **Übertragungskurve**: Das Einkommen geht auf der waagrechten Achse
hinein, der skalierte Wert kommt auf der senkrechten heraus. Unter der Kurve steht das Histogramm der rohen Einkommen,
rechts daneben das der skalierten Werte. Ist die Kurve eine Gerade, verschiebt und streckt der Skalierer nur, und das
Histogramm behält seine Form auf einer neuen Achse. Ist sie gebogen, ändert sich die Form selbst. Mit dem Schieberegler
verfolgst du ein Einkommen durch die Kurve. Die Punktreihen darunter zeigen alle fünf Ergebnisse auf einmal, jede auf
ihrer eigenen Achse.

<ScalerGallery />

Die ersten drei Skalierer sind **linear**: eine Verschiebung und eine Streckung, x′ = (x − Zentrum) / Maßstab. Sie
erhalten die Reihenfolge der Werte, die Verhältnisse ihrer Abstände und die Form des Histogramms. Sie unterscheiden sich
nur darin, welches Zentrum und welchen Maßstab sie nehmen.

- **StandardScaler** zieht den Mittelwert ab und teilt durch die Standardabweichung. Das Ergebnis hat Mittelwert 0 und
  Standardabweichung 1. Beide Kennzahlen werden von Ausreißern gezogen: Mit den drei hohen Einkommen beträgt die
  Standardabweichung etwa 110 Tsd. €, die Masse der Haushalte drängt sich in einem schmalen Band um −0,25, und das
  höchste Einkommen landet bei 6,5. Er ist der Standard für ungefähr symmetrische Merkmale ohne Extremwerte.
- **MinMaxScaler** bildet den kleinsten Trainingswert auf 0 und den größten auf 1 ab. Genau das sind die extremsten
  Werte der Spalte, also bestimmt ein einziger Ausreißer den Maßstab für alle: Mit dem Haushalt mit 780 Tsd. € teilt
  sich die mittlere Hälfte der Einkommen 3 % der Spannweite. Neue Werte außerhalb des Trainingsbereichs landen außerhalb
  von [0, 1]. Nimm ihn für Merkmale mit natürlichen Grenzen (Pixelhelligkeiten, Prozentwerte) oder wenn ein Modell
  Eingaben in einem festen Intervall erwartet.
- **RobustScaler** nimmt Kennzahlen, die ein paar Ausreißer nicht verschieben können: Er zieht den Median ab und teilt
  durch den Interquartilsabstand IQR = Q₇₅ − Q₂₅. Die mittlere Hälfte der Daten ist immer genau eine Einheit breit,
  egal was in den Ausläufern passiert. Die Ausreißer bleiben Ausreißer (780 Tsd. € landen bei etwa 33): Der
  RobustScaler entfernt oder kappt sie nicht, er verhindert nur, dass sie den Maßstab für alle anderen festlegen.

Die anderen beiden sind **nichtlinear**. Sie ändern die Form der Verteilung, und genau dafür sind sie da.

- **QuantileTransformer** ersetzt jeden Wert durch seinen Rang: x′ ist der Anteil der Trainingswerte unterhalb von x,
  die empirische Verteilungsfunktion. Die Ausgabe ist gleichmäßig über [0, 1] verteilt, egal wie die Eingabe aussah.
  Mit `output_distribution="normal"` laufen die Ränge zusätzlich durch die inverse Normalverteilungsfunktion, und das
  Histogramm wird zur Glockenkurve. Ausreißer verlieren ihr ganzes Gewicht: 780 Tsd. € ist einfach „der größte Wert",
  einen Rang über 410 Tsd. €. Der Preis: Gleiche Schritte in x′ sind gleiche Schritte im Rang, nicht im Einkommen. Die
  Transformation dehnt dichte Bereiche, staucht dünne und verzerrt Abstände. Werte jenseits des Trainingsbereichs werden
  auf 0 und 1 gekappt (bei normaler Ausgabe auf ±5,2, wo auch der kleinste und der größte Trainingswert landen).
- **PowerTransformer** wendet auf jeden Wert eine Potenzfunktion an und standardisiert danach. Yeo–Johnson (der
  Standard) verträgt auch null und negative Werte, Box–Cox braucht streng positive Daten. Der Exponent λ wird per
  Maximum-Likelihood angepasst, sodass das Ergebnis so nah an einer Normalverteilung liegt, wie eine Potenz es schafft.
  Für eine rechtsschiefe Spalte kommt λ unter 1 heraus (hier etwa −0,5, mit den drei hohen Einkommen −0,8), und die
  Potenz staucht den rechten Ausläufer ähnlich wie ein Logarithmus, der Fall λ = 0. Die Kurve ist glatt und erhält die
  Reihenfolge. Die höchsten Einkommen bleiben die höchsten, werden aber herangeholt, von 780 Tsd. € auf etwa 2,4
  Standardabweichungen.

**Welcher also?** Für abstandsbasierte Modelle und Gradientenabstieg auf gutmütigen Merkmalen ist der StandardScaler der
sichere Standard. Hat ein Merkmal ein paar Extremwerte, die du behalten willst, nimm den RobustScaler. Der MinMaxScaler
ist für begrenzte Merkmale und Modelle, die einen festen Eingabebereich brauchen. Der PowerTransformer ist für stark
schiefe Merkmale in Modellen, die mit ungefähr normalverteilten Eingaben am besten arbeiten, etwa lineare Modelle und
Gaussian Naive Bayes. Zum QuantileTransformer greifst du, wenn nur die Reihenfolge der Werte verlässlich ist, und nimmst
dafür verzerrte Abstände in Kauf. Bäume brauchen keinen von ihnen. Welchen du auch wählst: Er lernt seine Kennzahlen in
`fit`, also passe ihn nur an den Trainingszeilen an, am besten in einer Pipeline.

<TryThis>

- Lass die drei höchsten Einkommen drin und vergleiche StandardScaler mit RobustScaler. Wie breit ist die mittlere
  Hälfte der Einkommen auf der jeweiligen skalierten Achse? Entferne nun die drei. Welcher der beiden ändert sich
  stärker, und warum?
- Wähle den MinMaxScaler und verfolge 100 Tsd. €. Wo landet das Einkommen mit und ohne die drei hohen Einkommen?
- Wähle den QuantileTransformer. Wie sieht das Histogramm rechts aus, und was bleibt von der Lücke zwischen 410 und
  780 Tsd. €? Stelle die Zielverteilung auf normal.
- Wähle den PowerTransformer und wechsle zwischen Yeo–Johnson und Box–Cox. Warum sind λ und die Kurve für diese Spalte
  fast gleich?
- Schau auf die Punktreihen. Welche Skalierer erhalten die Form der Spalte, welche ändern sie?

</TryThis>

---

## Skalierung und Clustering

K-Means gruppiert Zeilen nach derselben Art von Luftlinienabstand wie k-NN, also entscheiden auch hier die Einheiten,
und das Ergebnis ist kein etwas schlechterer Fehler, sondern eine andere Gruppierung. Unten siehst du 60 Wohnungen: 30
im Zentrum, etwa 1,5 km draußen, und 30 in einem Vorort, etwa 8 km draußen. Ihre Flächen sind an beiden Orten
gleichmäßig zwischen 35 und 135 m² verteilt. K-Means sucht zwei Cluster und weiß nicht, welche Wohnung wo liegt.

Mit der Entfernung in km (s = 1) streut die Spalte Fläche etwa achtmal so stark wie die Spalte Entfernung. K-Means
teilt die Wohnungen in kleine und große, die Grenze verläuft senkrecht durch das Diagramm, und Zentrum und Vorort sind
in beiden Clustern gemischt (Adjusted Rand Index etwa 0). Miss die Entfernung in Metern (s = 1000), und die Grenze
liegt waagerecht: Zentrum gegen Vorort, Übereinstimmung 1. Schieb den Regler, um zu finden, wo die Cluster kippen.

<ScalingKMeans />

Sie kippen bei s ≈ 7,4. StandardScaler (s ≈ 8,4) und MinMaxScaler (s ≈ 10,6) landen beide auf der richtigen Seite,
aber knapp. Das ist kein Zufall dieser Daten. Nach dem Standardisieren hat jede Spalte die Streuung 1 und im Abstand
gleich viel zu sagen. Die gleichmäßig verteilte Fläche in der Mitte zu teilen, entfernt immer noch drei Viertel ihrer
Streuung, ein Schnitt in der Lücke zwischen Zentrum und Vorort fast die ganze Streuung der Entfernung. K-Means nimmt den
Schnitt, der die Inertia stärker senkt, und die Lage gewinnt nur knapp. Ein Skalierer macht die Spalten vergleichbar;
er weiß nicht, in welcher Spalte die Gruppen stecken. Wenn du weißt, dass die Lage wichtiger ist, gewichte sie stärker
oder lass die Fläche beim Clustern weg.

<TryThis>

- Drück „km (s = 1)“ und „Meter (s = 1000)“. Welches Merkmal entscheidet jeweils über die Cluster, und wie liegt die Grenze?
- Schieb den Regler langsam von 1 nach oben. Ändern sich die Cluster allmählich oder auf einen Schlag, und warum?
- Drück „StandardScaler“ und dann „MinMaxScaler“. Wie weit liegt jeder vom Kipppunkt entfernt?
- Schau dir bei s = 1 die Quadrate der Clusterzentren an: Wo liegen sie auf der Entfernungsachse, und was sagt dir das über die beiden Cluster?

</TryThis>

---

## Die Formeln

Standardisieren macht aus einer Spalte x mit Mittelwert μ und Standardabweichung σ z-Werte, Min-Max-Skalierung bildet sie
auf [0, 1] ab:

<Formula tex={String.raw`z = \frac{x - \mu}{\sigma} \qquad\qquad x' = \frac{x - x_{\min}}{x_{\max} - x_{\min}}`} />

Ein Nächste-Nachbarn-Modell vergleicht Zeilen über ihren Abstand. Wird die Entfernungsspalte mit s multipliziert, ist
der Abstand zweier Wohnungen

<Formula tex={String.raw`d = \sqrt{(\Delta\text{Fläche})^2 + (s\,\Delta\text{Entfernung})^2}`} />

Standardisieren entspricht s = σ<sub>Fläche</sub> / σ<sub>Entfernung</sub> (der Mittelwert fällt in Differenzen heraus),
Min-Max-Skalierung s = Spannweite<sub>Fläche</sub> / Spannweite<sub>Entfernung</sub>. Beim Gradientenabstieg auf dem
MSE muss die Lernrate unter 2 / λ<sub>max</sub> bleiben, wobei λ<sub>max</sub> der größte Eigenwert der Matrix
(2/n) AᵀA mit A = [1, x₁, x₂] ist. Eine Spalte mit großen Werten macht λ<sub>max</sub> riesig, und die anderen Gewichte
lernen im Schneckentempo.

Der robuste und die beiden nichtlinearen Skalierer, mit F̂ der empirischen Verteilungsfunktion der Trainingsspalte und
Φ⁻¹ der Umkehrung der Standardnormal-Verteilungsfunktion:

<Formula tex={String.raw`x' = \frac{x - \operatorname{Median}}{Q_{75} - Q_{25}} \qquad\qquad x' = \hat F(x) \;\;\text{oder}\;\; x' = \Phi^{-1}\big(\hat F(x)\big)`} />

Yeo–Johnson für x ≥ 0 (für x &lt; 0 spiegelt sie die Formel mit 2 − λ) und Box–Cox für x &gt; 0. Danach wird jeweils
standardisiert:

<Formula tex={String.raw`\psi_\lambda(x) = \begin{cases} \dfrac{(x+1)^\lambda - 1}{\lambda} & \lambda \neq 0 \\[4pt] \ln(x + 1) & \lambda = 0 \end{cases} \qquad\qquad \psi^{\text{BC}}_\lambda(x) = \begin{cases} \dfrac{x^\lambda - 1}{\lambda} & \lambda \neq 0 \\[4pt] \ln x & \lambda = 0 \end{cases}`} />

**Fazit:** Modelle, die auf Abständen (k-NN, k-Means, SVMs) oder auf Gradientenabstieg (lineare Modelle, neuronale
Netze) beruhen, hängen von den Einheiten ihrer Merkmale ab. Skaliere die Spalten und passe den Scaler nur an den
Trainingsdaten an. StandardScaler, MinMaxScaler und RobustScaler verschieben und strecken nur. Der RobustScaler ist der,
den Ausreißer nicht kapern können. QuantileTransformer und PowerTransformer formen eine schiefe Spalte zusätzlich um.
Bäume, die ein Merkmal nur mit einem Schwellenwert vergleichen, ist das egal.

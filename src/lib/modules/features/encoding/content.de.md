<script>
	import Simulation from './Simulation.svelte';
	import OneHot from './OneHot.svelte';
	import TargetEncoding from './TargetEncoding.svelte';
	import Hashing from './Hashing.svelte';
	import NativeSplits from './NativeSplits.svelte';
	import Cyclical from './Cyclical.svelte';
	import TryThis from '#lib/ui/TryThis.svelte';
	import Formula from '#lib/ui/Formula.svelte';
</script>

Ein lineares Modell multipliziert Zahlen mit Gewichten, aber „Stadtteil“ ist ein Name: Hafen, Am Hang, Markt,
Bahnhof. Bevor das Modell damit arbeiten kann, musst du den Namen in Zahlen übersetzen. Das ist das **Kodieren**,
und wie du es machst, bestimmt, was das Modell lernen kann. Diese Seite zeigt vier Kodierer, jeden mit eigener
Simulation: **ordinal** (eine Zahl pro Kategorie), **One-Hot** (eine 0/1-Spalte pro Kategorie), **Target
Encoding** (jede Kategorie wird durch den mittleren Zielwert ihrer Zeilen ersetzt) und **Feature Hashing** (eine
Hashfunktion wählt die Spalte). Danach kommen Bäume, die gar keine Kodierung brauchen, **native kategoriale
Aufteilungen**, und **zyklische** Merkmale wie die Stunde des Tages.

Die ersten beiden nutzen dieselben 40 Wohnungen in vier Stadtteilen. Die Miete wächst mit der Fläche, und jeder
Stadtteil hat seinen eigenen Aufschlag.

---

## Ordinale Kodierung

Ein ordinaler Kodierer gibt jeder Kategorie eine ganze Zahl: 0, 1, 2, 3. Das Modell bekommt eine neue Spalte und
ein Gewicht w₂, ein Stadtteil wird also um w₂ × Code verschoben. Weil die Codes feststehen, wählst du nur die
**Reihenfolge**: welcher Stadtteil die 0 bekommt, welcher die 1 und so weiter. scikit-learns `OrdinalEncoder`
sortiert die Namen alphabetisch, außer du gibst mit `categories=[...]` deine eigene Reihenfolge vor.

Im Modus **Du** bist du der Kodierer. Zieh die Stadtteile zwischen die Codes. Bei jeder Änderung der Reihenfolge
wird das Modell Miete ~ Fläche + Code neu angepasst, und du siehst seine vier parallelen Geraden, eine pro
Stadtteil. Gleiche Schritte zwischen den Codes bedeuten gleiche Schritte zwischen den Geraden, also entscheidet die
Reihenfolge, ob die Geraden den Punkten folgen können.

<Simulation />

Wechsle zu **Algorithmus** und drück auf Play: Der Algorithmus probiert alle 4! = 24 Reihenfolgen aus und behält die
beste. Er beginnt mit der alphabetischen Reihenfolge, die R² = 0,735 erreicht, und endet bei Bahnhof &lt; Markt
&lt; Hafen &lt; Am Hang mit R² = 0,953. Selbst diese Reihenfolge bleibt unter der One-Hot-Kodierung (0,968), denn
keine Reihenfolge kann die drei Schritte zwischen benachbarten Stadtteilen ungleich machen.

Beachte, dass die Suche die Mieten brauchte, um die beste Reihenfolge zu finden. Ein ordinaler Code ist eine
Annahme, die du mitbringst, und hier mussten erst die Daten verraten, welche. Target Encoding, weiter unten, treibt
diese Idee weiter.

Schalte das Beispiel auf **Energieklasse** für eine Kategorie, die wirklich eine Reihenfolge hat. Die Klassen reichen
von A (beste) bis G, und jede Stufe nach unten kostet ungefähr gleich viel Miete. Sie beginnen in einer zufälligen
Reihenfolge: Bring sie in die Reihenfolge, die du kennst. Eine Suche ist hier nicht nötig, denn die Reihenfolge ergibt
sich aus der Bedeutung der Namen, nicht aus den Mieten, und du gibst sie `OrdinalEncoder(categories=[["A", …, "G"]])`
mit. A und G haben nur je eine Trainingswohnung, deshalb zählt der RMSE auf 36 Testwohnungen. Im Modus **Algorithmus**
vergleichst du den ordinalen Code mit One-Hot:

- **ordinal A–G**: eine Spalte, und jede Stufe nach unten kostet gleich viel (etwa 66 €). A und G folgen dem Trend
  aller Klassen: 61 € auf den Testwohnungen.
- **One-Hot**: sieben Spalten. Es passt die Trainingswohnungen am besten an (44 €), aber A und G folgen je ihrer
  einzigen Wohnung, und auf den Testwohnungen steigt der Fehler auf 80 €.

Mit einer echten Reihenfolge braucht ein ordinaler Code weniger Gewichte, und er hilft genau dort, wo One-Hot am
schwächsten ist: bei den seltenen Ausprägungen.

<TryThis>

- Beginne mit der alphabetischen Reihenfolge. Wie viel bringt der Code gegenüber der Fläche allein (R² = 0,515)?
- Vertausche zwei benachbarte Stadtteile und beobachte R². Welcher Tausch hilft am meisten?
- Finde eine Reihenfolge mit 0,953. Dreh sie dann komplett um. Warum ist der Wert genau gleich, und was passiert mit dem Vorzeichen des Code-Gewichts?
- Such im Modus **Algorithmus** nach Paaren gleich hoher Balken. Wie viele verschiedene Werte gibt es unter den 24 Reihenfolgen?
- Schalte auf **Energieklasse** und bring die Klassen in Reihenfolge. Erreichst du den Test-RMSE von `OrdinalEncoder`? Spielt es eine Rolle, ob du von A nach G oder von G nach A gehst?
- Beginne mit A bis G und vertausche nur A und G. Warum schadet das Verschieben zweier seltener Klassen dem Testfehler so sehr (von 61 € auf 134 €)?
- Zeig im Modus **Algorithmus** die wahren Aufschläge und vergleiche die Verschiebungen von A und G bei beiden Kodierern.

</TryThis>

Mit den Codes 0, 1, …, K−1 lautet das Modell

<Formula tex={String.raw`\hat{y} = b + w_1\,\text{Fläche} + w_2\,\text{Code}(\text{Stadtteil}),\qquad \text{Code} \in \{0, 1, \dots, K-1\}`} />

benachbarte Kategorien liegen also immer w₂ auseinander. Die ordinale Kodierung ist die richtige Wahl, wenn die
Kategorien wirklich eine Reihenfolge mit ungefähr gleichen Schritten haben, etwa Energieklasse A–G (das zweite Beispiel oben), Schulnoten
oder „klein / mittel / groß“. Sie passt auch für **Baummodelle**: Ein Baum teilt bei „Code ≤ 1,5“ und kümmert sich
nicht um die Abstände, und mit genug Teilungen kann er jede Kategorie abtrennen, egal in welcher Reihenfolge.

---

## One-Hot-Kodierung

Die One-Hot-Kodierung gibt jedem Stadtteil eine eigene Spalte: 1 für Wohnungen in diesem Stadtteil, sonst 0. Jede
Spalte hat ihr eigenes Gewicht, das Modell lernt also eine freie Verschiebung pro Stadtteil, ohne vorgegebene
Reihenfolge und ohne vorgegebene Abstände.

Im Modus **Du** bist du das Modell. Die Gerade jedes Stadtteils hat einen Punkt: Zieh ihn nach oben oder unten, um
das Niveau dieses Stadtteils festzulegen. Der Schieberegler stellt die Steigung ein, die alle vier Geraden teilen.
Die Anzeige vergleicht deinen RMSE mit der Methode der kleinsten Quadrate. Am Anfang liegen alle vier Geraden
übereinander: Das ist das Modell mit der Fläche allein.

<OneHot />

Im Modus **Algorithmus** passt die Methode der kleinsten Quadrate die Steigung und die vier Verschiebungen auf
einmal an. Die Tabelle zeigt die kodierten Zeilen, die Balken die gelernten Verschiebungen, und mit dem Schalter
„Wahre Aufschläge zeigen“ siehst du zum Vergleich, womit die Mieten erzeugt wurden.

Lässt du die erste Spalte weg, wird Hafen zur Basis: Der Achsenabschnitt beschreibt jetzt Hafen, und jeder andere
Koeffizient ist ein Unterschied zu Hafen. Behältst du alle vier Spalten, ergeben sie immer zusammen 1, dieselbe
Information wie der Achsenabschnitt (die _Dummy-Variablen-Falle_). Die Anpassung bleibt in beiden Fällen gleich,
nur die Aufteilung der Verschiebung auf Achsenabschnitt und Spalten ändert sich.

Schalte das Beispiel auf **Seltene & neue Stadtteile** für die zwei Probleme, auf die One-Hot in der Praxis stößt.
Drei der acht Stadtteile haben nur ein oder zwei Trainingswohnungen, ihre Gewichte folgen also diesen wenigen
Wohnungen. Und Neufeld kommt im Training gar nicht vor: Wenn die erste Wohnung von dort kommt, hat der Kodierer keine
Spalte dafür. Bewertet wird der RMSE auf 29 Testwohnungen.

Im Modus **Du** bist du der Kodierer: Klick auf einen Stadtteil, um ihm eine eigene Spalte zu geben oder ihn in eine
gemeinsame Spalte „Sonstige“ zu stecken. Ein unbekannter Stadtteil wie Neufeld landet ebenfalls in „Sonstige“, oder
bekommt lauter Nullen, wenn du keine Spalte „Sonstige“ angelegt hast. Im Modus **Algorithmus** macht `OneHotEncoder`
dasselbe mit zwei Einstellungen:

- `min_frequency=k` steckt jeden Stadtteil mit weniger als k Trainingswohnungen in eine gemeinsame Spalte
  „infrequent“.
- `handle_unknown` entscheidet, was mit einem nie gesehenen Stadtteil passiert: `"error"` (der Standard) verweigert
  ihn, das Modell stürzt also bei der ersten Wohnung in Neufeld ab; `"ignore"` gibt ihm eine Zeile aus Nullen, und das
  Modell sagt allein mit dem Achsenabschnitt vorher; `"infrequent_if_exist"` steckt ihn in die Spalte „infrequent“,
  zu den seltenen Stadtteilen.

Mit einer Spalte pro Stadtteil und Nullen für Neufeld liegt der Test-RMSE bei 92 €. Die seltenen Stadtteile
zusammenzulegen bringt ihn auf 85 €, und Neufeld ebenfalls in die Spalte „infrequent“ zu schicken auf 61 €. Das klappt
hier, weil die seltenen Stadtteile und der neue einander ähneln: kleine Stadtteile am Stadtrand. Auch Zusammenlegen
ist eine Annahme. Im Energieklassen-Beispiel oben hätte das Zusammenlegen der seltenen Klassen A und G die beste und
die schlechteste Klasse in eine Spalte gesteckt.

<TryThis>

- Trenne die vier Geraden nach Augenmaß, bis der RMSE unter 60 € fällt. Welchen Stadtteil hast du am weitesten verschoben, und in welche Richtung?
- Komm bis auf 1 € an den RMSE des Algorithmus heran. Musst du dafür auch die Steigung ändern oder nur die Niveaus?
- Schalte im Modus **Algorithmus** zwischen „keine“ und „die erste“ Spalte weglassen um. Welche Zahlen ändern sich, welche bleiben gleich? Zeig die wahren Aufschläge und vergleiche sie mit der Spalte „zu Markt“.
- Schalte auf **Seltene & neue Stadtteile**. Welche Stadtteile würdest du in „Sonstige“ stecken? Versuch, `min_frequency=3` zu schlagen.
- Steck nur Bachufer, den Stadtteil mit einer einzigen Wohnung, in „Sonstige“. Was passiert mit der Verschiebung von Neufeld, und warum?
- Stell im Modus **Algorithmus** `handle_unknown` auf `"error"`, dann auf `"ignore"`. Wohin wandert der Punkt von Neufeld mit Nullen, und für welche Miete steht das?

</TryThis>

Mit One-Hot-Kodierung hat das Modell ein Gewicht β_k für jeden Stadtteil, und der Indikator [Stadtteil = k] ist 1
für diesen Stadtteil und sonst 0:

<Formula tex={String.raw`\hat{y} = b + w_1\,\text{Fläche} + \sum_{k} \beta_k\,[\text{Stadtteil} = k]`} />

Mit allen K Spalten ergeben die Indikatoren zusammen 1, also lassen sich b und die β_k gegeneinander verschieben,
ohne dass sich eine Vorhersage ändert. Mit einer weggelassenen Spalte verschwindet diese Redundanz. One-Hot ist der
Standard für Kategorien ohne Reihenfolge, solange es nicht zu viele sind: Jede Kategorie kostet eine Spalte, und eine
Kategorie mit nur wenigen Zeilen bekommt ein Gewicht, das an genau diese wenigen Zeilen angepasst ist.

---

## Target Encoding

Manche Kategorien haben Hunderte Ausprägungen: Straßen, Postleitzahlen, Produktnummern. One-Hot liefert dann
Hunderte Spalten, viele davon für Ausprägungen mit nur einer oder zwei Zeilen. **Target Encoding** liefert
stattdessen eine einzige Spalte: Jede Ausprägung wird durch den mittleren Zielwert ihrer Zeilen ersetzt, hier die
mittlere Miete in dieser Straße.

Die neuen Daten sind 200 Wohnungen in 100 Straßen, und einige Straßen kommen viel häufiger vor als der Rest. Die
ersten 120 Wohnungen sind das Trainingsset und verteilen sich auf 61 Straßen, mehr als die Hälfte davon (34) mit
nur einer Wohnung. Die übrigen 80 Wohnungen sind das Testset. Das Modell ist wieder Miete ~ Fläche + eine kodierte
Spalte, und es zählt das R² auf den Testwohnungen.

Ein roher Mittelwert aus ein oder zwei Wohnungen ist vor allem Rauschen, deshalb **glättet** der Kodierer ihn: Er
fügt m Pseudo-Wohnungen mit der mittleren Gesamtmiete hinzu. Eine Straße mit vielen Wohnungen behält ihren eigenen
Mittelwert, eine Straße mit einer Wohnung rückt fast ganz zum Gesamtmittel. Die zweite Wahl ist, aus welchen Zeilen
die Kodierung berechnet wird. **In-sample** heißt, jede Trainingswohnung wird mit einem Mittelwert kodiert, in dem
ihre eigene Miete steckt. **5 Folds** heißt, die Trainingswohnungen werden in fünf Blöcke geteilt, und jeder Block
wird mit Mittelwerten aus den anderen vier kodiert.

Im Modus **Du** wählst du beides. Das Streudiagramm zeigt für jede Trainingsstraße den rohen Mittelwert gegen den
kodierten Wert: Auf der Diagonalen ist nichts geglättet, auf der Waagerechten alles. Die Balken zeigen das R² auf den
Trainings- und auf den Testwohnungen, neben der Fläche allein und One-Hot mit 61 Spalten.

<TargetEncoding />

Beginne in-sample mit m = 0. Das Trainings-R² springt von 0,55 auf 0,77, aber das Test-R² fällt auf 0,43, unter die
Fläche allein (0,59). Die Tabelle zeigt, warum: Eine Straße mit einer Wohnung wird genau mit der Miete dieser Wohnung
kodiert, im Training scheint die Spalte also die Antwort zu kennen. Das ist **Target Leakage**, dieselbe Falle wie im
Modul _Data Leakage_, nur direkt im Merkmal eingebaut. Glättung mildert das, aber in-sample kommt das Test-R² nie über
die Fläche allein hinaus.

Schalte auf 5 Folds, und das Trainings-R² fällt auf ehrliche 0,57, während das Test-R² auf 0,62 steigt. Jetzt ist die
Kodierung ein echtes Merkmal: Sie trägt, was die anderen Wohnungen der Straße sagen, nicht die eigene Miete.

Im Modus **Algorithmus** erledigt `TargetEncoder` beides selbst. `fit_transform` kodiert die Trainingszeilen mit
Cross-Fitting (5 Folds), und mit `smooth="auto"` wählt er die Stärke der Glättung für jede Straße aus den Daten. Neue
Wohnungen kodiert `transform` mit den Mittelwerten aller Trainingswohnungen; eine Straße, die im Training nie vorkam,
bekommt das Gesamtmittel. Test-R²: 0,611, besser als One-Hot (0,563) und die Fläche allein, mit einer Spalte statt 61.

<TryThis>

- Bewege in-sample m von 0 auf 100. Was passiert mit Trainings- und Test-R², und warum rücken sie zusammen?
- Schalte auf 5 Folds und such das m mit dem besten Test-R². Schlägst du die automatische Wahl von `TargetEncoder`?
- Sieh dir die Tabelle bei m = 0 an. Finde eine Straße mit nur einer Wohnung und vergleiche ihre Kodierung in-sample und mit 5 Folds.
- Welche Straßen bewegen sich im Streudiagramm am stärksten, wenn du m erhöhst: die mit großen oder die mit kleinen Kreisen?
- One-Hot passt die Trainingswohnungen am besten an. Warum schneidet es auf den Testwohnungen von den drei Kodierungen am schlechtesten ab?

</TryThis>

Mit m Pseudo-Wohnungen wird eine Straße k mit n_k Wohnungen und mittlerer Miete ȳ_k kodiert als

<Formula tex={String.raw`\text{enc}(k) = \frac{n_k\,\bar{y}_k + m\,\bar{y}}{n_k + m}`} />

wobei ȳ das Gesamtmittel ist. Mit `smooth="auto"` ergibt sich das Gewicht des eigenen Mittelwerts aus der Streuung
des Zielwerts insgesamt (σ²) und innerhalb der Straße (s_k², die Summe der quadrierten Abweichungen von ȳ_k):

<Formula tex={String.raw`\text{enc}(k) = \lambda_k\,\bar{y}_k + (1 - \lambda_k)\,\bar{y},\qquad \lambda_k = \frac{n_k\,\sigma^2}{n_k\,\sigma^2 + s_k^2 / n_k}`} />

Eine Straße mit vielen Wohnungen, die sich einig sind, bekommt λ nahe 1. Eine Straße mit nur einer Wohnung hat
s_k² = 0 und bekommt ebenfalls λ = 1. Deshalb ist das Cross-Fitting auch mit automatischer Glättung nötig.

---

## Feature Hashing

Target Encoding braucht das Ziel, und One-hot braucht eine Liste aller Kategorien, das **Vokabular**. Bei Millionen
Kategorien (Wörter, Nutzer-IDs, URLs) oder bei Kategorien, die laufend neu dazukommen, wird schon diese Liste zum
Problem. **Feature Hashing** (der Hashing-Trick) kommt ohne sie aus. Eine Hashfunktion macht aus dem Text
`street=S042` eine große Zahl, und diese Zahl modulo `n_features` ist die Spalte. Gespeichert wird nichts, jede neue
Straße bekommt sofort eine Spalte, und die Zahl der Spalten steht von vornherein fest.

Der Preis sind **Kollisionen**: Mit weniger Spalten als Kategorien teilen sich mehrere Straßen eine Spalte und damit
einen Koeffizienten. Mit `alternate_sign` gibt der Hash jeder Kategorie zusätzlich ein Vorzeichen, +1 oder −1. So
heben sich kollidierende Straßen im Mittel auf, statt sich aufzutürmen.

Die Wohnungen sind dieselben wie oben. Mit bis zu 1024 Spalten und nur 120 Trainingswohnungen wird die einfache
Methode der kleinsten Quadrate instabil. Jedes Modell in diesem Abschnitt ist deshalb `Ridge(alpha=3)`, eine leicht
regularisierte lineare Regression und der übliche Partner gehashter Merkmale. Damit schneidet auch One-hot besser ab
als oben: Test-R² 0,651 statt 0,563.

Im Modus **Du** wählst du `n_features` und `alternate_sign`. Die Liste zeigt, welche Straßen sich eine Spalte teilen;
ein Minus markiert Straßen, die −1 eintragen. Im Modus **Algorithmus** wird jede Einstellung ausprobiert und die beste
gezeigt.

<Hashing />

- **4 Spalten:** 61 Straßen in 4 Spalten, etwa 15 pro Koeffizient. Das Modell kann nur vier Mischungen von Straßen
  unterscheiden: Test-R² 0,628, besser als die Größe allein (0,588), schlechter als One-hot.
- **16 Spalten:** 15 Spalten belegt, noch immer teilt jede Straße ihre Spalte: 0,628.
- **128 und 256 Spalten:** Die meisten Straßen haben eine eigene Spalte, und das Test-R² steigt auf 0,670, so gut wie
  One-hot (0,651), ganz ohne Vokabular. Ein paar Straßen aus dem Testdatensatz, die im Training nie vorkamen, landen
  auf einer Spalte, die von anderen Straßen gelernt wurde; bei One-hot bekämen sie Nullen.
- **1024 Spalten:** Fast keine Kollisionen mehr (zwei Straßen teilen sich eine Spalte), und das Ergebnis ist dasselbe
  wie bei One-hot, 0,649.
- **`alternate_sign` aus** ist hier bei fast jeder Größe schlechter (0,58–0,63). Am wichtigsten ist das Vorzeichen,
  wenn eine Zeile viele gehashte Merkmale hat, etwa die Wörter eines Texts: Kollidierende Wörter heben sich dann im
  Mittel auf, statt sich aufzutürmen.

<TryThis>

- Fang bei 4 Spalten an und verdopple sie Schritt für Schritt. Ab welchem `n_features` hält Hashing mit One-hot mit?
- Such bei 32 Spalten eine Spalte nur mit Straßen aus dem Testdatensatz. Was sagt das Modell für Wohnungen in diesen Straßen voraus?
- Schalte bei 64 Spalten `alternate_sign` aus. Wechselt eine Straße die Spalte, oder ändern sich nur die Vorzeichen? Was passiert mit dem Test-R²?

</TryThis>

Die Spalte und das Vorzeichen der Kategorie x, mit h einem 32-Bit-Hash (MurmurHash3 in scikit-learn):

<Formula tex={String.raw`\text{Spalte}(x) = |h(x)| \bmod n_\text{features}, \qquad \text{Vorzeichen}(x) = \begin{cases} -1 & h(x) < 0 \\ +1 & \text{sonst} \end{cases}`} />

In scikit-learn ist das `FeatureHasher(n_features=..., input_type="dict")` für Dicts wie `{"street": "S042"}` oder
`input_type="string"` für Listen von Tokens. Für Text macht `HashingVectorizer` dasselbe mit Wörtern.

---

## Bäume ohne Kodierung: native kategoriale Aufteilungen

Bis hierher ging es um lineare Modelle, die Zahlen brauchen. Ein **Entscheidungsbaum** stellt nur Fragen wie
„Fläche ≤ 68,5?“, könnte also im Prinzip direkt nach einer Kategorie fragen: „Ist der Stadtteil Hanglage, Burgberg
oder Abtei?“. Mit den Kodierungen von oben geht das nicht:

- mit **ordinalen Codes** kann eine Frage nur die Codes zerschneiden, „Code ≤ 4“, und trennt also immer die ersten
  Stadtteile des Alphabets vom Rest;
- mit **One-Hot** kann eine Frage nur einen Stadtteil gegen alle anderen stellen.

`HistGradientBoostingRegressor`, das schnelle Gradient Boosting von scikit-learn, kann ein kategoriales Merkmal
dagegen **nativ** aufteilen: Eine beliebige Gruppe von Kategorien geht nach links, der Rest nach rechts. Zwölf
Stadtteile lassen sich auf 2047 Arten in zwei Gruppen teilen, zu viele, um sie an jedem Knoten auszuprobieren. Der
Trick: Sortiere die Stadtteile nach ihrem mittleren Residuum und probiere nur die Schnitte dieser sortierten Liste.
Bei quadratischem Fehler ist die beste Gruppierung immer darunter (Fisher, 1958), und es sind 11 Versuche statt 2047.

Die Wohnungen sind neu: zwölf Stadtteile, und teure und günstige wechseln sich im Alphabet ab. Im Modus **Du** baust
du die erste Frage nach dem Stadtteil selbst: Schick Stadtteile nach links oder rechts und sieh, welchen Anteil des
quadratischen Fehlers sie beseitigt. Im Modus **Algorithmus** werden die Stadtteile sortiert und die 11 Schnitte
einer nach dem anderen ausprobiert, von beiden Enden der sortierten Liste, wie in scikit-learn.

<NativeSplits />

- **Die erste Frage:** Die native Aufteilung beseitigt 34,3 % des quadratischen Fehlers. Sie stellt die sechs teuren
  Stadtteile auf eine Seite, und keine andere der 2047 Gruppierungen ist besser. Der beste Schnitt der alphabetischen
  Codes beseitigt nur 5,9 %, der beste einzelne Stadtteil mit mindestens 20 Wohnungen 8,0 %.
- **100 Bäume mit 31 Blättern:** Native Aufteilungen erreichen ein Test-R² von 0,937. One-Hot kommt nahe heran
  (0,915), ordinale Codes bleiben bei 0,864. Die Bäume auf ordinalen Codes und One-Hot brauchen viel mehr Fragen
  nach dem Stadtteil, um dieselben Gruppen herauszuschneiden (491 und 248 statt 232).
- **Baumstümpfe (2 Blätter):** Jeder Baum stellt eine einzige Frage. Mit nativen Aufteilungen stellt schon der dritte
  Baum die beste Frage von oben, und das Test-R² erreicht nach 100 Bäumen 0,939. One-Hot kommt auf 0,774,
  ordinale Codes auf 0,626.
- **Nach 10 Bäumen** ist der Abstand groß: 0,776 für native Aufteilungen, etwa 0,46–0,49 für die anderen bei
  31 Blättern.

<TryThis>

- Schaffst du im Modus **Du** mehr als 34,3 %? Fang mit der alphabetischen Hälfte an (Abtei bis Feldblick) und
  verschieb einen Stadtteil nach dem anderen.
- Schick nur die Hanglage nach links. Wie viel beseitigt das, und warum würde scikit-learn diese Frage ablehnen?
- Stell 2 Blätter pro Baum ein. Welche Kodierung gewinnt am meisten durch viele Bäume, und welche holt nie auf?

</TryThis>

Native Aufteilungen sortieren die Kategorien c nach ihrer Summe der Gradienten G_c und Hessewerte H_c (bei
quadratischem Fehler: minus die Summe der Residuen und die Anzahl). scikit-learn addiert 10 zur Anzahl, damit kleine
Kategorien Richtung 0 rücken, und Kategorien mit weniger als 10 Zeilen nehmen an der Sortierung nicht teil und gehen
immer nach rechts:

<Formula tex={String.raw`\text{Sortierschlüssel}(c) = \frac{G_c}{H_c + 10}, \qquad \text{Gewinn} = \frac{G_L^2}{H_L} + \frac{G_R^2}{H_R} - \frac{G^2}{H}`} />

In scikit-learn übergibst du `categorical_features=[False, True]` (oder eine boolesche Maske, oder `"from_dtype"` für
pandas-Spalten vom Typ `category`). Die Spalte enthält ganzzahlige Codes 0, 1, 2, … und höchstens 255 Kategorien.
LightGBM, XGBoost und CatBoost haben ähnliche Optionen.

---

## Zyklische Merkmale

Manche Zahlen laufen im Kreis: die Stunde des Tages, der Wochentag, der Monat. Nach Stunde 23 kommt Stunde 0, nach
Dezember kommt Januar. Als einfache Zahl sagt die Stunde, dass 23 Uhr und 0 Uhr 23 auseinanderliegen, so weit, wie zwei
Stunden nur auseinanderliegen können. Für ein lineares Modell ist das doppelt ein Problem: Ein einziges Gewicht kann die
Temperatur über den Tag nur steigen oder fallen lassen, und was es lernt, springt um Mitternacht zurück.

Die Lösung: Setz die Stunde auf einen Kreis. Jede Stunde wird zu zwei Spalten, den Koordinaten ihres Punkts auf einem
Zifferblatt:

<Formula tex={String.raw`\text{Stunde} \;\mapsto\; \Big(\sin\tfrac{2\pi\,\text{Stunde}}{24},\; \cos\tfrac{2\pi\,\text{Stunde}}{24}\Big)`} />

Mitternacht liegt oben, 6 Uhr rechts, Mittag unten und 23 Uhr direkt neben 0 Uhr. Unten siehst du Temperaturmessungen:
36 zu zufälligen Stunden an drei Tagen zum Trainieren und zwei volle Tage zum Testen. Für fünf Stunden gibt es gar keine
Trainingsmessung.

Im Modus **Du** sind die beiden Gewichte von sin und cos ein Pfeil auf dem Zifferblatt. Zieh seine Spitze: Der Pfeil
zeigt auf die wärmste Stunde, und seine Länge gibt an, wie weit die Temperatur über und unter das Niveau b schwingt. Die
Vorhersage für eine Stunde ist das Niveau plus die Projektion ihres Punkts auf den Pfeil, und das rechte Diagramm
zeichnet sie über zwei Tage hintereinander.

<Cyclical />

Im Modus **Algorithmus** passt die Methode der kleinsten Quadrate jede Kodierung an die Trainingsmessungen an:

- **Rohe Stunde**, eine Spalte: Die Gerade steigt von 10,2 °C um 0 Uhr auf 16,9 °C um 23 Uhr und fällt um Mitternacht
  um 6,7 °C. Sie kann sich weder biegen noch den Kreis schließen. Test-RMSE 2,98 °C.
- **One-Hot**, 24 Spalten: Jede Stunde bekommt ihren eigenen Wert. Das folgt den Trainingsmessungen eng (Train-RMSE
  0,41 °C), aber jede Stunde lernt nur aus ihren eigenen Messungen, bei neun Stunden aus einer einzigen. Die fünf Stunden ohne Messung bekommen
  den Achsenabschnitt, 14,4 °C, sogar 1 und 2 Uhr, die zu den kältesten Stunden gehören. Test-RMSE 2,01 °C.
- **Sin & cos**, zwei Spalten: Die Anpassung findet die wärmste Stunde um 14:59 und einen Ausschlag von ±5,1 °C (die
  wahren Werte sind 15:00 und 5 °C). Jede Messung hilft jeder Stunde, darum sind die fehlenden Stunden kein Problem.
  Test-RMSE 0,72 °C.

<TryThis>

- Dreh im Modus **Du** den Pfeil, bis er auf die wärmsten Messungen zeigt. Welche Stunde ist das, und wie lang muss der Pfeil sein?
- Mach den Pfeil null lang. Welches Niveau ist dann am besten, und was sagt das über b?
- Lass den Pfeil auf 3 Uhr statt auf 15 Uhr zeigen. Warum steht die Vorhersage jetzt genau auf dem Kopf?
- Wechsle im Modus **Algorithmus** zwischen den drei Kodierungen und schau im rechten Diagramm auf Mitternacht. Welches Modell springt dort?
- Schau dir bei One-Hot 1 und 2 Uhr auf dem Zifferblatt an (hohle Punkte). Was sagt das Modell dort vorher, und warum?

</TryThis>

Ausgeschrieben sind die beiden Gewichte eine Amplitude A und eine Spitzenstunde h*, darum verhalten sie sich wie ein
einziger Pfeil:

<Formula tex={String.raw`\hat{y} = b + w_s \sin\tfrac{2\pi h}{24} + w_c \cos\tfrac{2\pi h}{24} = b + A\cos\tfrac{2\pi (h - h^*)}{24},\qquad A = \sqrt{w_s^2 + w_c^2}`} />

Ein Paar aus sin und cos ergibt eine glatte Welle pro Tag. Für andere Formen, etwa eine Morgen- und eine
Abendspitze, nimm Paare mit zwei oder drei Zyklen pro Tag dazu (das sind die Fourier-Terme, die Prophet für
Saisonalität nutzt), oder periodische Splines, `SplineTransformer(extrapolation="periodic")`. Monate haben die Periode
12, Wochentage 7. Bäume können die rohe Stunde direkt teilen, behandeln 23 und 0 Uhr aber trotzdem als weit voneinander
entfernt.

---

## Welcher Kodierer wann?

- **Ordinal**: Die Kategorien haben eine echte Reihenfolge mit ungefähr gleichen Schritten, oder das Modell ist ein
  Baum.
- **One-Hot**: keine Reihenfolge und eine überschaubare Zahl von Kategorien. Der sichere Standard für lineare
  Modelle, neuronale Netze und abstandsbasierte Modelle.
- **Seltene und neue Kategorien**: Leg die seltenen zusammen (`min_frequency`, `max_categories`), was nur für
  Kategorien Sinn ergibt, die einander ähneln, und stell `handle_unknown` so ein, dass eine neue Kategorie das Modell
  nicht abstürzen lässt. Bei geordneten Kategorien ist ein ordinaler Code meist die bessere Lösung.
- **Zyklisch (sin & cos)**: Werte, die im Kreis laufen, etwa Stunde, Wochentag oder Monat, in linearen und
  abstandsbasierten Modellen.
- **Target Encoding**: viele Kategorien, viele davon selten. Kodiere die Trainingszeilen immer mit Cross-Fitting
  (`fit_transform`), nie mit `fit` und danach `transform` auf denselben Zeilen.
- **Feature Hashing**: riesige oder offene Mengen von Kategorien (Wörter, IDs, URLs) oder wenn du kein Vokabular
  speichern kannst. Wähle `n_features` deutlich größer als die Zahl der erwarteten Kategorien und nimm ein
  regularisiertes Modell.
- **Native kategoriale Aufteilungen**: Gradient-Boosting-Bäume (`HistGradientBoostingRegressor`/`Classifier`,
  LightGBM) mit einer Kategorie ohne Reihenfolge. Übergib ganzzahlige Codes und `categorical_features`; eine
  Kodierung ist nicht nötig.

**Fazit:** Eine Kodierung ist eine Annahme. Ein ordinaler Code nimmt eine Reihenfolge und gleiche Schritte an,
One-Hot nimmt nichts an, kostet aber eine Spalte pro Kategorie, und Target Encoding leiht sich etwas vom Zielwert.
Das ist stark, solange keine Zeile ihre eigene Antwort sieht.
